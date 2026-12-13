#!/usr/bin/python
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for NVEmbedding export / load via nve_export."""

import os
import json
import tempfile
import types
import warnings
import numpy as np
import pytest
import torch
import pynve.nve as nve
import pynve.torch.nve_layers as nve_layers
import pynve.torch.nve_ps as nve_ps
from pynve.torch.nve_export import (
    export as nve_export, export_aot, load as nve_load, load_aot,
    save_nve, load_nve_layers, rebind_markers,
)
from pynve.torch.nve_export import (
    _gcd_memblock_type, _memblock_resource_descriptor, _collect_resources,
    _build_memblock_from_descriptor,
)
from conftest import requires_nvhm, make_host_layer_model

DEVICE = torch.device("cuda")
NUM_EMB = 1024
EMB_SIZE = 8
GPU_CACHE = 4 * 1024 * 1024  # 4 MiB


def _make_embedding(layer_type=nve_layers.LayerType.LinearUVM, optimize_for_training=False):
    """Create a simple NVEmbedding for the given layer type."""
    kwargs = dict(
        num_embeddings=NUM_EMB,
        embedding_size=EMB_SIZE,
        data_type=torch.float32,
        layer_type=layer_type,
        optimize_for_training=optimize_for_training,
        device=DEVICE,
    )
    if layer_type == nve_layers.LayerType.LinearUVM:
        kwargs["gpu_cache_size"] = GPU_CACHE
    return nve_layers.NVEmbedding(**kwargs)


class SimpleModel(torch.nn.Module):
    """A minimal model with one NVEmbedding layer."""
    def __init__(self, layer_type=nve_layers.LayerType.LinearUVM, optimize_for_training=False):
        super().__init__()
        self.emb = _make_embedding(layer_type=layer_type,
                                   optimize_for_training=optimize_for_training)

    def forward(self, keys):
        return self.emb(keys)


def test_export_and_load():
    """Export a model with NVEmbedding, load it, verify outputs match."""
    model = SimpleModel(optimize_for_training=False)
    keys = torch.randint(0, NUM_EMB, (32,), device=DEVICE, dtype=torch.int64)

    # Get expected output before export
    expected = model(keys)

    with tempfile.TemporaryDirectory() as save_dir:
        # Export
        nve_export(model, (keys,), save_dir)

        # Verify files were created
        assert os.path.exists(os.path.join(save_dir, "model.pt2"))
        assert os.path.exists(os.path.join(save_dir, "metadata.json"))
        assert os.path.exists(os.path.join(save_dir, "weights"))

        # Verify metadata
        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        assert metadata["version"] == 3
        assert len(metadata["layers"]) == 1
        layer0 = metadata["layers"][0]
        assert layer0["num_embeddings"] == NUM_EMB
        assert layer0["embedding_size"] == EMB_SIZE
        assert layer0["layer_type"] == "LinearUVM"

        # Load (non-AOT). load() now returns a ready-to-call module (markers
        # already PUSHed into it) rather than the raw ExportedProgram.
        loaded, layers = nve_load(save_dir)

        # Run forward on loaded model
        actual = loaded(keys)

        # Verify outputs match
        assert torch.allclose(expected, actual, atol=1e-6), \
            f"Output mismatch: max diff = {(expected - actual).abs().max()}"
        print(f"PASS: export/load outputs match (max diff = {(expected - actual).abs().max():.2e})")


def test_export_multidim_keys_shape_matches_eager():
    """The traced (fake) output shape must match eager for N-D keys: one row per key."""
    model = SimpleModel(optimize_for_training=False)
    keys = torch.randint(0, NUM_EMB, (4, 3), device=DEVICE, dtype=torch.int64)
    expected = model(keys)
    assert expected.shape == (keys.numel(), EMB_SIZE)

    ep = torch.export.export(model, (keys,))
    output_node = next(n for n in ep.graph.nodes if n.op == "output")
    traced = output_node.args[0][0].meta["val"]
    assert tuple(traced.shape) == tuple(expected.shape)


def test_export_dynamic_shapes():
    """AOT-compile NVEmbedding with Dim.AUTO batch dim and verify two batch sizes.

    Regression test for the Python-side register_fake kernels: the C++
    stable-ABI Meta impl used to fail with `aoti_torch_get_numel` on SymInts.
    """
    model = SimpleModel(optimize_for_training=False)
    weight = torch.arange(NUM_EMB, dtype=torch.float32, device=DEVICE) \
        .unsqueeze(1).expand(NUM_EMB, EMB_SIZE)
    model.emb.weight.data.copy_(weight)

    keys_example = torch.tensor([0, 1, 5, 10], device=DEVICE, dtype=torch.int64)
    sc = torch.export.ShapesCollection()
    sc[keys_example] = {0: torch.export.Dim.AUTO(min=1, max=1000)}
    ds = sc.dynamic_shapes(model, (keys_example,))

    with tempfile.TemporaryDirectory() as save_dir:
        export_aot(model, (keys_example,), save_dir, dynamic_shapes=ds)
        # load_aot writes the per-layer marker (user_managed) into the AOTI
        # container and registers it; keep `layers` alive for the loader's life.
        loader, layers = load_aot(save_dir)

        # Batch size matches example input.
        out_a = loader.run([keys_example])[0]
        assert out_a.shape == (4, EMB_SIZE)
        assert torch.all(out_a[0] == 0)
        assert torch.all(out_a[2] == 5)

        # Different batch size — only works if the dynamic dim is honored.
        keys_b = torch.tensor([3, 7], device=DEVICE, dtype=torch.int64)
        out_b = loader.run([keys_b])[0]
        assert out_b.shape == (2, EMB_SIZE)
        assert torch.all(out_b[0] == 3)
        assert torch.all(out_b[1] == 7)


# ---------------------------------------------------------------------------
# NoCache (GPU-only) export/load tests
# ---------------------------------------------------------------------------


def test_export_and_load_gpu():
    """Export a NoCache (GPU-only) model, load it back, verify outputs match."""
    model = SimpleModel(layer_type=nve_layers.LayerType.GPULayer,
                        optimize_for_training=False)
    keys = torch.randint(0, NUM_EMB, (32,), device=DEVICE, dtype=torch.int64)

    expected = model(keys)

    with tempfile.TemporaryDirectory() as save_dir:
        nve_export(model, (keys,), save_dir)

        assert os.path.exists(os.path.join(save_dir, "model.pt2"))
        assert os.path.exists(os.path.join(save_dir, "metadata.json"))
        assert len(os.listdir(os.path.join(save_dir, "weights"))) == 1

        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        assert metadata["version"] == 3
        assert len(metadata["layers"]) == 1
        layer0 = metadata["layers"][0]
        assert layer0["num_embeddings"] == NUM_EMB
        assert layer0["embedding_size"] == EMB_SIZE
        assert layer0["layer_type"] == "GPULayer"
        # memblock_type moved to resources section in v2
        storage_ref = layer0["storage_ref"]
        assert storage_ref in metadata["resources"]["memblocks"]

        loaded, layers = nve_load(save_dir)

        actual = loaded(keys)
        assert torch.allclose(expected, actual, atol=1e-6), \
            f"Output mismatch: max diff = {(expected - actual).abs().max()}"
        print(f"PASS: NoCache export/load outputs match (max diff = {(expected - actual).abs().max():.2e})")


# ---------------------------------------------------------------------------
# Per-layer marker / multi-instance tests
# ---------------------------------------------------------------------------

def _model_with_id(layer_id, base):
    """A SimpleModel whose embedding has an explicit layer id and a weight
    pattern offset by `base` (row i -> i + base). Forcing two models to share
    layer_id reproduces the registry-collision scenario the marker fixes."""
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nve_layers.NVEmbedding(
                num_embeddings=NUM_EMB, embedding_size=EMB_SIZE,
                data_type=torch.float32,
                layer_type=nve_layers.LayerType.LinearUVM,
                gpu_cache_size=GPU_CACHE, device=DEVICE, id=layer_id)

        def forward(self, keys):
            return self.emb(keys)

    m = M()
    w = (torch.arange(NUM_EMB, dtype=torch.float32, device=DEVICE) + base) \
        .unsqueeze(1).expand(NUM_EMB, EMB_SIZE).contiguous()
    m.emb.weight.data.copy_(w)
    return m


def test_marker_persistent_false_survives():
    """The non-persistent marker buffer survives torch.export save/load."""
    model = SimpleModel(optimize_for_training=False)
    keys = torch.tensor([0, 1], device=DEVICE, dtype=torch.int64)
    with tempfile.TemporaryDirectory() as save_dir:
        nve_export(model, (keys,), save_dir)
        ep = torch.export.load(os.path.join(save_dir, "model.pt2"))
        mod = ep.module()
        bufs = dict(mod.named_buffers())
        assert "emb.marker_tensor" in bufs, \
            f"marker_tensor missing; buffers = {list(bufs)}"
        # Value is the layer id (used for per-layer distinctness / debug).
        assert bufs["emb.marker_tensor"].item() == model.emb.id


def test_nonaot_injection_correct():
    """load() PUSHes the layer's marker_tensor into the loaded module (same
    data_ptr) and the loaded module reproduces the eager output."""
    model = SimpleModel(optimize_for_training=False)
    keys = torch.randint(0, NUM_EMB, (16,), device=DEVICE, dtype=torch.int64)
    expected = model(keys)
    with tempfile.TemporaryDirectory() as save_dir:
        nve_export(model, (keys,), save_dir)
        loaded, layers = nve_load(save_dir)
        sub = loaded.get_submodule("emb")
        assert sub.marker_tensor.data_ptr() == layers[0].marker_tensor.data_ptr()
        actual = loaded(keys)
        assert torch.allclose(actual, expected, atol=1e-6)


def test_two_instances_one_process():
    """Two models that share layer_id=0 load + run independently in one process
    (non-AOT). Under the old id-keyed registry the second load would overwrite
    the first; per-layer markers keep them distinct."""
    keys = torch.tensor([0, 1, 5, 10], device=DEVICE, dtype=torch.int64)
    model_a = _model_with_id(0, 0.0)
    model_b = _model_with_id(0, 1000.0)
    expected_a = model_a(keys)
    expected_b = model_b(keys)
    assert not torch.allclose(expected_a, expected_b)

    with tempfile.TemporaryDirectory() as dir_a, \
         tempfile.TemporaryDirectory() as dir_b:
        nve_export(model_a, (keys,), dir_a)
        nve_export(model_b, (keys,), dir_b)

        loaded_a, layers_a = nve_load(dir_a)
        loaded_b, layers_b = nve_load(dir_b)

        # distinct marker ptrs despite identical layer_id
        assert layers_a[0].marker_tensor.data_ptr() \
            != layers_b[0].marker_tensor.data_ptr()

        actual_a = loaded_a(keys)
        actual_b = loaded_b(keys)
        assert torch.allclose(actual_a, expected_a, atol=1e-6)
        assert torch.allclose(actual_b, expected_b, atol=1e-6)
        assert not torch.allclose(actual_a, actual_b)


def test_two_instances_one_process_aot():
    """AOT variant of test_two_instances_one_process: two loaders, shared
    layer_id, independent correct outputs."""
    keys = torch.tensor([0, 1, 5, 10], device=DEVICE, dtype=torch.int64)
    model_a = _model_with_id(0, 0.0)
    model_b = _model_with_id(0, 1000.0)
    expected_a = model_a(keys)
    expected_b = model_b(keys)

    with tempfile.TemporaryDirectory() as dir_a, \
         tempfile.TemporaryDirectory() as dir_b:
        export_aot(model_a, (keys,), dir_a)
        export_aot(model_b, (keys,), dir_b)

        loader_a, layers_a = load_aot(dir_a)
        loader_b, layers_b = load_aot(dir_b)

        actual_a = loader_a.run([keys])[0]
        actual_b = loader_b.run([keys])[0]
        assert torch.allclose(actual_a, expected_a, atol=1e-6)
        assert torch.allclose(actual_b, expected_b, atol=1e-6)
        assert not torch.allclose(actual_a, actual_b)


# ---------------------------------------------------------------------------
# Hierarchical export/load tests
# ---------------------------------------------------------------------------

HIER_NUM_EMB = 10000
HIER_EMB_SIZE = 4
HIER_GPU_CACHE = 1024 * 1024  # 1 MiB


class HierarchicalModel(torch.nn.Module):
    """Model with a single Hierarchical NVEmbedding."""
    def __init__(self, remote_ps):
        super().__init__()
        self.emb = nve_layers.NVEmbedding(
            HIER_NUM_EMB, HIER_EMB_SIZE, torch.float32,
            nve_layers.LayerType.Hierarchical,
            gpu_cache_size=HIER_GPU_CACHE,
            storage=remote_ps,
            optimize_for_training=False,
            device=DEVICE,
        )

    def forward(self, keys):
        return self.emb(keys)


def _make_ps_with_data(tmpdir):
    """Create an NVHashMap PS with known data and save data files.

    Returns (NVEParameterServer, keys_path, values_path).
    """
    keys_array = np.arange(HIER_NUM_EMB, dtype=np.int64)
    values_array = np.array(
        [[float(i) + j * 0.1 for j in range(HIER_EMB_SIZE)]
         for i in range(HIER_NUM_EMB)],
        dtype=np.float32,
    )
    keys_path = os.path.join(tmpdir, "keys.npy")
    values_path = os.path.join(tmpdir, "values.npy")
    np.save(keys_path, keys_array)
    np.save(values_path, values_array)

    ps = nve_ps.NVEParameterServer(
        num_embeddings=0,
        embedding_size=HIER_EMB_SIZE,
        data_type=torch.float32,
    )
    ps.load_from_file(keys_path, values_path)
    return ps, keys_path, values_path


@requires_nvhm
def test_ps_table_id_export_load_roundtrip():
    """The PS table id is recorded in the export and reused when the PS is rebuilt."""
    enum_cfg = nve_ps.NVEParameterServer(0, HIER_EMB_SIZE, torch.float32).export_config()
    assert enum_cfg["table_id"] == 100  # fixed id of the NVHashMap ps_type

    def plugin_ps(**kwargs):
        return nve_ps.NVEParameterServer(
            0, HIER_EMB_SIZE, torch.float32, plugin_name=enum_cfg["plugin_name"],
            factory_config=enum_cfg["factory_config"], table_config=enum_cfg["table_config"], **kwargs)

    assert plugin_ps().export_config()["table_id"] == 1000  # default plugin table id
    with pytest.raises(ValueError, match="table_id"):
        nve_ps.NVEParameterServer(0, HIER_EMB_SIZE, torch.float32, ps_type=nve.NVHashMap, table_id=7)

    def loaded_table_id(save_dir):
        return json.loads(load_nve_layers(save_dir)[0].storage.export_config_json())["table_id"]

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(HierarchicalModel(plugin_ps(table_id=4321)), save_dir)
        assert loaded_table_id(save_dir) == 4321

        # Exports made before the id was recorded load with the default id.
        meta_path = os.path.join(save_dir, "metadata.json")
        with open(meta_path) as f:
            metadata = json.load(f)
        for ps_cfg in metadata["resources"]["remote_ps"].values():
            del ps_cfg["table_id"]
        with open(meta_path, "w") as f:
            json.dump(metadata, f)
        assert loaded_table_id(save_dir) == 1000


@requires_nvhm
def test_save_load_hierarchical():
    """save_nve + load_nve_layers round-trip for Hierarchical with data reload."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ps, keys_path, values_path = _make_ps_with_data(tmpdir)
        model = HierarchicalModel(ps)

        test_keys = torch.tensor([0, 10, 50, 999], dtype=torch.int64, device=DEVICE)
        expected = model(test_keys)

        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir, ps_data_paths={"emb": (keys_path, values_path)})

        # Verify metadata
        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        assert metadata["version"] == 3
        assert len(metadata["layers"]) == 1
        layer0 = metadata["layers"][0]
        assert layer0["layer_type"] == "Hierarchical"
        storage_ref = layer0["storage_ref"]
        ps_cfg = metadata["resources"]["remote_ps"][storage_ref]
        assert ps_cfg["remote_ps_type"] == "plugin"
        assert ps_cfg["plugin_name"] == "libnve-plugin-nvhm.so"
        assert "remote_ps_data" in ps_cfg

        # Load
        del model, ps
        layers = load_nve_layers(save_dir)
        assert len(layers) == 1

        actual = layers[0](test_keys)
        assert torch.allclose(expected, actual, atol=1e-6), \
            f"Mismatch: max diff = {(expected - actual).abs().max():.2e}"
        print("PASS: Hierarchical save/load round-trip")


@requires_nvhm
def test_save_load_hierarchical_no_data_paths():
    """Hierarchical export without ps_data_paths — config only, no data reload."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ps, _, _ = _make_ps_with_data(tmpdir)
        model = HierarchicalModel(ps)

        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)  # no ps_data_paths

        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        layer0 = metadata["layers"][0]
        storage_ref = layer0["storage_ref"]
        ps_cfg = metadata["resources"]["remote_ps"][storage_ref]
        assert ps_cfg["remote_ps_type"] == "plugin"
        assert "remote_ps_data" not in ps_cfg

        # Load succeeds (PS is empty since no data was reloaded)
        del model, ps
        layers = load_nve_layers(save_dir)
        assert len(layers) == 1
        print("PASS: Hierarchical config-only export/load")


def test_export_config_nve_parameter_server():
    """NVEParameterServer.export_config() returns the new plugin-shape dict."""
    ps = nve_ps.NVEParameterServer(
        num_embeddings=1000,
        embedding_size=64,
        data_type=torch.float32,
        ps_type=nve.NVHashMap,
        extra_params={"table": {"max_num_keys_per_task": 8192}},
    )
    config = ps.export_config()
    assert config["remote_ps_type"] == "plugin"
    assert config["plugin_name"] == "libnve-plugin-nvhm.so"
    assert config["row_elements"] == 64
    assert config["num_rows"] == 1000
    assert config["data_type"].lower().startswith("float32")
    # Check we no longer use the legacy "implementation" key.
    assert "implementation" not in config["factory_config"]
    # extra_params["table"]["max_num_keys_per_task"] gets merged into table_config
    assert config["table_config"]["max_num_keys_per_task"] == 8192
    print("PASS: export_config returns plugin-shape dict")


# ---------------------------------------------------------------------------
# Custom plugin (custom_remote) export/load test
# ---------------------------------------------------------------------------

def _find_custom_remote_plugin():
    """Return a loadable libnve-plugin-custom_remote.so spec, or None.

    Checks the system search path first, then the pynve package directory
    (where pip install drops the plugin alongside nve.so).
    """
    import ctypes
    try:
        ctypes.CDLL("libnve-plugin-custom_remote.so")
        return "libnve-plugin-custom_remote.so"
    except OSError:
        pass
    try:
        import pynve
        plugin_path = os.path.join(
            os.path.dirname(pynve.__file__), "libnve-plugin-custom_remote.so")
        if os.path.exists(plugin_path):
            ctypes.CDLL(plugin_path)
            return plugin_path
    except OSError:
        pass
    return None


CUSTOM_REMOTE_PLUGIN = _find_custom_remote_plugin()

requires_custom_remote = pytest.mark.skipif(
    CUSTOM_REMOTE_PLUGIN is None,
    reason="libnve-plugin-custom_remote.so not on LD_LIBRARY_PATH "
           "(build samples/common/custom_remote_plugin)"
)


def _make_custom_remote_ps(num_embeddings, embedding_size, data_type=torch.float32):
    """Create a ParameterServerTable backed by the custom_remote plugin."""
    return nve_ps.NVEParameterServer(
        num_embeddings=num_embeddings,
        embedding_size=embedding_size,
        data_type=data_type,
        plugin_name=CUSTOM_REMOTE_PLUGIN,
        factory_config={},
        table_config={
            "key_size": 8,
            "max_value_size": embedding_size * (4 if data_type == torch.float32 else 2),
        },
    )


@requires_custom_remote
def test_plugin_ps_export_config():
    """Plugin-based PS export_config returns the expected shape."""
    ps = _make_custom_remote_ps(num_embeddings=500, embedding_size=8)
    config = ps.export_config()
    assert config["remote_ps_type"] == "plugin"
    assert config["plugin_name"] == CUSTOM_REMOTE_PLUGIN
    # Check we no longer use the legacy "implementation" key.
    assert "implementation" not in config["factory_config"]
    assert config["row_elements"] == 8
    assert config["num_rows"] == 500
    print("PASS: plugin-based export_config returns correct dict")


@requires_custom_remote
def test_plugin_ps_export_load_roundtrip():
    """End-to-end: export an NVEmbedding(Hierarchical, custom_remote) and reload it."""
    num_emb = 256
    emb_size = 4
    gpu_cache = 1024 * 1024

    ps = _make_custom_remote_ps(num_emb, emb_size)
    # Insert a few known keys directly into the PS so we can verify lookups.
    keys = torch.arange(num_emb, dtype=torch.int64)
    values = torch.tensor(
        [[float(i) + j * 0.1 for j in range(emb_size)] for i in range(num_emb)],
        dtype=torch.float32,
    )
    ps.insert(keys, values)

    model = torch.nn.Module()
    model.emb = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.Hierarchical,
        gpu_cache_size=gpu_cache,
        storage=ps,
        optimize_for_training=False,
        device=DEVICE,
    )

    test_keys = torch.tensor([0, 10, 100, 255], dtype=torch.int64, device=DEVICE)
    expected = model.emb(test_keys)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        # Persist the PS data so load can reload it (custom_remote is in-memory
        # — the new instance starts empty otherwise).
        keys_path = os.path.join(tmpdir, "keys.npy")
        values_path = os.path.join(tmpdir, "values.npy")
        np.save(keys_path, keys.numpy())
        np.save(values_path, values.numpy())

        save_nve(model, save_dir, ps_data_paths={"emb": (keys_path, values_path)})

        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        layer0 = metadata["layers"][0]
        storage_ref = layer0["storage_ref"]
        ps_cfg = metadata["resources"]["remote_ps"][storage_ref]
        assert ps_cfg["remote_ps_type"] == "plugin"
        assert ps_cfg["plugin_name"] == CUSTOM_REMOTE_PLUGIN

        del model, ps
        layers = load_nve_layers(save_dir)
        actual = layers[0](test_keys)
        assert torch.allclose(expected, actual, atol=1e-6), \
            f"Mismatch: max diff = {(expected - actual).abs().max():.2e}"
        print("PASS: custom_remote plugin export/load round-trip")


# ---------------------------------------------------------------------------
# Schema v2: shared storage tests
# ---------------------------------------------------------------------------

class TwoLayerModel(torch.nn.Module):
    """Model with two NVEmbedding layers sharing the same backing storage."""
    def __init__(self, emb_a, emb_b):
        super().__init__()
        self.emb_a = emb_a
        self.emb_b = emb_b

    def forward(self, keys):
        return self.emb_a(keys) + self.emb_b(keys)


def test_shared_memblock_within_model():
    """Two layers sharing one ManagedMemBlock round-trip with one .nve file."""
    num_emb, emb_size, gpu_cache = 512, 8, 1024 * 1024
    nve_dtype = nve.DataType_t.Float32
    shared_mb = nve.ManagedMemBlock(emb_size, num_emb, nve_dtype,
                                    [torch.cuda.current_device()])

    emb_a = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.LinearUVM,
        gpu_cache_size=gpu_cache, storage=shared_mb,
        optimize_for_training=False, device=DEVICE)
    emb_b = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.LinearUVM,
        gpu_cache_size=gpu_cache, storage=shared_mb,
        optimize_for_training=False, device=DEVICE)

    model = TwoLayerModel(emb_a, emb_b)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)

        # Both layers must share the same storage_ref
        refs = [l["storage_ref"] for l in meta["layers"]]
        assert refs[0] == refs[1], "Shared memblock must produce a single storage_ref"

        # Only one .nve file should exist
        nve_files = os.listdir(os.path.join(save_dir, "weights"))
        assert len(nve_files) == 1, f"Expected 1 weight file, got: {nve_files}"

        # Load and confirm both layers get the same storage object
        layers = load_nve_layers(save_dir)
        assert len(layers) == 2
        assert layers[0].storage is layers[1].storage, \
            "Loaded layers must share the same storage instance"
    print("PASS: shared memblock within model round-trips correctly")


class _StubMemblockModule:
    """Lightweight stand-in for an NVEmbeddingBase carrying just the attributes
    the memblock descriptor reads, so the pure type logic can be exercised
    without constructing real (shared) UserMemBlocks."""
    def __init__(self, layer_type, memblock_type, layer_id=0, device_ids=(0,)):
        self.layer_type = layer_type
        self.memblock_type = memblock_type
        self.id = layer_id
        self.embedding_size = EMB_SIZE
        self.num_embeddings = NUM_EMB
        self.storage_data_type = nve.DataType_t.Float32
        self.storage = types.SimpleNamespace(device_ids=list(device_ids))


def test_memblock_resource_descriptor_records_actual_type():
    """The descriptor records the memblock's real type, layer geometry and
    device_ids; User-block resolution happens later, in _collect_resources."""
    LayerType = nve_layers.LayerType
    for mb in (nve.MemBlockType.NVL, nve.MemBlockType.Managed,
               nve.MemBlockType.Linear, nve.MemBlockType.User):
        desc = _memblock_resource_descriptor(
            _StubMemblockModule(LayerType.LinearUVM, mb))
        assert desc["type"] == mb.name
        assert desc["row_elements"] == EMB_SIZE
        assert desc["num_rows"] == NUM_EMB
        assert "float32" in desc["dtype"]
        if mb == nve.MemBlockType.User:
            assert "device_ids" not in desc, "User blocks are placed by _collect_resources"
        else:
            assert desc["device_ids"] == [0]
    desc = _memblock_resource_descriptor(
        _StubMemblockModule(LayerType.HostLayer, nve.MemBlockType.Host, device_ids=()))
    assert desc["type"] == "Host" and desc["device_ids"] == []
    print("PASS: memblock resource descriptor records the actual type")


def test_memblock_resource_descriptor_host_linear_as_host():
    """B16: a host LinearMemBlock is recorded as Host, which every loader since
    26.05 rebuilds on the host."""
    desc = _memblock_resource_descriptor(_StubMemblockModule(
        nve_layers.LayerType.HostLayer, nve.MemBlockType.Linear, device_ids=()))
    assert desc["type"] == "Host"
    assert desc["device_ids"] == []


def test_memblock_resource_descriptor_rejects_unserializable_type():
    """A non-reconstructable memblock type (e.g. distributed MPI) must raise at
    serialization, not get written out and fail later on load."""
    stub = _StubMemblockModule(nve_layers.LayerType.GPULayer, nve.MemBlockType.MPI)
    with pytest.raises(ValueError, match="Cannot serialize memblock of type"):
        _memblock_resource_descriptor(stub)
    print("PASS: memblock resource descriptor rejects unserializable types")


def test_gcd_memblock_type():
    """A User block shared across layers resolves to a type all sharers can use."""
    LayerType = nve_layers.LayerType
    MB = nve.MemBlockType
    G, U, H = LayerType.GPULayer, LayerType.LinearUVM, LayerType.HostLayer

    # Single-layer (un-shared) User blocks: reconstructable form per intent.
    assert _gcd_memblock_type({G}) == MB.Linear.name
    assert _gcd_memblock_type({U}) == MB.Managed.name
    assert _gcd_memblock_type({H}) == MB.Host.name

    # GPU + LinearUVM both access device memory directly -> Linear.
    assert _gcd_memblock_type({G, U}) == MB.Linear.name

    # Host-touching combinations need host-accessible memory -> Managed.
    assert _gcd_memblock_type({H, U}) == MB.Managed.name

    # Mixed device-only + host-only intent -> Managed, with a warning.
    with pytest.warns(UserWarning, match="GPULayer and HostLayer"):
        assert _gcd_memblock_type({G, H}) == MB.Managed.name
    with pytest.warns(UserWarning, match="GPULayer and HostLayer"):
        assert _gcd_memblock_type({G, H, U}) == MB.Managed.name
    print("PASS: gcd memblock type resolves shared User blocks correctly")


def test_collect_resources_resolves_user_blocks():
    """_collect_resources must resolve a UserMemBlock to a concrete,
    serializable type — never leave the un-loadable 'User' type in metadata.

    This exercises the full descriptor -> finalize path; the unit test above
    only covers _gcd_memblock_type in isolation.
    """
    # A GPULayer with auto-allocated storage owns a device LinearMemBlock.
    model = SimpleModel(layer_type=nve_layers.LayerType.GPULayer)
    assert model.emb.memblock_type == nve.MemBlockType.Linear, \
        "auto GPULayer storage must be a LinearMemBlock"

    resources, _, refs = _collect_resources(model)
    desc = resources["memblocks"][refs["emb"]]
    assert desc["type"] == nve.MemBlockType.Linear.name, \
        f"auto GPULayer block must export as Linear, got {desc['type']}"
    assert desc["device_ids"] == [model.emb.device_index]

    # A UserMemBlock shared by two GPULayers: single ref, still resolves.
    dev_t = torch.empty(NUM_EMB, EMB_SIZE, dtype=torch.float32, device=DEVICE)
    shared = nve.UserMemBlock(dev_t.data_ptr(), dev_t.nbytes)
    emb_a = nve_layers.NVEmbedding(NUM_EMB, EMB_SIZE, torch.float32,
                                   nve_layers.LayerType.GPULayer,
                                   storage=shared, device=DEVICE)
    emb_b = nve_layers.NVEmbedding(NUM_EMB, EMB_SIZE, torch.float32,
                                   nve_layers.LayerType.GPULayer,
                                   storage=shared, device=DEVICE)
    model2 = TwoLayerModel(emb_a, emb_b)
    resources2, _, refs2 = _collect_resources(model2)
    assert refs2["emb_a"] == refs2["emb_b"], "shared block -> one ref"
    assert resources2["memblocks"][refs2["emb_a"]]["type"] == nve.MemBlockType.Linear.name
    print("PASS: _collect_resources resolves User blocks to serializable types")


def test_host_layer_default_block_roundtrip():
    """HostLayer with auto-allocated storage owns a HostMemBlock; it must export
    as 'Host' and reload as a HostMemBlock reproducing the original weights.

    Note test_host_layer_cpu_export_load_roundtrip loads on device='cpu', which
    builds a HostMemBlock via the cpu shortcut regardless of the serialized type,
    so it does not pin down the serialized type. The metadata assertion below does.
    """
    num_emb, emb_size = 512, 8
    weight = (torch.arange(num_emb, dtype=torch.float32)
              .unsqueeze(1).expand(num_emb, emb_size).contiguous())
    model = make_host_layer_model(num_emb, emb_size, weight, DEVICE)
    assert model.emb.memblock_type == nve.MemBlockType.Host, \
        "auto HostLayer storage must be a HostMemBlock"

    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)
        ref = meta["layers"][0]["storage_ref"]
        assert meta["resources"]["memblocks"][ref]["type"] == nve.MemBlockType.Host.name, \
            "auto HostLayer block must serialize as Host"

        layers = load_nve_layers(save_dir, device=torch.device("cpu"))
        assert len(layers) == 1
        assert layers[0].storage.get_type() == nve.MemBlockType.Host, \
            "reloaded storage must be a HostMemBlock"
        keys = torch.tensor([0, 5, 17, 256, 511], dtype=torch.int64)
        out = layers[0](keys)
        assert out.device.type == "cpu"
        assert torch.equal(out, weight[keys]), "reloaded weights must match"
    print("PASS: auto HostLayer HostMemBlock round-trips with weights")


def test_host_layer_cuda_aot_roundtrip():
    """HostLayer bound to a CUDA device through export_aot / load_aot.

    test_host_layer_cpu_aot_export_load_roundtrip covers the CPU device
    (CPU op dispatch, device_index=-1). Here the marker, keys and outputs are on
    CUDA while the table stays host-resident, so the CUDA op dispatch must route
    to the HostEmbedding binding and copy the gathered rows back to the device.
    Both the plain embedding and the pooled bag op are exercised.
    """
    num_emb, emb_size = 512, 8
    weight = (torch.arange(num_emb, dtype=torch.float32)
              .unsqueeze(1).expand(num_emb, emb_size).contiguous())

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nve_layers.NVEmbedding(
                num_emb, emb_size, torch.float32,
                layer_type=nve_layers.LayerType.HostLayer,
                weight_init=weight, optimize_for_training=False, device=DEVICE)
            self.bag = nve_layers.NVEmbeddingBag(
                num_emb, emb_size, torch.float32,
                layer_type=nve_layers.LayerType.HostLayer, mode="sum",
                weight_init=weight, optimize_for_training=False, device=DEVICE)

        def forward(self, keys, offsets):
            return self.emb(keys), self.bag(keys, offsets)

    keys = torch.tensor([0, 5, 17, 256, 511], dtype=torch.int64, device=DEVICE)
    offsets = torch.tensor([0, 2, 5], dtype=torch.int64, device=DEVICE)
    model = M()
    expected_emb, expected_bag = model(keys, offsets)

    with tempfile.TemporaryDirectory() as save_dir:
        export_aot(model, (keys, offsets), save_dir)
        del model
        loader, layers = load_aot(save_dir)

        assert len(layers) == 2
        for layer in layers:
            assert layer.layer_type == nve_layers.LayerType.HostLayer
            assert layer.device.type == "cuda"
            assert layer.storage.get_type() == nve.MemBlockType.Host

        out_emb, out_bag = loader.run([keys, offsets])
        assert out_emb.device.type == "cuda" and out_bag.device.type == "cuda"
        assert torch.equal(out_emb, expected_emb)
        assert torch.equal(out_bag, expected_bag)

        # A second, larger batch: steady-state dispatch after the first run.
        keys2 = torch.randint(0, num_emb, (1000,), dtype=torch.int64, device=DEVICE)
        offsets2 = torch.tensor([0, 400, 1000], dtype=torch.int64, device=DEVICE)
        out_emb2, out_bag2 = loader.run([keys2, offsets2])
        assert torch.equal(out_emb2.cpu(), weight[keys2.cpu()])
        expected_bag2 = torch.stack([weight[keys2.cpu()[:400]].sum(0),
                                     weight[keys2.cpu()[400:]].sum(0)])
        assert torch.allclose(out_bag2.cpu(), expected_bag2)


def test_build_memblock_unsupported_type_raises():
    """An un-reconstructable memblock type (e.g. distributed MPI) must raise on
    load, not silently downgrade to Managed."""
    cfg = {"type": "MPI", "row_elements": 8, "num_rows": 64, "dtype": "float32"}
    with pytest.raises(ValueError, match="Cannot reconstruct memblock of type"):
        _build_memblock_from_descriptor(cfg, 0, "cuda")

    # The four supported types still build (no cpu shortcut: device_type="cuda").
    for mb in (nve.MemBlockType.NVL, nve.MemBlockType.Linear,
               nve.MemBlockType.Managed):
        blk = _build_memblock_from_descriptor(
            {**cfg, "type": mb.name}, 0, "cuda")
        assert blk.get_type() == mb
    print("PASS: unsupported memblock type raises on load")


# ---------------------------------------------------------------------------
# B16: memblock host/device placement survives export
# ---------------------------------------------------------------------------

F32 = nve.DataType_t.Float32


def _cur_gpu():
    return torch.cuda.current_device()


def _rows():
    """Row i holds the value i."""
    return (torch.arange(NUM_EMB, dtype=torch.float32)
            .unsqueeze(1).expand(NUM_EMB, EMB_SIZE).contiguous())


def _layer(layer_type, storage=None, weight_init=None, device=DEVICE):
    kwargs = {"gpu_cache_size": GPU_CACHE} if layer_type == nve_layers.LayerType.LinearUVM else {}
    return nve_layers.NVEmbedding(NUM_EMB, EMB_SIZE, torch.float32, layer_type=layer_type,
                                  storage=storage, weight_init=weight_init,
                                  optimize_for_training=False, device=device, **kwargs)


class _OneLayer(torch.nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def forward(self, keys):
        return self.emb(keys)


def _memblock_desc(meta, layer_index=0):
    return meta["resources"]["memblocks"][meta["layers"][layer_index]["storage_ref"]]


def _read_meta(save_dir):
    with open(os.path.join(save_dir, "metadata.json")) as f:
        return json.load(f)


def _write_meta(save_dir, meta):
    with open(os.path.join(save_dir, "metadata.json"), "w") as f:
        json.dump(meta, f)


def _check_rows(layer, device=DEVICE):
    keys = torch.tensor([0, 5, 17, NUM_EMB - 1], dtype=torch.int64, device=device)
    assert torch.equal(layer(keys).cpu(), _rows()[keys.cpu()]), "reloaded weights must match"


def test_memblock_device_ids_property():
    gpu = _cur_gpu()
    assert nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32).device_ids == []
    assert nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32, gpu).device_ids == [gpu]
    assert nve.HostMemBlock(EMB_SIZE, NUM_EMB, F32).device_ids == []
    assert nve.ManagedMemBlock(EMB_SIZE, NUM_EMB, F32, [gpu]).device_ids == [gpu]
    assert nve.NVLMemBlock(EMB_SIZE, NUM_EMB, F32, [gpu]).device_ids == [gpu]
    t = torch.empty(NUM_EMB, EMB_SIZE, device=DEVICE)
    assert not hasattr(nve.UserMemBlock(t.data_ptr(), t.nbytes), "device_ids"), \
        "User blocks have no device_ids (empty would wrongly mean host)"


@pytest.mark.parametrize("layer_type", [nve_layers.LayerType.HostLayer,
                                        nve_layers.LayerType.LinearUVM])
@pytest.mark.parametrize("strip_device_ids", [False, True], ids=["new", "no_device_ids"])
def test_host_linear_memblock_roundtrip(layer_type, strip_device_ids):
    """A host LinearMemBlock is exported as Host and reloads on the host on cuda.
    Without device_ids (what a 26.07-26.11 loader sees) it still loads on the host."""
    storage = nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # LinearUVM + LinearMemBlock warns
        model = _OneLayer(_layer(layer_type, storage, _rows()))
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)
        meta = _read_meta(save_dir)
        desc = _memblock_desc(meta)
        assert desc["type"] == "Host" and desc["device_ids"] == []
        if strip_device_ids:
            del desc["device_ids"]
            _write_meta(save_dir, meta)
        layers = load_nve_layers(save_dir, device=DEVICE)
        assert layers[0].storage.get_type() == nve.MemBlockType.Host
        _check_rows(layers[0])


def test_device_linear_memblock_roundtrip():
    gpu = _cur_gpu()
    model = _OneLayer(_layer(nve_layers.LayerType.GPULayer,
                             nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32, gpu), _rows()))
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)
        desc = _memblock_desc(_read_meta(save_dir))
        assert desc["type"] == "Linear" and desc["device_ids"] == [gpu]
        layers = load_nve_layers(save_dir, device=DEVICE)
        assert layers[0].storage.get_type() == nve.MemBlockType.Linear
        assert layers[0].storage.device_ids == [gpu]
        _check_rows(layers[0])


def test_build_linear_memblock_device_ids_bit():
    """Only whether device_ids is empty matters; the GPU comes from the load device."""
    cfg = {"type": "Linear", "row_elements": EMB_SIZE, "num_rows": 64, "dtype": "float32"}
    assert _build_memblock_from_descriptor({**cfg, "device_ids": []}, 0, "cuda").device_ids == []
    assert _build_memblock_from_descriptor({**cfg, "device_ids": [5]}, 0, "cuda").device_ids == [0]
    # 26.07-26.11 exports (no field) keep the old "Linear -> GPU" rebuild.
    assert _build_memblock_from_descriptor(cfg, 0, "cuda").device_ids == [0]


def test_user_block_placement_from_pointer():
    """Where a UserMemBlock's pointer lives decides its type and device_ids."""
    LT = nve_layers.LayerType
    gpu = _cur_gpu()

    def desc_of(model):
        resources, _, refs = _collect_resources(model)
        d = resources["memblocks"][refs["emb"]]
        return d["type"], d["device_ids"]

    # Device tensor (GPULayer default) -> Linear on its GPU.
    assert desc_of(SimpleModel(layer_type=LT.GPULayer)) == ("Linear", [gpu])
    # Pinned host tensor (HostLayer default) -> Host.
    assert desc_of(make_host_layer_model(NUM_EMB, EMB_SIZE, _rows(), DEVICE)) == ("Host", [])
    # Pinned host tensor under a GPULayer -> Host: the pointer decides, not the layer type.
    pinned = _rows().pin_memory()
    assert desc_of(_OneLayer(_layer(LT.GPULayer, nve.UserMemBlock(pinned.data_ptr(), pinned.nbytes)))) \
        == ("Host", [])
    # Managed memory -> Managed, recording the sharing layers' devices.
    managed = nve.ManagedMemBlock(EMB_SIZE, NUM_EMB, F32, [gpu])
    user_managed = nve.UserMemBlock(managed.get_handle(), managed.get_size_in_bytes())
    assert desc_of(_OneLayer(_layer(LT.LinearUVM, user_managed))) == ("Managed", [gpu])
    # Pageable host memory (cpu HostLayer, not pinned) -> layer-type fallback: Host.
    assert desc_of(make_host_layer_model(NUM_EMB, EMB_SIZE, _rows(), torch.device("cpu"))) \
        == ("Host", [])


def test_gpu_layer_on_pinned_host_user_block_roundtrip():
    """A GPULayer over pinned host memory reloads over host memory, not on the GPU."""
    pinned = _rows().pin_memory()
    model = _OneLayer(_layer(nve_layers.LayerType.GPULayer,
                             nve.UserMemBlock(pinned.data_ptr(), pinned.nbytes)))
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)
        layers = load_nve_layers(save_dir, device=DEVICE)
        assert layers[0].storage.get_type() == nve.MemBlockType.Host
        _check_rows(layers[0])


def test_host_layer_on_device_user_block_export_raises():
    dev = _rows().to(DEVICE)
    shared = nve.UserMemBlock(dev.data_ptr(), dev.nbytes)
    model = TwoLayerModel(_layer(nve_layers.LayerType.GPULayer, shared),
                          _layer(nve_layers.LayerType.HostLayer, shared))
    with pytest.raises(ValueError, match="HostLayer whose storage is device memory"):
        _collect_resources(model)


@pytest.mark.parametrize("order", ["gpu_first", "uvm_first"])
def test_shared_device_block_roundtrip_any_order(order):
    """The first layer sharing a block writes and loads its weight file. A LinearUVM layer
    must handle a device table like GPULayer does, or export fails with EFAULT."""
    LT = nve_layers.LayerType
    dev = _rows().to(DEVICE)
    shared = nve.UserMemBlock(dev.data_ptr(), dev.nbytes)
    types = [LT.GPULayer, LT.LinearUVM]
    if order == "uvm_first":
        types.reverse()
    model = TwoLayerModel(*(_layer(t, shared) for t in types))
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)
        assert len(os.listdir(os.path.join(save_dir, "weights"))) == 1
        layers = load_nve_layers(save_dir, device=DEVICE)
        assert [l.layer_type for l in layers] == types
        assert layers[0].storage is layers[1].storage
        for layer in layers:
            _check_rows(layer)


def test_linear_uvm_on_device_linear_memblock_roundtrip():
    """LinearUVM alone over a device LinearMemBlock (discouraged, but legal) round-trips."""
    with pytest.warns(UserWarning, match="ManagedMemBlock"):
        layer = _layer(nve_layers.LayerType.LinearUVM,
                       nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32, _cur_gpu()), _rows())
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(_OneLayer(layer), save_dir)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            layers = load_nve_layers(save_dir, device=DEVICE)
        assert layers[0].storage.device_ids == [_cur_gpu()]
        _check_rows(layers[0])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_user_block_on_other_gpu_reloads_on_load_device():
    """A block on GPU0 read by a layer on GPU1 records GPU0, but reloads on the load
    device: the saved ids never pick the GPU."""
    table = _rows().to("cuda:0")
    gpu1 = torch.device("cuda", 1)
    model = _OneLayer(_layer(nve_layers.LayerType.GPULayer,
                             nve.UserMemBlock(table.data_ptr(), table.nbytes), device=gpu1))
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)
        desc = _memblock_desc(_read_meta(save_dir))
        assert desc["type"] == "Linear" and desc["device_ids"] == [0]
        layers = load_nve_layers(save_dir, device=gpu1)
        assert layers[0].storage.device_ids == [1]
        _check_rows(layers[0], device=gpu1)


def test_linear_uvm_linear_memblock_warns():
    with pytest.warns(UserWarning, match="ManagedMemBlock"):
        _layer(nve_layers.LayerType.LinearUVM, nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32))


def test_host_layer_rejects_device_linear_memblock():
    with pytest.raises(ValueError, match="host-accessible"):
        _layer(nve_layers.LayerType.HostLayer,
               nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32, _cur_gpu()))
    # A host one is still accepted.
    _layer(nve_layers.LayerType.HostLayer, nve.LinearMemBlock(EMB_SIZE, NUM_EMB, F32))


def test_load_host_layer_on_device_linear_raises():
    """A file placing a HostLayer's block on the device fails clearly, not with a segfault."""
    model = make_host_layer_model(NUM_EMB, EMB_SIZE, _rows(), DEVICE)
    with tempfile.TemporaryDirectory() as save_dir:
        save_nve(model, save_dir)
        meta = _read_meta(save_dir)
        _memblock_desc(meta).update({"type": "Linear", "device_ids": [0]})
        _write_meta(save_dir, meta)
        with pytest.raises(ValueError, match="host-accessible"):
            load_nve_layers(save_dir, device=DEVICE)


@requires_custom_remote
def test_shared_ps_within_model():
    """Two Hierarchical layers sharing one PS round-trip with one PS instance."""
    num_emb, emb_size, gpu_cache = 256, 4, 1024 * 1024
    ps = _make_custom_remote_ps(num_emb, emb_size)
    keys = torch.arange(num_emb, dtype=torch.int64)
    values = torch.ones(num_emb, emb_size, dtype=torch.float32)
    ps.insert(keys, values)

    emb_a = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.Hierarchical,
        gpu_cache_size=gpu_cache, storage=ps,
        optimize_for_training=False, device=DEVICE)
    emb_b = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.Hierarchical,
        gpu_cache_size=gpu_cache, storage=ps,
        optimize_for_training=False, device=DEVICE)
    model = TwoLayerModel(emb_a, emb_b)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        keys_path = os.path.join(tmpdir, "keys.npy")
        values_path = os.path.join(tmpdir, "values.npy")
        np.save(keys_path, keys.numpy())
        np.save(values_path, values.numpy())
        save_nve(model, save_dir,
                 ps_data_paths={"emb_a": (keys_path, values_path)})

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)

        refs = [l["storage_ref"] for l in meta["layers"]]
        assert refs[0] == refs[1], "Shared PS must produce a single storage_ref"
        assert len(meta["resources"]["remote_ps"]) == 1

        del model, ps, emb_a, emb_b
        layers = load_nve_layers(save_dir)
        assert len(layers) == 2
        assert layers[0].storage is layers[1].storage, \
            "Loaded layers must share the same storage instance"
    print("PASS: shared PS within model round-trips correctly")


@requires_custom_remote
def test_cross_model_registry_sharing():
    """Two models exported from the same process sharing a PS reuse one instance on load."""
    num_emb, emb_size, gpu_cache = 128, 4, 512 * 1024

    ps = _make_custom_remote_ps(num_emb, emb_size)

    model_a = torch.nn.Module()
    model_a.emb = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.Hierarchical,
        gpu_cache_size=gpu_cache, storage=ps,
        optimize_for_training=False, device=DEVICE)

    model_b = torch.nn.Module()
    model_b.emb = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.Hierarchical,
        gpu_cache_size=gpu_cache, storage=ps,
        optimize_for_training=False, device=DEVICE)

    with tempfile.TemporaryDirectory() as tmpdir:
        dir_a = os.path.join(tmpdir, "model_a")
        dir_b = os.path.join(tmpdir, "model_b")
        save_nve(model_a, dir_a)
        save_nve(model_b, dir_b)

        # Both exports from the same process → same id() → same storage_ref key
        with open(os.path.join(dir_a, "metadata.json")) as f:
            meta_a = json.load(f)
        with open(os.path.join(dir_b, "metadata.json")) as f:
            meta_b = json.load(f)
        ref_a = meta_a["layers"][0]["storage_ref"]
        ref_b = meta_b["layers"][0]["storage_ref"]
        assert ref_a == ref_b, "Same PS object must produce the same resource key"

        del model_a, model_b, ps

        # Load both models with a shared registry — second load must hit the registry
        registry = {}
        layers_a = load_nve_layers(dir_a, registry=registry)
        layers_b = load_nve_layers(dir_b, registry=registry)
        assert layers_a[0].storage is layers_b[0].storage, \
            "Cross-model load with shared registry must reuse the same PS instance"
    print("PASS: cross-model registry sharing works")


def test_resource_remap():
    """resource_remap redirects a file key to an existing registry entry."""
    num_emb, emb_size, gpu_cache = 256, 8, 512 * 1024

    mb = nve.ManagedMemBlock(emb_size, num_emb, nve.DataType_t.Float32,
                             [torch.cuda.current_device()])
    model = torch.nn.Module()
    model.emb = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.LinearUVM,
        gpu_cache_size=gpu_cache, storage=mb,
        optimize_for_training=False, device=DEVICE)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)
        original_key = meta["layers"][0]["storage_ref"]

        # Simulate: build the memblock via first load, then redirect a second
        # load's key to the already-registered object via remap.
        registry = {}
        layers_a = load_nve_layers(save_dir, registry=registry)
        existing_key = original_key

        # Remap a fictitious key → existing_key (as if a different export used it)
        fake_key = "mb-9999999999"
        # Patch the metadata file to use the fake key
        meta["layers"][0]["storage_ref"] = fake_key
        meta["resources"]["memblocks"][fake_key] = meta["resources"]["memblocks"].pop(original_key)
        # Rename the weight file too
        import shutil
        shutil.copy(
            os.path.join(save_dir, "weights", original_key + ".nve"),
            os.path.join(save_dir, "weights", fake_key + ".nve"))
        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(meta, f)

        layers_b = load_nve_layers(save_dir, registry=registry,
                                   resource_remap={fake_key: existing_key})
        assert layers_a[0].storage is layers_b[0].storage, \
            "resource_remap must redirect to the existing registry entry"
    print("PASS: resource_remap redirects to existing registry entry")


def test_embed_config_roundtrip():
    """Non-default EmbedLayerConfig fields survive export → load."""
    num_emb, emb_size, gpu_cache = 256, 8, 512 * 1024
    config = {"kernel_mode": 2, "logging_interval": 100,
              "kernel_mode_value_1": 7, "kernel_mode_value_2": 9, "max_modify_size": 1024,
              "default_row_index": 3,
              # non-empty values are HostLayer/Hierarchical-only (covered by
              # test_host_cpu.py); empty is legal everywhere and round-trips
              "default_embedding": [],
              # True is HostLayer-only (covered by test_host_cpu.py)
              "disable_threadpool": False,
              # used by pooled lookups only; NVEmbedding stores it too
              "bounds_check_mode": "warning"}

    # Cover both NVEmbedding and the bag path (which forwards config separately).
    emb = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.LinearUVM,
        gpu_cache_size=gpu_cache,
        optimize_for_training=False, device=DEVICE, config=config)
    bag = nve_layers.NVEmbeddingBag(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.LinearUVM, "sum",
        gpu_cache_size=gpu_cache,
        optimize_for_training=False, device=DEVICE, config=config)
    model = TwoLayerModel(emb, bag)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)
        for layer in meta["layers"]:
            assert layer["config"] == config, \
                "Exported config must match the layer's config"

        layers = load_nve_layers(save_dir)
        assert len(layers) == 2
        for loaded in layers:
            for k, v in config.items():
                assert getattr(loaded.config, k) == v, \
                    f"Loaded config.{k}={getattr(loaded.config, k)} != {v}"
    print("PASS: EmbedLayerConfig round-trips through export/load")


def test_future_version_raises():
    """metadata.json with version > current raises a clear error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        model = SimpleModel(optimize_for_training=False)
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)
        meta["version"] = meta["version"] + 100
        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(meta, f)

        with pytest.raises(RuntimeError, match="schema version"):
            load_nve_layers(save_dir)
    print("PASS: future schema version raises RuntimeError")


def _downgrade_metadata_to_v2(save_dir):
    """Rewrites a v3 export's metadata.json as the v2 writer produced it (no "collections")."""
    path = os.path.join(save_dir, "metadata.json")
    with open(path) as f:
        meta = json.load(f)
    assert meta["version"] == 3 and meta["collections"] == []
    meta["version"] = 2
    del meta["collections"]
    with open(path, "w") as f:
        json.dump(meta, f)


@pytest.mark.parametrize("loader", ["load_nve_layers", "load", "load_aot"])
def test_v2_backward_compat_load(loader):
    """A v2 metadata.json (pre-collections) still loads through every loader."""
    num_emb, emb_size, gpu_cache = 512, 8, 1024 * 1024
    shared_mb = nve.ManagedMemBlock(emb_size, num_emb, nve.DataType_t.Float32,
                                    [torch.cuda.current_device()])
    layers = [nve_layers.NVEmbedding(num_emb, emb_size, torch.float32,
                                     nve_layers.LayerType.LinearUVM, gpu_cache_size=gpu_cache,
                                     storage=shared_mb, optimize_for_training=False,
                                     device=DEVICE)
              for _ in range(2)]
    layers[0].weight.data.copy_(torch.randn(num_emb, emb_size, device=DEVICE))
    model = TwoLayerModel(*layers)
    keys = torch.randint(0, num_emb, (32,), device=DEVICE, dtype=torch.int64)
    expected = model(keys)

    with tempfile.TemporaryDirectory() as save_dir:
        if loader == "load_aot":
            export_aot(model, (keys,), save_dir)
        else:
            nve_export(model, (keys,), save_dir)
        _downgrade_metadata_to_v2(save_dir)

        if loader == "load_nve_layers":
            loaded = load_nve_layers(save_dir)
            assert len(loaded) == 2
            assert loaded[0].storage is loaded[1].storage
            actual = loaded[0](keys) + loaded[1](keys)
        elif loader == "load":
            module, loaded = nve_load(save_dir)
            actual = module(keys)
        else:
            aot_loader, loaded = load_aot(save_dir)
            actual = aot_loader.run([keys])[0]
        torch.testing.assert_close(actual, expected)


def test_v1_legacy_load():
    """A v1 (flat array) metadata.json still loads correctly."""
    num_emb, emb_size, gpu_cache = 256, 8, 512 * 1024
    model = torch.nn.Module()
    model.emb = nve_layers.NVEmbedding(
        num_emb, emb_size, torch.float32,
        nve_layers.LayerType.LinearUVM,
        gpu_cache_size=gpu_cache,
        optimize_for_training=False, device=DEVICE)

    keys = torch.arange(16, dtype=torch.int64, device=DEVICE)
    expected = model.emb(keys)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)

        # Read the exported metadata and convert it to a v1 flat array manually
        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta_v2 = json.load(f)

        layer0 = meta_v2["layers"][0]
        ref = layer0["storage_ref"]
        mb_cfg = meta_v2["resources"]["memblocks"][ref]

        # Build a v1-style layer entry
        v1_entry = {k: v for k, v in layer0.items() if k != "storage_ref"}
        v1_entry["memblock_type"] = mb_cfg["type"]
        v1_metadata = [v1_entry]

        # Rename weight file to the old per-layer naming
        module_path = layer0["module_path"]
        old_name = module_path.replace(".", "_") + ".nve"
        import shutil
        nve_files = os.listdir(os.path.join(save_dir, "weights"))
        shutil.copy(
            os.path.join(save_dir, "weights", nve_files[0]),
            os.path.join(save_dir, "weights", old_name))

        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(v1_metadata, f)

        del model
        layers = load_nve_layers(save_dir)
        assert len(layers) == 1
        actual = layers[0](keys)
        assert torch.allclose(expected, actual, atol=1e-6), \
            f"v1 load mismatch: {(expected - actual).abs().max():.2e}"
    print("PASS: v1 legacy metadata.json loads correctly")


def test_geometry_mismatch_raises():
    """A storage_ref whose geometry disagrees with the layer raises on load."""
    model = SimpleModel(optimize_for_training=False)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)

        # Corrupt the resource's num_rows
        ref = meta["layers"][0]["storage_ref"]
        meta["resources"]["memblocks"][ref]["num_rows"] = 9999
        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(meta, f)

        with pytest.raises(ValueError, match="num_rows"):
            load_nve_layers(save_dir)
    print("PASS: geometry mismatch raises ValueError")


def test_memblock_dtype_mismatch_raises():
    """A storage_ref whose dtype disagrees with the layer raises on load."""
    model = SimpleModel(optimize_for_training=False)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir)

        with open(os.path.join(save_dir, "metadata.json")) as f:
            meta = json.load(f)

        ref = meta["layers"][0]["storage_ref"]
        meta["layers"][0]["dtype"] = "qint8_rowwise_f32"
        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(meta, f)

        with pytest.raises(ValueError, match=f"Resource '{ref}' dtype"):
            load_nve_layers(save_dir)
    print("PASS: memblock dtype mismatch raises ValueError")


# ---------------------------------------------------------------------------
# Rowwise-quantized storage
# ---------------------------------------------------------------------------

def _rowwise_rows(qtype, num_rows, emb_size):
    from pynve.torch.nve_dtypes import quantize_rowwise
    x = torch.randn(num_rows, emb_size) * torch.linspace(0.5, 3.0, num_rows)[:, None] + 1.0
    return quantize_rowwise(x, qtype)


@pytest.mark.parametrize("aot", [False, True], ids=["export", "aot"])
def test_rowwise_export_gpu_layer(aot):
    """A quantized GPULayer keeps every scale byte through .nve weights and reload."""
    qtype = nve.DataType_t.QInt8RowwiseF16
    raw = _rowwise_rows(qtype, NUM_EMB, EMB_SIZE)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nve_layers.NVEmbedding(
                NUM_EMB, EMB_SIZE, qtype, nve_layers.LayerType.GPULayer,
                weight_init=raw, optimize_for_training=False, device=DEVICE)

        def forward(self, keys):
            return self.emb(keys)

    model = M()
    keys = torch.tensor([0, 3, 77, NUM_EMB - 1], dtype=torch.int64, device=DEVICE)
    expected = model(keys)
    assert expected.dtype == torch.float16

    with tempfile.TemporaryDirectory() as save_dir:
        (export_aot if aot else nve_export)(model, (keys,), save_dir)
        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        layer0 = metadata["layers"][0]
        assert layer0["dtype"] == "qint8_rowwise_f16"
        assert metadata["resources"]["memblocks"][layer0["storage_ref"]]["dtype"] == "qint8_rowwise_f16"
        del model

        if aot:
            loader, layers = load_aot(save_dir)
            actual = loader.run([keys])[0]
        else:
            loaded, layers = nve_load(save_dir)
            actual = loaded(keys)
        assert layers[0].storage_data_type == qtype
        # Decoding reads every code and scale byte that was reloaded from the .nve file.
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)


@requires_nvhm
def test_rowwise_export_hierarchical():
    """Quantized Hierarchical layer: PS rows reload from a uint8 .npy through ps_data_paths."""
    qtype = nve.DataType_t.QUint8RowwiseF32
    num_rows = 512
    raw = _rowwise_rows(qtype, num_rows, HIER_EMB_SIZE)
    with tempfile.TemporaryDirectory() as tmpdir:
        keys_path = os.path.join(tmpdir, "keys.npy")
        values_path = os.path.join(tmpdir, "values.npy")
        np.save(keys_path, np.arange(num_rows, dtype=np.int64))
        np.save(values_path, raw.numpy())
        ps = nve_ps.NVEParameterServer(0, HIER_EMB_SIZE, qtype)
        ps.load_from_file(keys_path, values_path)

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nve_layers.NVEmbedding(
                    num_rows, HIER_EMB_SIZE, qtype, nve_layers.LayerType.Hierarchical,
                    gpu_cache_size=HIER_GPU_CACHE, storage=ps,
                    optimize_for_training=False, device=DEVICE)

            def forward(self, keys):
                return self.emb(keys)

        model = M()
        keys = torch.tensor([0, 10, 50, num_rows - 1], dtype=torch.int64, device=DEVICE)
        expected = model(keys)

        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir, ps_data_paths={"emb": (keys_path, values_path)})
        with open(os.path.join(save_dir, "metadata.json")) as f:
            metadata = json.load(f)
        layer0 = metadata["layers"][0]
        assert layer0["dtype"] == "quint8_rowwise_f32"
        assert metadata["resources"]["remote_ps"][layer0["storage_ref"]]["data_type"] == "quint8_rowwise_f32"

        del model, ps
        layers = load_nve_layers(save_dir)
        actual = layers[0](keys)
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)


@requires_nvhm
def test_save_load_hierarchical_fp16_npy():
    """float16 PS rows reload from a '<f2' .npy through ps_data_paths."""
    num_rows = 512
    values = (torch.arange(num_rows * HIER_EMB_SIZE, dtype=torch.float32) / 7).reshape(num_rows, HIER_EMB_SIZE)
    with tempfile.TemporaryDirectory() as tmpdir:
        keys_path = os.path.join(tmpdir, "keys.npy")
        values_path = os.path.join(tmpdir, "values.npy")
        np.save(keys_path, np.arange(num_rows, dtype=np.int64))
        np.save(values_path, values.half().numpy())
        ps = nve_ps.NVEParameterServer(0, HIER_EMB_SIZE, torch.float16)
        ps.load_from_file(keys_path, values_path)

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nve_layers.NVEmbedding(
                    num_rows, HIER_EMB_SIZE, torch.float16, nve_layers.LayerType.Hierarchical,
                    gpu_cache_size=HIER_GPU_CACHE, storage=ps,
                    optimize_for_training=False, device=DEVICE)

            def forward(self, keys):
                return self.emb(keys)

        model = M()
        keys = torch.tensor([0, 10, 50, num_rows - 1], dtype=torch.int64, device=DEVICE)
        expected = model(keys)
        assert torch.equal(expected.cpu(), values.half()[keys.cpu()])

        save_dir = os.path.join(tmpdir, "export")
        save_nve(model, save_dir, ps_data_paths={"emb": (keys_path, values_path)})
        del model, ps
        layers = load_nve_layers(save_dir)
        assert torch.equal(layers[0](keys), expected)


def test_rowwise_legacy_float_dtype_strings_parse():
    """Older metadata spelled float dtypes as torch names; both spellings still load."""
    from pynve.torch.nve_dtypes import parse_dtype
    assert parse_dtype("torch.float32") == nve.DataType_t.Float32
    assert parse_dtype("float16") == nve.DataType_t.Float16
    assert parse_dtype("qint8_rowwise_f32") == nve.DataType_t.QInt8RowwiseF32
    with pytest.raises(ValueError):
        parse_dtype("bogus")


if __name__ == "__main__":
    test_export_and_load()
    test_export_config_nve_parameter_server()
    test_plugin_ps_export_config()
    test_plugin_ps_export_load_roundtrip()
    test_shared_memblock_within_model()
    test_memblock_resource_descriptor_records_actual_type()
    test_memblock_resource_descriptor_rejects_unserializable_type()
    test_gcd_memblock_type()
    test_collect_resources_resolves_user_blocks()
    test_host_layer_default_block_roundtrip()
    test_build_memblock_unsupported_type_raises()
    test_future_version_raises()
    test_v1_legacy_load()
    test_geometry_mismatch_raises()
