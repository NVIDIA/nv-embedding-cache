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

# NVEmbeddingBagCollection / NVEmbeddingCollection: one op that looks up several tables
# concurrently (docs/aoti_parallel_lookup_plan.md, M1 tests 1-9).

import ctypes
import gc
import os
import tempfile
import threading
import time

import pytest
import torch

import pynve.nve as nve
import pynve.torch.nve_ps as nve_ps
from pynve.torch import HAS_TORCH_OPS
from pynve.torch.nve_layer_collections import (NVEmbeddingBagCollection, NVEmbeddingBagConfig,
                                        NVEmbeddingCollection, NVEmbeddingConfig)
from pynve.torch.nve_layers import LayerType

pytestmark = pytest.mark.skipif(not HAS_TORCH_OPS, reason="needs the nve_ops torch library")

CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
DEVICES = ([torch.device("cuda", 0)] if CUDA else []) + [torch.device("cpu")]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_batch(num_rows_per_feature, batch_size, device, *, max_len=4, empty_features=(),
                seed=0, weights_dtype=None):
    """Flat feature-major (values, offsets[, weights]) with random bag sizes."""
    gen = torch.Generator().manual_seed(seed)
    num_features = len(num_rows_per_feature)
    lengths = torch.randint(0, max_len + 1, (num_features, batch_size), generator=gen)
    for f in empty_features:
        lengths[f] = 0
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.flatten().cumsum(0)])
    values = torch.cat([torch.randint(0, rows, (int(lengths[f].sum()),), generator=gen)
                        for f, rows in enumerate(num_rows_per_feature)])
    weights = None
    if weights_dtype is not None:
        weights = torch.rand(values.numel(), generator=gen).to(weights_dtype).to(device)
    return values.to(device), offsets.to(device), weights


def _feature_slices(offsets, num_features):
    batch_size = (offsets.numel() - 1) // num_features
    o = offsets.cpu()
    for f in range(num_features):
        bags = o[f * batch_size:(f + 1) * batch_size + 1]
        yield f, int(bags[0]), int(bags[-1]), (bags - bags[0])


def _reference_pooled(ebc, values, offsets, weights=None, modes=None):
    """Per-feature lookups through the collection's own NVEmbeddingBag layers."""
    owners = {f: cfg_name for cfg_name, layer in ebc.embeddings.items()
              for f in ebc._features_of[cfg_name]}
    cols = []
    for f, start, end, bags in _feature_slices(offsets, len(ebc.feature_names)):
        name = owners[ebc.feature_names[f]]
        layer = ebc.embeddings[name]
        batch_size = bags.numel() - 1
        if end == start:
            cols.append(torch.zeros(batch_size, layer.embedding_size, dtype=layer.data_type,
                                    device=values.device))
            continue
        w = weights[start:end].contiguous() if weights is not None else None
        mode = (modes or {}).get(name)
        cols.append(layer(values[start:end].contiguous(), bags.to(values.device).contiguous(), w,
                          mode_override=mode))
    return torch.cat(cols, dim=1)


def _reference_unpooled(ec, values, offsets):
    owners = {f: name for name in ec.embeddings for f in ec._features_of[name]}
    outs = []
    for f, start, end, _ in _feature_slices(offsets, len(ec.feature_names)):
        layer = ec.embeddings[owners[ec.feature_names[f]]]
        if end == start:
            outs.append(torch.empty(0, layer.embedding_size, dtype=layer.data_type,
                                    device=values.device))
        else:
            outs.append(layer(values[start:end].contiguous()))
    return outs


def _with_feature_map(collection, tables):
    collection._features_of = {cfg.name: (list(cfg.feature_names) or [cfg.name]) for cfg in tables}
    return collection


def _abseil_ps(num_rows, dim, dtype, seed):
    weight = torch.randn(num_rows, dim, generator=torch.Generator().manual_seed(seed)).to(dtype)
    return nve_ps.NVEParameterServer(
        num_rows, dim, dtype, ps_type=nve.Abseil,
        initializer=nve_ps.SimpleInitializer(num_rows, dim, dtype, init_tensor=weight))


def _bag_tables(device, dtype=torch.float32):
    """Mixed layer types, differing dims, several features per table."""
    gen = torch.Generator().manual_seed(1)
    if device.type == "cpu":
        return [
            NVEmbeddingBagConfig("t0", 100, 8, ["f0", "f1"], data_type=dtype,
                                 layer_type=LayerType.HostLayer,
                                 weight_init=torch.randn(100, 8, generator=gen)),
            NVEmbeddingBagConfig("t1", 60, 16, ["f2"], data_type=dtype, pooling="mean",
                                 layer_type=LayerType.HostLayer,
                                 weight_init=torch.randn(60, 16, generator=gen)),
            NVEmbeddingBagConfig("t2", 40, 4, ["f3"], data_type=dtype,
                                 layer_type=LayerType.HostLayer,
                                 storage=_abseil_ps(40, 4, dtype, seed=2)),
        ]
    tables = [
        NVEmbeddingBagConfig("t0", 100, 8, ["f0", "f1"], data_type=dtype,
                             layer_type=LayerType.GPULayer,
                             weight_init=torch.randn(100, 8, generator=gen)),
        NVEmbeddingBagConfig("t1", 60, 16, ["f2"], data_type=dtype, pooling="mean",
                             layer_type=LayerType.LinearUVM, gpu_cache_size=1 << 12,
                             weight_init=torch.randn(60, 16, generator=gen)),
    ]
    if dtype == torch.float32:
        tables += [
            NVEmbeddingBagConfig("t2", 40, 4, ["f3"], layer_type=LayerType.Hierarchical,
                                 gpu_cache_size=1 << 10, storage=_abseil_ps(40, 4, dtype, seed=2)),
            NVEmbeddingBagConfig("t3", 30, 8, ["f4", "f5"], layer_type=LayerType.HostLayer,
                                 weight_init=torch.randn(30, 8, generator=gen)),
        ]
    return tables


def _rows_per_feature(tables):
    return [cfg.num_embeddings for cfg in tables for _ in (cfg.feature_names or [cfg.name])]


def _make_ebc(tables, device, **kwargs):
    return _with_feature_map(NVEmbeddingBagCollection(tables, device=device, **kwargs), tables)


def _fault_plugin():
    """Path/name of the tests-only fault plugin, or None if it can't be loaded."""
    candidates = [os.environ.get("NVE_TEST_FAULT_PLUGIN"), "libnve-test-plugin-fault.so"]
    for candidate in filter(None, candidates):
        try:
            ctypes.CDLL(candidate)
            return candidate
        except OSError:
            continue
    return None


FAULT_PLUGIN = _fault_plugin()
requires_fault_plugin = pytest.mark.skipif(
    FAULT_PLUGIN is None,
    reason="libnve-test-plugin-fault.so not found (set NVE_TEST_FAULT_PLUGIN or LD_LIBRARY_PATH)")


def _fault_table_config(name, dim, *, delay_ms=0, operation_status=0):
    """HostLayer table over the fault plugin: every lookup calls find (no cache)."""
    table_config = {"report_row_size": dim * 4, "find_delay_ms": delay_ms,
                    "operation_status": operation_status}
    ps = nve_ps.NVEParameterServer(0, dim, torch.float32, plugin_name=FAULT_PLUGIN,
                                   table_config=table_config)
    return NVEmbeddingBagConfig(name, 1000, dim, layer_type=LayerType.HostLayer, storage=ps)


# ---------------------------------------------------------------------------
# 1. EmbeddingBag collection equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("batch_size", [1, 5, 64])
def test_ebc_matches_per_table(device, batch_size):
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), batch_size, device)
    out = ebc(values, offsets)
    assert out.shape == (batch_size, ebc.offset_per_key[-1])
    torch.testing.assert_close(out, _reference_pooled(ebc, values, offsets))


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_ebc_weighted(device):
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device, is_weighted=True)
    values, offsets, weights = _make_batch(_rows_per_feature(tables), 16, device,
                                           weights_dtype=torch.float32)
    torch.testing.assert_close(ebc(values, offsets, weights),
                               _reference_pooled(ebc, values, offsets, weights))


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_ebc_pooling_override(device):
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 8, device)
    all_mean = {cfg.name: "mean" for cfg in tables}
    torch.testing.assert_close(ebc(values, offsets, pooling="mean"),
                               _reference_pooled(ebc, values, offsets, modes=all_mean))
    override = {"t0": "mean", "t1": "sum"}
    torch.testing.assert_close(ebc(values, offsets, pooling=override),
                               _reference_pooled(ebc, values, offsets, modes=override))
    # Overrides are per call: the construction defaults come back.
    torch.testing.assert_close(ebc(values, offsets), _reference_pooled(ebc, values, offsets))


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_ebc_empty_feature_and_empty_batch(device):
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    rows = _rows_per_feature(tables)
    values, offsets, _ = _make_batch(rows, 6, device, empty_features=(1,))
    out = ebc(values, offsets)
    torch.testing.assert_close(out, _reference_pooled(ebc, values, offsets))
    cols = slice(ebc.offset_per_key[1], ebc.offset_per_key[2])
    assert torch.count_nonzero(out[:, cols]) == 0
    # B = 0: offsets holds just the trailing 0.
    empty = ebc(values[:0], torch.zeros(1, dtype=torch.int64, device=device))
    assert empty.shape == (0, ebc.offset_per_key[-1])


@requires_cuda
def test_ebc_fp16():
    device = torch.device("cuda", 0)
    tables = _bag_tables(device, dtype=torch.float16)
    ebc = _make_ebc(tables, device, is_weighted=True)
    values, offsets, weights = _make_batch(_rows_per_feature(tables), 32, device,
                                           weights_dtype=torch.float16)
    out = ebc(values, offsets, weights)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, _reference_pooled(ebc, values, offsets, weights))


@requires_cuda
def test_ebc_single_table():
    # One table runs inline on the caller stream (no workers).
    device = torch.device("cuda", 0)
    tables = _bag_tables(device)[:1]
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 12, device)
    torch.testing.assert_close(ebc(values, offsets), _reference_pooled(ebc, values, offsets))


# ---------------------------------------------------------------------------
# 2. Embedding collection equivalence
# ---------------------------------------------------------------------------

def _ec_tables(device):
    gen = torch.Generator().manual_seed(3)
    layer = LayerType.HostLayer if device.type == "cpu" else LayerType.GPULayer
    return [
        NVEmbeddingConfig("a", 50, 8, ["x", "y"], layer_type=layer,
                          weight_init=torch.randn(50, 8, generator=gen)),
        NVEmbeddingConfig("b", 70, 4, layer_type=layer,
                          weight_init=torch.randn(70, 4, generator=gen)),
    ]


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_ec_matches_per_table(device):
    tables = _ec_tables(device)
    ec = _with_feature_map(NVEmbeddingCollection(tables, device=device), tables)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 7, device, empty_features=(2,))
    outs = ec(values, offsets)
    refs = _reference_unpooled(ec, values, offsets)
    assert len(outs) == 3
    assert outs[2].shape == (0, 4)
    for out, ref in zip(outs, refs):
        torch.testing.assert_close(out, ref)


# ---------------------------------------------------------------------------
# 3. Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_validation(device):
    tables = _bag_tables(device)[:2]
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 4, device)

    with pytest.raises(RuntimeError, match="F \\* B \\+ 1"):
        ebc(values, offsets[:-1])
    with pytest.raises(ValueError, match="per_sample_weights"):
        ebc(values, offsets, torch.ones(values.numel(), device=device))
    with pytest.raises(ValueError, match="pooling"):
        ebc(values, offsets, pooling="max")
    with pytest.raises(ValueError, match="pooling"):
        ebc(values, offsets, pooling={"t0": "concat"})
    with pytest.raises(ValueError, match="unknown tables"):
        ebc(values, offsets, pooling={"nope": "sum"})
    with pytest.raises(TypeError, match="int64"):
        ebc(values.int(), offsets)
    other = torch.device("cpu") if device.type == "cuda" else None
    if other is not None:
        with pytest.raises(ValueError, match="device"):
            ebc(values.to(other), offsets.to(other))

    weighted = _make_ebc(_bag_tables(device)[:2], device, is_weighted=True)
    with pytest.raises(ValueError, match="per_sample_weights"):
        weighted(values, offsets)

    bad = _bag_tables(device)[:2]
    bad[1].feature_names = ["f0"]
    with pytest.raises(ValueError, match="one table only"):
        NVEmbeddingBagCollection(bad, device=device)
    bad = _bag_tables(device)[:1]
    bad[0].pooling = "max"
    with pytest.raises(ValueError, match="pooling"):
        NVEmbeddingBagCollection(bad, device=device)
    with pytest.raises(ValueError, match="inference-only"):
        NVEmbeddingBagCollection(_bag_tables(device)[:1], device=device,
                                 optimize_for_training=True)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("pooling_type", [int(nve.PoolingType_t.Concatenate), 99])
def test_pooled_op_rejects_non_pooling_types(device, pooling_type):
    # Calling the op directly bypasses the module's checks. The output has one row per bag, so
    # Concatenate (one row per key) must be rejected before any table writes into it.
    tables = _bag_tables(device)[:2]
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 4, device, max_len=8)
    assert values.numel() > offsets.numel() - 1
    pooling_types = ebc._pooling_types(None)
    pooling_types[0] = pooling_type
    with pytest.raises(RuntimeError, match="sum and mean pooling only"):
        torch.ops.nve_ops.collection_lookup_pooled(ebc.marker_tensor, values, offsets, None,
                                                   pooling_types, ebc.total_dim, ebc.dtype_tag)


_MALFORMED_CASES = {
    # Feature-major, F = 2, B = 3, values = [1, 2, 3 | 4, 5, 6]; the feature boundaries are valid.
    # {case: (offsets, per-feature bag sums with each bag clamped to its feature's keys)}
    # Feature 0's second bag ends before it starts: it is empty.
    "decreasing": ([0, 2, 1, 3, 4, 5, 6], [[1 + 2, 0, 2 + 3], [4, 5, 6]]),
    # Feature 1's first bag runs far past the feature's keys (truncated to them), which also
    # leaves its second bag decreasing (empty).
    "overlong": ([0, 1, 2, 3, 100, 5, 6], [[1, 2, 3], [4 + 5 + 6, 0, 6]]),
}
# GPULayer's pooling kernel (cuEmbed) doesn't clamp malformed offsets, so it isn't run on them.
_MALFORMED_LAYERS = [(torch.device("cpu"), LayerType.HostLayer)] + (
    [(torch.device("cuda", 0), lt) for lt in (LayerType.LinearUVM, LayerType.Hierarchical,
                                              LayerType.HostLayer)]
    if CUDA else [])


@pytest.mark.parametrize("case", sorted(_MALFORMED_CASES))
@pytest.mark.parametrize("device,layer_type", _MALFORMED_LAYERS,
                         ids=lambda p: p.type if isinstance(p, torch.device) else p.name)
def test_malformed_interior_offsets(device, layer_type, case):
    # Only the feature boundaries are checked up front. With bounds_check_mode 'none' the table
    # pools each bad bag clamped to its feature's keys: it never reads outside them, doesn't crash
    # or corrupt later lookups, and well-formed bags keep their values.
    dim = 4
    rows = torch.arange(10, dtype=torch.float32).unsqueeze(1).expand(10, dim).contiguous()
    kwargs = {"weight_init": rows}
    if layer_type in (LayerType.LinearUVM, LayerType.Hierarchical):
        kwargs["gpu_cache_size"] = 1 << 12
    if layer_type == LayerType.Hierarchical:
        kwargs = {"gpu_cache_size": 1 << 12, "storage": nve_ps.NVEParameterServer(
            10, dim, torch.float32, ps_type=nve.Abseil,
            initializer=nve_ps.SimpleInitializer(10, dim, torch.float32, init_tensor=rows))}
    ebc = NVEmbeddingBagCollection(
        [NVEmbeddingBagConfig("t", 10, dim, ["f0", "f1"], layer_type=layer_type, **kwargs)],
        device=device)
    values = torch.arange(1, 7, dtype=torch.int64, device=device)
    raw_offsets, expected = _MALFORMED_CASES[case]
    offsets = torch.tensor(raw_offsets, dtype=torch.int64, device=device)

    out = ebc(values, offsets)
    torch.testing.assert_close(out.cpu(), torch.cat(
        [torch.tensor(sums, dtype=torch.float32).unsqueeze(1).expand(3, dim) for sums in expected],
        dim=1))

    # A later well-formed lookup is unaffected (no sticky CUDA error, no corrupted state).
    good = ebc(values, torch.arange(7, dtype=torch.int64, device=device))
    torch.testing.assert_close(good.cpu(), torch.cat(
        [torch.arange(1, 4, dtype=torch.float32).unsqueeze(1).expand(3, dim),
         torch.arange(4, 7, dtype=torch.float32).unsqueeze(1).expand(3, dim)], dim=1))


# ---------------------------------------------------------------------------
# 4. Stream ordering
# ---------------------------------------------------------------------------

@requires_cuda
def test_inputs_from_side_stream():
    device = torch.device("cuda", 0)
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 256, device, max_len=8)
    expected = _reference_pooled(ebc, values, offsets)

    side = torch.cuda.Stream()
    stale_values = torch.zeros_like(values)
    stale_offsets = torch.zeros_like(offsets)
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        # The real inputs land only after a long kernel on the side stream: a collection that
        # didn't order its private streams after the caller stream would read the zeros.
        torch.cuda._sleep(50_000_000)
        stale_values.copy_(values)
        stale_offsets.copy_(offsets)
        out = ebc(stale_values, stale_offsets)
        result = out.clone()
    torch.cuda.synchronize()
    torch.testing.assert_close(result, expected)


_COLLECTION_CONFIGS = [None, {"serialize": False}, {"serialize": True}]


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("config", _COLLECTION_CONFIGS, ids=str)
def test_collection_config_results(device, config):
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device, config=config)
    assert ebc.config == (config or {})
    for batch_size, seed in [(5, 50), (64, 51)]:
        values, offsets, _ = _make_batch(_rows_per_feature(tables), batch_size, device, seed=seed)
        torch.testing.assert_close(ebc(values, offsets), _reference_pooled(ebc, values, offsets))

    ec_tables = _ec_tables(device)
    ec = _with_feature_map(NVEmbeddingCollection(ec_tables, device=device, config=config),
                           ec_tables)
    values, offsets, _ = _make_batch(_rows_per_feature(ec_tables), 7, device, seed=52)
    for got, want in zip(ec(values, offsets), _reference_unpooled(ec, values, offsets),
                         strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("config,match", [
    ({"serialize": "yes"}, "serialize must be a boolean"),
    ({"threads": 4}, "Unsupported collection config field 'threads'"),
])
def test_collection_config_validation(config, match):
    device = torch.device("cpu")
    with pytest.raises(RuntimeError, match=match):
        NVEmbeddingBagCollection(_bag_tables(device)[:2], device=device, config=config)
    with pytest.raises(TypeError, match="config must be a dict"):
        NVEmbeddingBagCollection(_bag_tables(device)[:2], device=device, config="serialize")


# ---------------------------------------------------------------------------
# 5. Overlap
# ---------------------------------------------------------------------------

@requires_fault_plugin
@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_tables_overlap(device):
    delay_ms = 300
    tables = [_fault_table_config("slow0", 8, delay_ms=delay_ms),
              _fault_table_config("slow1", 8, delay_ms=delay_ms)]
    ebc = _make_ebc(tables, device)
    values, offsets, _ = _make_batch([1000, 1000], 4, device, max_len=2)
    values, offsets = values, offsets.clone()
    offsets[1:] = offsets[1:].clamp(min=1)  # at least one key per feature, so find runs
    values = torch.zeros(int(offsets[-1]), dtype=torch.int64, device=device)

    ebc(values, offsets)  # warm-up: per-stream workers, streams and contexts
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    ebc(values, offsets)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1e3
    # Serial would take >= 2 * delay.
    assert delay_ms <= elapsed_ms < 1.5 * delay_ms, f"forward took {elapsed_ms:.0f} ms"


@requires_fault_plugin
@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_tables_serialized(device):
    """A serialized collection runs its tables in turn instead of overlapping them."""
    delay_ms = 300
    tables = [_fault_table_config("slow0", 8, delay_ms=delay_ms),
              _fault_table_config("slow1", 8, delay_ms=delay_ms)]
    ebc = _make_ebc(tables, device, config={"serialize": True})
    _, offsets, _ = _make_batch([1000, 1000], 4, device, max_len=2)
    offsets = offsets.clone()
    offsets[1:] = offsets[1:].clamp(min=1)  # at least one key per feature, so find runs
    values = torch.zeros(int(offsets[-1]), dtype=torch.int64, device=device)

    ebc(values, offsets)  # warm-up: streams and contexts
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    ebc(values, offsets)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1e3
    assert elapsed_ms >= 2 * delay_ms, f"forward took {elapsed_ms:.0f} ms"


# ---------------------------------------------------------------------------
# 6. Failure in one table
# ---------------------------------------------------------------------------

@requires_fault_plugin
@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_failure_in_one_table(device):
    delay_ms = 300
    tables = [_fault_table_config("slow", 8, delay_ms=delay_ms),
              _fault_table_config("broken", 8, operation_status=3)]
    ebc = _make_ebc(tables, device)
    offsets = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    values = torch.zeros(2, dtype=torch.int64, device=device)

    for _ in range(2):  # the collection stays usable after a failure
        start = time.perf_counter()
        with pytest.raises(Exception, match="injected"):
            ebc(values, offsets)
        # The healthy (slow) table was joined before the error surfaced.
        assert (time.perf_counter() - start) * 1e3 >= delay_ms
    out = ebc.embeddings["slow"](values[:1].contiguous(), offsets[:2].contiguous())
    assert out.shape == (1, 8)


@requires_fault_plugin
@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_failure_in_several_tables(device):
    # Every failure is reported: one combined error naming each failed table.
    tables = [_fault_table_config("broken0", 8, operation_status=3),
              _fault_table_config("ok", 8),
              _fault_table_config("broken2", 8, operation_status=3)]
    ebc = _make_ebc(tables, device)
    offsets = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    values = torch.zeros(3, dtype=torch.int64, device=device)
    with pytest.raises(Exception, match="2 collection table lookups failed") as info:
        ebc(values, offsets)
    message = str(info.value)
    assert "table 0: " in message and "table 2: " in message and "table 1: " not in message
    assert message.count("injected") == 2


# ---------------------------------------------------------------------------
# 7. Concurrency
# ---------------------------------------------------------------------------

@requires_cuda
def test_two_threads_two_streams():
    device = torch.device("cuda", 0)
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    batches = [_make_batch(_rows_per_feature(tables), 32, device, seed=s)[:2] for s in range(4)]
    expected = [_reference_pooled(ebc, v, o) for v, o in batches]
    torch.cuda.synchronize()
    errors = []

    def worker(index):
        try:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for it in range(20):
                    b = (index + it) % len(batches)
                    out = ebc(*batches[b])
                    stream.synchronize()
                    torch.testing.assert_close(out, expected[b])
        except Exception as e:  # noqa: BLE001 - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


# ---------------------------------------------------------------------------
# 8. In-process AOTI
# ---------------------------------------------------------------------------

class _EBCModel(torch.nn.Module):
    def __init__(self, ebc):
        super().__init__()
        self.ebc = ebc

    def forward(self, values, offsets):
        return self.ebc(values, offsets) * 2.0


class _ECModel(torch.nn.Module):
    def __init__(self, ec):
        super().__init__()
        self.ec = ec

    def forward(self, values, offsets):
        return [t * 2.0 for t in self.ec(values, offsets)]


def _aoti_loader(model, example, num_features, device, marker_fqn):
    from torch._C._aoti import AOTIModelPackageLoader
    # offsets gets its own dynamic size: declaring it as the derived dim `F * batch + 1` makes
    # AOTInductor recover `batch` in floating point ((size - 1) / F, truncated), which is off by
    # one for some sizes. With an independent size the op's fake computes B = (size - 1) // F.
    num_values = torch.export.Dim("num_values", min=2, max=1 << 20)
    num_offsets = torch.export.Dim("num_offsets", min=2 * num_features + 1, max=1 << 20)
    exported = torch.export.export(
        model, example, dynamic_shapes={"values": {0: num_values}, "offsets": {0: num_offsets}})
    tmp = tempfile.mkdtemp()
    path = torch._inductor.aoti_compile_and_package(
        exported, package_path=os.path.join(tmp, "model.pt2"),
        inductor_configs={"aot_inductor.use_runtime_constant_folding": True})
    loader = AOTIModelPackageLoader(path, "model", False, 1,
                                    device.index if device.type == "cuda" else -1)
    assert marker_fqn in loader.get_constant_fqns()
    return loader


def _bind_marker(loader, fqn, marker):
    for use_inactive in (False, True):
        loader.load_constants({fqn: marker}, use_inactive, False, True)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_aoti_ebc(device):
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    model = _EBCModel(ebc).eval()
    rows = _rows_per_feature(tables)
    example = _make_batch(rows, 8, device, seed=10)[:2]
    loader = _aoti_loader(model, example, len(rows), device, "ebc.marker_tensor")
    _bind_marker(loader, "ebc.marker_tensor", ebc.marker_tensor)
    for batch_size, seed in [(3, 11), (8, 12), (100, 13)]:
        values, offsets, _ = _make_batch(rows, batch_size, device, seed=seed)
        (out,) = loader.run([values, offsets])
        torch.testing.assert_close(out, _reference_pooled(ebc, values, offsets) * 2.0)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_aoti_ec(device):
    tables = _ec_tables(device)
    ec = _with_feature_map(NVEmbeddingCollection(tables, device=device), tables)
    model = _ECModel(ec).eval()
    rows = _rows_per_feature(tables)
    example = _make_batch(rows, 8, device, seed=20)[:2]
    loader = _aoti_loader(model, example, len(rows), device, "ec.marker_tensor")
    _bind_marker(loader, "ec.marker_tensor", ec.marker_tensor)
    for batch_size, seed in [(3, 21), (50, 22)]:
        values, offsets, _ = _make_batch(rows, batch_size, device, seed=seed)
        outs = loader.run([values, offsets])
        for out, ref in zip(outs, _reference_unpooled(ec, values, offsets), strict=True):
            torch.testing.assert_close(out, ref * 2.0)


# ---------------------------------------------------------------------------
# M2: export / load round trips
# ---------------------------------------------------------------------------

def _memblock_bag_tables(device):
    """Tables whose weights are saved with the export (no parameter server)."""
    gen = torch.Generator().manual_seed(5)
    if device.type == "cpu":
        layer_types = [LayerType.HostLayer, LayerType.HostLayer]
    else:
        layer_types = [LayerType.GPULayer, LayerType.LinearUVM]
    return [
        NVEmbeddingBagConfig("t0", 100, 8, ["f0", "f1"], layer_type=layer_types[0],
                             weight_init=torch.randn(100, 8, generator=gen)),
        NVEmbeddingBagConfig("t1", 60, 16, ["f2"], layer_type=layer_types[1], pooling="mean",
                             gpu_cache_size=1 << 12,
                             weight_init=torch.randn(60, 16, generator=gen)),
    ]


class _MixedModel(torch.nn.Module):
    """A collection next to a standalone layer, under a non-root path."""

    def __init__(self, ebc, single):
        super().__init__()
        self.sparse = torch.nn.Module()
        self.sparse.ebc = ebc
        self.single = single

    def forward(self, values, offsets):
        pooled = self.sparse.ebc(values, offsets)
        return pooled * 2.0, self.single(values)


def _mixed_model(device, config=None):
    from pynve.torch.nve_layers import NVEmbedding
    ebc = NVEmbeddingBagCollection(_memblock_bag_tables(device), device=device, config=config)
    layer_type = LayerType.HostLayer if device.type == "cpu" else LayerType.GPULayer
    single = NVEmbedding(100, 4, torch.float32, layer_type, optimize_for_training=False,
                         device=device,
                         weight_init=torch.randn(100, 4, generator=torch.Generator().manual_seed(6)))
    return _MixedModel(ebc, single).eval()


def _dynamic_shapes(num_features):
    return {"values": {0: torch.export.Dim("num_values", min=2, max=1 << 20)},
            "offsets": {0: torch.export.Dim("num_offsets", min=2 * num_features + 1,
                                            max=1 << 20)}}


def _check_metadata(save_dir):
    import json
    with open(os.path.join(save_dir, "metadata.json")) as f:
        doc = json.load(f)
    assert doc["version"] == 3
    (entry,) = doc["collections"]
    assert entry["module_path"] == "sparse.ebc" and entry["is_bag"] and not entry["is_weighted"]
    assert [t["module_path"] for t in entry["tables"]] == [
        "sparse.ebc.embeddings.t0", "sparse.ebc.embeddings.t1"]
    assert [t["feature_names"] for t in entry["tables"]] == [["f0", "f1"], ["f2"]]
    exported_layers = {layer["module_path"] for layer in doc["layers"]}
    assert {"sparse.ebc.embeddings.t0", "sparse.ebc.embeddings.t1", "single"} <= exported_layers


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_export_load_roundtrip(device):
    import pynve.torch.nve_export as nve_export
    model = _mixed_model(device)
    rows = [100, 100, 60]
    example = _make_batch(rows, 8, device, seed=30)[:2]
    save_dir = tempfile.mkdtemp()
    nve_export.export(model, example, save_dir, dynamic_shapes=_dynamic_shapes(len(rows)))
    _check_metadata(save_dir)

    module, loaded = nve_export.load(save_dir, device=device)
    collections = [m for m in loaded if isinstance(m, NVEmbeddingBagCollection)]
    assert len(collections) == 1 and collections[0].id == model.sparse.ebc.id
    for batch_size, seed in [(3, 31), (40, 32)]:
        values, offsets, _ = _make_batch(rows, batch_size, device, seed=seed)
        for got, want in zip(module(values, offsets), model(values, offsets), strict=True):
            torch.testing.assert_close(got, want)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_export_aot_load_aot_roundtrip(device):
    import pynve.torch.nve_export as nve_export
    model = _mixed_model(device)
    rows = [100, 100, 60]
    example = _make_batch(rows, 8, device, seed=40)[:2]
    save_dir = tempfile.mkdtemp()
    nve_export.export_aot(model, example, save_dir, dynamic_shapes=_dynamic_shapes(len(rows)))
    _check_metadata(save_dir)

    loader, loaded = nve_export.load_aot(save_dir, device=device)
    for batch_size, seed in [(3, 41), (40, 42)]:
        values, offsets, _ = _make_batch(rows, batch_size, device, seed=seed)
        got = loader.run([values, offsets])
        for g, w in zip(got, model(values, offsets), strict=True):
            torch.testing.assert_close(g, w)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("aot", [False, True], ids=["load", "load_aot"])
def test_export_keeps_collection_config(device, aot):
    import json
    import pynve.torch.nve_export as nve_export
    config = {"serialize": True}
    model = _mixed_model(device, config=config)
    rows = [100, 100, 60]
    example = _make_batch(rows, 8, device, seed=60)[:2]
    save_dir = tempfile.mkdtemp()
    export = nve_export.export_aot if aot else nve_export.export
    export(model, example, save_dir, dynamic_shapes=_dynamic_shapes(len(rows)))
    with open(os.path.join(save_dir, "metadata.json")) as f:
        assert json.load(f)["collections"][0]["config"] == config

    if aot:
        loader, loaded = nve_export.load_aot(save_dir, device=device)
        run = lambda v, o: loader.run([v, o])
    else:
        module, loaded = nve_export.load(save_dir, device=device)
        run = module
    (collection,) = [m for m in loaded if isinstance(m, NVEmbeddingBagCollection)]
    assert collection.config == config
    values, offsets, _ = _make_batch(rows, 16, device, seed=61)
    for got, want in zip(run(values, offsets), model(values, offsets), strict=True):
        torch.testing.assert_close(got, want)


def _alias_model(case, device):
    """A model that registers one NVE module under two paths."""
    from pynve.torch.nve_layers import NVEmbedding
    ebc = NVEmbeddingBagCollection(_memblock_bag_tables(device), device=device)
    model = torch.nn.Module()
    if case == "table_before_collection":
        model.t0 = ebc.embeddings["t0"]
        model.ebc = ebc
        return model, ["t0", "ebc.embeddings.t0"]
    if case == "table_after_collection":
        model.ebc = ebc
        model.t0 = ebc.embeddings["t0"]
        return model, ["ebc.embeddings.t0", "t0"]
    if case == "collection":
        model.a = ebc
        model.b = ebc
        return model, ["a", "b"]
    layer_type = LayerType.HostLayer if device.type == "cpu" else LayerType.GPULayer
    layer = NVEmbedding(10, 4, torch.float32, layer_type, optimize_for_training=False,
                        device=device)
    model.a = torch.nn.Module()
    model.a.emb = layer
    model.b = layer
    return model, ["a.emb", "b"]


@pytest.mark.parametrize("case", ["table_before_collection", "table_after_collection",
                                  "collection", "layer"])
def test_export_rejects_aliased_modules(case):
    import pynve.torch.nve_export as nve_export
    model, paths = _alias_model(case, DEVICES[0])
    save_dir = os.path.join(tempfile.mkdtemp(), "out")
    with pytest.raises(ValueError, match=" = ".join(paths)):
        nve_export.save_nve(model, save_dir)
    assert not os.path.exists(save_dir)


def test_export_entry_points_reject_aliased_modules():
    import pynve.torch.nve_export as nve_export
    device = DEVICES[0]
    model, _ = _alias_model("table_before_collection", device)
    example = _make_batch([100, 100, 60], 8, device, seed=50)[:2]
    for export_fn in (nve_export.export, nve_export.export_aot):
        with pytest.raises(ValueError, match="several module paths"):
            export_fn(model, example, tempfile.mkdtemp())


def _single_layer_export(save_dir):
    from pynve.torch.nve_layers import NVEmbedding
    import pynve.torch.nve_export as nve_export
    device = DEVICES[0]
    layer_type = LayerType.HostLayer if device.type == "cpu" else LayerType.GPULayer
    layer = NVEmbedding(10, 4, torch.float32, layer_type, optimize_for_training=False,
                        device=device,
                        weight_init=torch.randn(10, 4, generator=torch.Generator().manual_seed(7)))
    nve_export.save_nve(layer, save_dir)
    return layer, device


def test_export_without_collections_writes_v3():
    import json
    save_dir = tempfile.mkdtemp()
    _single_layer_export(save_dir)
    with open(os.path.join(save_dir, "metadata.json")) as f:
        doc = json.load(f)
    assert doc["version"] == 3 and doc["collections"] == []


# ---------------------------------------------------------------------------
# 9. Teardown
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_create_destroy_loop(device):
    rows = None
    for i in range(10):
        tables = _bag_tables(device)[:2]
        ebc = _make_ebc(tables, device)
        rows = _rows_per_feature(tables)
        values, offsets, _ = _make_batch(rows, 8, device, seed=i)
        if device.type == "cuda":
            for _ in range(3):
                with torch.cuda.stream(torch.cuda.Stream()):
                    ebc(values, offsets)
            torch.cuda.synchronize()
        else:
            ebc(values, offsets)
        del ebc
        gc.collect()


def _bound_tensor_ptrs(model):
    tensors = list(model.named_buffers()) + list(model.named_parameters())
    return {name: t.data_ptr() for name, t in tensors
            if name.endswith(("marker_tensor", "weight")) and not t.is_sparse}


@requires_cuda
@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_parent_move_keeps_bound_tensors(device):
    # The markers' data_ptr()s are the registry keys of the collection and its tables, and a
    # table's weight may be its storage: a parent's cuda()/cpu() must not relocate them.
    tables = _bag_tables(device)
    ebc = _make_ebc(tables, device)
    model = _EBCModel(ebc)
    ptrs = _bound_tensor_ptrs(model)
    assert "ebc.marker_tensor" in ptrs and len(ptrs) > len(tables) + 1  # markers + dense weights
    model.cpu() if device.type == "cuda" else model.cuda()
    assert _bound_tensor_ptrs(model) == ptrs
    values, offsets, _ = _make_batch(_rows_per_feature(tables), 8, device)
    torch.testing.assert_close(model(values, offsets), _reference_pooled(ebc, values, offsets) * 2.0)
