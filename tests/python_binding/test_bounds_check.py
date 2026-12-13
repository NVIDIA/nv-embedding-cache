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

"""NVEmbeddingBag's bounds_check_mode (the offset check of a standalone pooled lookup)."""

import json
import os
import re
import tempfile

import pytest
import torch

import pynve.nve as nve
import pynve.torch.nve_export as nve_export
import pynve.torch.nve_ps as nve_ps
from pynve.torch import HAS_TORCH_OPS
from pynve.torch.nve_layer_collections import NVEmbeddingBagCollection, NVEmbeddingBagConfig
from pynve.torch.nve_dtypes import quantize_rowwise
from pynve.torch.nve_layers import LayerType, NVEmbeddingBag

CUDA = torch.cuda.is_available()
DIM = 4
NUM_ROWS = 10

_LAYERS = [(torch.device("cpu"), LayerType.HostLayer)] + (
    [(torch.device("cuda", 0), lt) for lt in (LayerType.GPULayer, LayerType.LinearUVM,
                                              LayerType.Hierarchical, LayerType.HostLayer)]
    if CUDA else [])
_LAYER_IDS = lambda p: p.type if isinstance(p, torch.device) else p.name

# input = [1, 2, 3, 4, 5, 6] and row i is all i, so a bag pools to its key sum.
# {case: (offsets, first bad bag, pooled sums with every offset clamped to [0, N],
#  N = clamp(offsets[-1], 0, 6))}
_CASES = {
    "decreasing": ([0, 2, 1, 6], 1, [3, 0, 20]),
    "overlong": ([0, 1, 100, 6], 1, [1, 20, 0]),
    "past_end": ([0, 7, 6], 0, [21, 0]),
    "negative": ([-1, 2, 6], 0, [3, 18]),
    "last_past_end": ([0, 2, 9], 1, [3, 18]),
    "inner_endpoints": ([1, 9, 4], 0, [9, 0]),
}
NUM_KEYS = 6


def _rows():
    """Row i is all i, so a bag pools to its key sum."""
    return torch.arange(NUM_ROWS, dtype=torch.float32).unsqueeze(1).expand(NUM_ROWS, DIM).contiguous()


def _layer_kwargs(layer_type):
    if layer_type == LayerType.Hierarchical:
        return {"gpu_cache_size": 1 << 12, "storage": nve_ps.NVEParameterServer(
            NUM_ROWS, DIM, torch.float32, ps_type=nve.Abseil,
            initializer=nve_ps.SimpleInitializer(NUM_ROWS, DIM, torch.float32,
                                                 init_tensor=_rows()))}
    kwargs = {"weight_init": _rows()}
    if layer_type == LayerType.LinearUVM:
        kwargs["gpu_cache_size"] = 1 << 12
    return kwargs


def _bag(device, layer_type, **kwargs):
    return NVEmbeddingBag(NUM_ROWS, DIM, torch.float32, layer_type, "sum",
                          optimize_for_training=False, device=device,
                          **_layer_kwargs(layer_type), **kwargs)


def _inputs(device, offsets):
    return (torch.arange(1, NUM_KEYS + 1, dtype=torch.int64, device=device),
            torch.tensor(offsets, dtype=torch.int64, device=device))


def _sums(values):
    return torch.tensor([[float(v)] * DIM for v in values])


def _check_good_lookup(layer, device):
    """A later well-formed lookup is unaffected."""
    out = layer(*_inputs(device, [0, 2, 6]))
    torch.testing.assert_close(out.cpu(), _sums([3, 18]))


def _message(case):
    bag = _CASES[case][1]
    return f"malformed offsets: bag {bag} spans offsets\\[{bag}\\]"


def _host_hard_error(layer, layer_type, case):
    """HostLayer pooling raises unless offsets[0] == 0 and offsets[-1] == len(input), checked on
    the offsets it pools from: the input under 'none', the clamped copy under 'warning'."""
    if layer_type != LayerType.HostLayer:
        return None
    offsets = _CASES[case][0]
    if layer.bounds_check_mode == "warning":
        bound = min(max(offsets[-1], 0), NUM_KEYS)
        offsets = [min(max(o, 0), bound) for o in offsets]
    if offsets[0] != 0:
        return "must start at 0"
    if offsets[-1] != NUM_KEYS:
        return "trailing sentinel"
    return None


def _pool_clamped(layer, device, layer_type, case):
    """Looks up `case` and checks the result is the clamped pooling (or host's hard error)."""
    inputs = _inputs(device, _CASES[case][0])
    error = _host_hard_error(layer, layer_type, case)
    if error:
        with pytest.raises((RuntimeError, ValueError), match=error):
            layer(*inputs)
        return
    out = layer(*inputs)
    torch.testing.assert_close(out.cpu(), _sums(_CASES[case][2]))


@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("device,layer_type", _LAYERS, ids=_LAYER_IDS)
def test_fatal(device, layer_type, case):
    layer = _bag(device, layer_type, bounds_check_mode="fatal")
    assert layer.bounds_check_mode == "fatal"
    with pytest.raises(RuntimeError, match=_message(case)):
        layer(*_inputs(device, _CASES[case][0]))
    _check_good_lookup(layer, device)


@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("device,layer_type", _LAYERS, ids=_LAYER_IDS)
def test_warning_pools_clamped(device, layer_type, case, capfd):
    layer = _bag(device, layer_type, bounds_check_mode="warning")
    for _ in range(2):
        _pool_clamped(layer, device, layer_type, case)
    captured = capfd.readouterr()
    # Logged once per layer, not per lookup.
    assert len(re.findall(_message(case), captured.out + captured.err)) == 1
    _check_good_lookup(layer, device)


# GPULayer's pooling kernel (cuEmbed) doesn't clamp, so it only runs well-formed offsets here.
@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("device,layer_type",
                         [p for p in _LAYERS if p[1] != LayerType.GPULayer], ids=_LAYER_IDS)
def test_none_pools_clamped_without_checking(device, layer_type, case, capfd):
    layer = _bag(device, layer_type)
    assert layer.bounds_check_mode == "none"
    _pool_clamped(layer, device, layer_type, case)
    captured = capfd.readouterr()
    assert "malformed offsets" not in captured.out + captured.err
    _check_good_lookup(layer, device)


# A quantized GPULayer pools through the shared CUDA kernels (not cuEmbed), which clamp.
@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("case", sorted(_CASES))
def test_quantized_gpu_layer(case, capfd):
    device = torch.device("cuda", 0)
    qtype = nve.DataType_t.QInt8RowwiseF32
    raw = quantize_rowwise(_rows(), qtype)

    def bag(mode):
        return NVEmbeddingBag(NUM_ROWS, DIM, qtype, LayerType.GPULayer, "sum",
                              optimize_for_training=False, device=device, weight_init=raw,
                              bounds_check_mode=mode)

    with pytest.raises(RuntimeError, match=_message(case)):
        bag("fatal")(*_inputs(device, _CASES[case][0]))
    for mode in ("warning", "none"):
        layer = bag(mode)
        out = layer(*_inputs(device, _CASES[case][0]))
        torch.testing.assert_close(out.cpu(), _sums(_CASES[case][2]))
        _check_good_lookup(layer, device)
    captured = capfd.readouterr()
    # Only the 'warning' layer reports.
    assert len(re.findall(_message(case), captured.out + captured.err)) == 1


@pytest.mark.parametrize("device,layer_type", _LAYERS[:2], ids=_LAYER_IDS)
def test_weighted_and_mode_override_are_checked(device, layer_type):
    layer = _bag(device, layer_type, bounds_check_mode="fatal")
    keys, offsets = _inputs(device, _CASES["decreasing"][0])
    weights = torch.ones(6, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match=_message("decreasing")):
        layer(keys, offsets, per_sample_weights=weights)
    with pytest.raises(RuntimeError, match=_message("decreasing")):
        layer(keys, offsets, mode_override="mean")


def _training_bag(layer_type, mode):
    device = torch.device("cuda", 0)
    return NVEmbeddingBag(NUM_ROWS, DIM, torch.float32, layer_type, "sum",
                          optimize_for_training=True, device=device, bounds_check_mode=mode,
                          **_layer_kwargs(layer_type))


def _backward(layer, offsets):
    out = layer(*_inputs(torch.device("cuda", 0), offsets))
    out.backward(torch.ones_like(out))
    torch.cuda.synchronize()
    return out


# Backward doesn't clamp: under 'warning' and 'fatal' the offsets must cover the input exactly.
@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("mode", ["warning", "fatal"])
@pytest.mark.parametrize("layer_type", [LayerType.GPULayer, LayerType.LinearUVM],
                         ids=lambda lt: lt.name)
def test_backward_rejects_malformed_offsets(layer_type, mode):
    layer = _training_bag(layer_type, mode)
    if mode == "warning":
        # The forward recovers by clamping; backward still raises.
        with pytest.raises(RuntimeError,
                           match="pooling_backprop.*" + _message("last_past_end")):
            _backward(layer, _CASES["last_past_end"][0])
    # Every bag is well-formed, so the forward check passes, but the input isn't covered to the end.
    with pytest.raises(RuntimeError, match="pooling_backprop.*must start at 0 and end"):
        _backward(layer, [0, 2, 4])
    out = _backward(layer, [0, 2, 6])
    torch.testing.assert_close(out.detach().cpu(), _sums([3, 18]))


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("mode", ["none", "warning", "fatal"])
def test_backward_with_well_formed_offsets(mode):
    out = _backward(_training_bag(LayerType.LinearUVM, mode), [0, 2, 6])
    torch.testing.assert_close(out.detach().cpu(), _sums([3, 18]))


def test_validation():
    device, layer_type = _LAYERS[0]
    with pytest.raises(ValueError, match="bounds_check_mode"):
        _bag(device, layer_type, bounds_check_mode="ignore")
    with pytest.raises(ValueError, match="bounds_check_mode"):
        _bag(device, layer_type, config={"bounds_check_mode": "ignore"})
    with pytest.raises(ValueError, match="conflicts"):
        _bag(device, layer_type, bounds_check_mode="fatal",
             config={"bounds_check_mode": "warning"})
    # The mode can also come from config (as the export loaders pass it).
    assert _bag(device, layer_type,
                config={"bounds_check_mode": "fatal"}).bounds_check_mode == "fatal"


class _Model(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.bag = layer

    def forward(self, keys, offsets):
        return self.bag(keys, offsets)


# Exports are static-shaped: the bad offsets keep the example's 3 entries (bag 1 decreases).
_EXPORT_BAD_OFFSETS = [0, 4, 2]


def _export(device, layer_type, bounds_check_mode):
    model = _Model(_bag(device, layer_type, bounds_check_mode=bounds_check_mode))
    save_dir = tempfile.mkdtemp()
    nve_export.export(model, _inputs(device, [0, 2, 6]), save_dir)
    return save_dir


@pytest.mark.skipif(not HAS_TORCH_OPS, reason="needs the nve_ops torch library")
@pytest.mark.parametrize("device,layer_type", _LAYERS[:2], ids=_LAYER_IDS)
def test_export_keeps_mode(device, layer_type):
    save_dir = _export(device, layer_type, "fatal")
    with open(os.path.join(save_dir, "metadata.json")) as f:
        (entry,) = json.load(f)["layers"]
    assert entry["config"]["bounds_check_mode"] == "fatal"
    module, (layer,) = nve_export.load(save_dir, device=device)
    assert layer.bounds_check_mode == "fatal"
    with pytest.raises(RuntimeError, match=_message("decreasing")):
        module(*_inputs(device, _EXPORT_BAD_OFFSETS))


@pytest.mark.skipif(not HAS_TORCH_OPS, reason="needs the nve_ops torch library")
@pytest.mark.parametrize("device,layer_type", _LAYERS[:2], ids=_LAYER_IDS)
def test_load_override_turns_check_on(device, layer_type):
    save_dir = _export(device, layer_type, "none")
    overrides = nve_export.LayerConfigOverrides(
        defaults={"config": {"bounds_check_mode": "fatal"}})
    module, (layer,) = nve_export.load(save_dir, device=device, overrides=overrides)
    assert layer.bounds_check_mode == "fatal"
    with pytest.raises(RuntimeError, match=_message("decreasing")):
        module(*_inputs(device, _EXPORT_BAD_OFFSETS))
    bad = nve_export.LayerConfigOverrides(defaults={"config": {"bounds_check_mode": "ignore"}})
    with pytest.raises((RuntimeError, ValueError), match="bounds_check_mode"):
        nve_export.load(save_dir, device=device, overrides=bad)


def _mixed_collection(device, layer_type, mode):
    """Feature 0 is table 'a' (layer_type, `mode`); feature 1 is table 'b' (mode 'none', a layer
    whose pooling clamps). values = [1..6], B = 3: feature 0 owns keys 1, 2, 3, feature 1 4, 5, 6."""
    clamping = LayerType.HostLayer if device.type == "cpu" else LayerType.LinearUVM
    return NVEmbeddingBagCollection(
        [NVEmbeddingBagConfig("a", NUM_ROWS, DIM, ["f0"], layer_type=layer_type,
                              bounds_check_mode=mode, **_layer_kwargs(layer_type)),
         NVEmbeddingBagConfig("b", NUM_ROWS, DIM, ["f1"], layer_type=clamping,
                              **_layer_kwargs(clamping))],
        device=device)


def _ebc_inputs(device, offsets):
    return (torch.arange(1, NUM_KEYS + 1, dtype=torch.int64, device=device),
            torch.tensor(offsets, dtype=torch.int64, device=device))


def _ebc_sums(f0, f1):
    """[B, 2 * DIM] output of per-bag sums of feature 0 and feature 1."""
    return torch.cat([_sums(f0), _sums(f1)], dim=1)


# Feature 0's bag 1 decreases (keys 2 > 1); feature 1's offsets are well formed.
_BAD_F0 = [0, 2, 1, 3, 4, 5, 6]
# Feature 1's bag 1 decreases; feature 0's offsets are well formed.
_BAD_F1 = [0, 1, 2, 3, 5, 4, 6]


@pytest.mark.skipif(not HAS_TORCH_OPS, reason="needs the nve_ops torch library")
@pytest.mark.parametrize("device,layer_type", _LAYERS, ids=_LAYER_IDS)
def test_collection_tables_use_their_own_mode(device, layer_type, capfd):
    ebc = _mixed_collection(device, layer_type, "fatal")
    assert ebc.embeddings["a"].bounds_check_mode == "fatal"
    assert ebc.embeddings["b"].bounds_check_mode == "none"
    # The 'fatal' table raises and the error names its feature (bags numbered within it).
    with pytest.raises(RuntimeError,
                       match="feature 0: malformed offsets: bag 1 spans offsets\\[1\\]"):
        ebc(*_ebc_inputs(device, _BAD_F0))
    # The 'none' table clamps its bad bag silently: the decreasing bag pools to zeros.
    out = ebc(*_ebc_inputs(device, _BAD_F1))
    torch.testing.assert_close(out.cpu(), _ebc_sums([1, 2, 3], [9, 0, 11]))
    captured = capfd.readouterr()
    assert "malformed offsets" not in captured.out + captured.err


@pytest.mark.skipif(not HAS_TORCH_OPS, reason="needs the nve_ops torch library")
@pytest.mark.parametrize("device,layer_type", _LAYERS, ids=_LAYER_IDS)
def test_collection_warning_table_pools_clamped(device, layer_type, capfd):
    ebc = _mixed_collection(device, layer_type, "warning")
    for _ in range(2):
        out = ebc(*_ebc_inputs(device, _BAD_F0))
        torch.testing.assert_close(out.cpu(), _ebc_sums([3, 0, 5], [4, 5, 6]))
    captured = capfd.readouterr()
    assert (captured.out + captured.err).count("malformed offsets: bag 1 spans") == 1
