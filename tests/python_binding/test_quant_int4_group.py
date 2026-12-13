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

"""Group-wise INT4 storage geometry, torch codec and inference lookup."""

import io
import struct

import pytest
import torch
import pynve.nve as nve
from pynve.torch import nve_dtypes, nve_layers


T = nve.DataType_t
# dtype: (name, values per scale, torch type of the scale and the decoded values, decoded nve type)
TYPES = {
    T.QInt4Group32F16: ("qint4_group32_f16", 32, torch.float16, T.Float16),
    T.QInt4Group32F32: ("qint4_group32_f32", 32, torch.float32, T.Float32),
    T.QInt4Group16F16: ("qint4_group16_f16", 16, torch.float16, T.Float16),
    T.QInt4Group16F32: ("qint4_group16_f32", 16, torch.float32, T.Float32),
}


@pytest.fixture(params=list(TYPES), ids=lambda dtype: dtype.name)
def dtype(request):
    return request.param


def group_size(dtype):
    return TYPES[dtype][1]


def out_type(dtype):
    return TYPES[dtype][2]


def group_bytes(dtype):
    """Stored bytes per group: its code bytes and one scale."""
    return group_size(dtype) // 2 + (2 if out_type(dtype) == torch.float16 else 4)


def scale_bytes(dtype, *scales):
    """Little-endian bytes of the scales as stored after a row's codes."""
    fmt = "<e" if out_type(dtype) == torch.float16 else "<f"
    return [b for scale in scales for b in struct.pack(fmt, scale)]


def test_int4_type_identity(dtype):
    name, group, torch_type, decoded = TYPES[dtype]
    assert nve.dtype_to_string(dtype) == name
    assert nve.dtype_from_string(name) == dtype
    assert nve.is_quantized(dtype) and nve.is_quant_int4_group(dtype)
    assert not nve.is_quant_rowwise(dtype)
    assert nve.quant_int4_group_size(dtype) == group
    assert nve.quantized_output_dtype(dtype) == decoded
    assert nve_dtypes.output_torch_type(dtype) == torch_type
    for other in (T.Float16, T.Float32, T.QInt8RowwiseF16):
        assert not nve.is_quant_int4_group(other)
        with pytest.raises(RuntimeError, match="Not a group-wise INT4"):
            nve.quant_int4_group_size(other)


@pytest.mark.parametrize("groups", [1, 2, 3, 8])
def test_int4_geometry(dtype, groups):
    dimension = groups * group_size(dtype)
    row_bytes = groups * group_bytes(dtype)
    assert nve.row_size_in_bytes(dtype, dimension) == row_bytes
    assert nve.row_num_elements(dtype, row_bytes) == dimension


def test_int4_rejects_invalid_dimensions(dtype):
    group = group_size(dtype)
    for dimension in [-group, -1, 0, 1, group - 1, group + 1, 8 * group - 1]:
        with pytest.raises(RuntimeError, match=f"positive multiple of {group}"):
            nve.row_size_in_bytes(dtype, dimension)


def test_int4_group_size_decides_valid_dimensions():
    for dimension in (16, 48):
        assert nve.row_size_in_bytes(T.QInt4Group16F16, dimension) == dimension // 16 * 10
        assert nve.row_size_in_bytes(T.QInt4Group16F32, dimension) == dimension // 16 * 12
        for group32 in (T.QInt4Group32F16, T.QInt4Group32F32):
            with pytest.raises(RuntimeError, match="positive multiple of 32"):
                nve.row_size_in_bytes(group32, dimension)


def test_int4_rejects_invalid_byte_lengths(dtype):
    group = group_bytes(dtype)
    for row_bytes in [-group, -1, 0, 1, group - 1, group + 1, 8 * group - 1]:
        with pytest.raises(RuntimeError, match=f"positive multiple of {group}"):
            nve.row_num_elements(dtype, row_bytes)
    # A one-group row of another type is rejected unless it happens to be whole groups here.
    for other in TYPES:
        if group_bytes(other) % group != 0:
            with pytest.raises(RuntimeError, match=f"positive multiple of {group}"):
                nve.row_num_elements(dtype, group_bytes(other))


def test_int4_large_dimensions_and_inverse_overflow(dtype):
    values, stored = group_size(dtype), group_bytes(dtype)
    groups = (2**63 - 1) // values
    assert nve.row_size_in_bytes(dtype, groups * values) == groups * stored
    assert nve.row_num_elements(dtype, groups * stored) == groups * values
    with pytest.raises(RuntimeError, match="overflows"):
        nve.row_num_elements(dtype, (groups + 1) * stored)


@pytest.mark.parametrize("layer_type", [nve_layers.LayerType.HostLayer, nve_layers.LayerType.Hierarchical])
def test_int4_rejects_unsupported_layer(dtype, layer_type):
    with pytest.raises(ValueError, match="requires GPULayer or LinearUVM"):
        nve_layers.NVEmbedding(4, group_size(dtype), dtype, layer_type, optimize_for_training=False)


def test_int4_rejects_training_and_pooling(dtype):
    dimension = group_size(dtype)
    with pytest.raises(ValueError, match="inference-only"):
        nve_layers.NVEmbedding(4, dimension, dtype, nve_layers.LayerType.GPULayer)
    with pytest.raises(ValueError, match="embedding bags"):
        nve_layers.NVEmbeddingBag(4, dimension, dtype, nve_layers.LayerType.GPULayer, mode="sum",
                                  optimize_for_training=False)


def test_int4_codec_golden_rows(dtype):
    # Two groups with scales 1 and 2. Swapping the groups exercises the row stride.
    group = group_size(dtype)
    half = group // 2
    values = torch.tensor([[7.] * group + [-14.] * group, [-14.] * group + [7.] * group])
    expected = torch.tensor([[0xee] * half + [0] * half + scale_bytes(dtype, 1., 2.),
                             [0] * half + [0xee] * half + scale_bytes(dtype, 2., 1.)], dtype=torch.uint8)
    packed = nve_dtypes.quantize_int4_group(values, dtype)
    assert torch.equal(packed, expected)
    decoded = nve_dtypes.dequantize_int4_group(packed.view(torch.int8), dtype)
    assert decoded.dtype == out_type(dtype) and torch.equal(decoded, values.to(decoded.dtype))
    assert nve_dtypes.quantize_int4_group(values[:0], dtype).shape == (0, 2 * group_bytes(dtype))
    assert nve_dtypes.dequantize_int4_group(packed[:0], dtype).shape == (0, 2 * group)


def test_int4_scale_byte_layout():
    # One group of sevens in each type: G / 2 code bytes, then the scale 1 as fp16 or fp32 bytes.
    one = {torch.float16: [0x00, 0x3c], torch.float32: [0x00, 0x00, 0x80, 0x3f]}
    for dtype, (_, group, torch_type, _) in TYPES.items():
        raw = nve_dtypes.quantize_int4_group(torch.full((1, group), 7.), dtype)
        assert raw.tolist() == [[0xee] * (group // 2) + one[torch_type]]


def test_int4_group16_follows_the_magnitude_within_32_values():
    # A large and a small half. One scale per 32 values rounds the small half to zero; one
    # scale per 16 values keeps it.
    x = torch.tensor([[7.] * 16 + [0.07] * 16])
    decode = lambda dtype: nve_dtypes.dequantize_int4_group(nve_dtypes.quantize_int4_group(x, dtype), dtype)
    assert torch.equal(decode(T.QInt4Group32F32), torch.tensor([[7.] * 16 + [0.] * 16]))
    torch.testing.assert_close(decode(T.QInt4Group16F32), x, rtol=1e-6, atol=0)
    assert nve_dtypes.quantize_int4_group(x, T.QInt4Group32F32).shape == (1, 20)
    assert nve_dtypes.quantize_int4_group(x, T.QInt4Group16F32).shape == (1, 24)


def test_int4_codec_rounds_ties_to_even(dtype):
    # Ties on both sides of zero at scale 1.
    group = group_size(dtype)
    x = torch.zeros(1, group)
    x[0, :5] = torch.tensor([0.5, 1.5, -0.5, -1.5, 7.0])
    raw = nve_dtypes.quantize_int4_group(x, dtype)
    assert raw.tolist() == [[0x97, 0x57, 0x7e] + [0x77] * (group // 2 - 3) + scale_bytes(dtype, 1.)]
    expected = torch.zeros(1, group)
    expected[0, :5] = torch.tensor([0., 2., 0., -2., 7.])
    assert torch.equal(nve_dtypes.dequantize_int4_group(raw, dtype), expected.to(out_type(dtype)))


def test_int4_codec_quantizes_with_the_stored_scale(dtype):
    # The scale is 1/7 rounded to the stored precision. The fp16 scale 0.142822265625 makes
    # 0.21425 round to code 2; the fp32 scale is close enough to 1/7 to give code 1.
    group = group_size(dtype)
    x = torch.tensor([[1.0, 0.21425] + [0.] * (group - 2)])
    if out_type(dtype) == torch.float16:
        first, stored, second = 0x9e, [0x92, 0x30], 0.28564453125
    else:
        first, stored = 0x8e, [0x25, 0x49, 0x12, 0x3e]
        second = struct.unpack("<f", bytes(stored))[0]
    raw = nve_dtypes.quantize_int4_group(x, dtype)
    assert raw.tolist() == [[first] + [0x77] * (group // 2 - 1) + stored]
    assert nve_dtypes.dequantize_int4_group(raw, dtype)[0, :2].tolist() == [1.0, second]


def test_int4_codec_zero_and_subnormal_groups(dtype):
    group, torch_type = group_size(dtype), out_type(dtype)
    codes = group // 2
    x = torch.zeros(1, group)
    assert nve_dtypes.quantize_int4_group(x, dtype).tolist() == [[0x77] * codes + scale_bytes(dtype, 1.)]
    # A table's default row may be all zero bytes, including a zero scale.
    zero_row = torch.zeros(1, group_bytes(dtype), dtype=torch.uint8)
    assert torch.equal(nve_dtypes.dequantize_int4_group(zero_row, dtype),
                       torch.zeros(1, group, dtype=torch_type))

    # The smallest subnormal of the scale's precision: 2**-24 in fp16, 2**-149 in fp32.
    smallest = torch.finfo(torch_type).tiny * torch.finfo(torch_type).eps
    x[0, 0] = smallest
    x[0, 1] = -smallest
    raw = nve_dtypes.quantize_int4_group(x, dtype)
    assert raw.tolist() == [[0x68] + [0x77] * (codes - 1) + [0x01]
                            + [0x00] * (group_bytes(dtype) - codes - 1)]
    assert torch.equal(nve_dtypes.dequantize_int4_group(raw, dtype), x.to(torch_type))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_int4_codec_rejects_non_finite_rows(dtype, bad):
    x = torch.zeros(2, group_size(dtype))
    x[1, -1] = bad
    with pytest.raises(ValueError, match=r"Rows \[1\] can't be quantized"):
        nve_dtypes.quantize_int4_group(x, dtype)


@pytest.mark.parametrize("large", [65504., 1e6])
def test_int4_codec_value_range_follows_the_scale_type(dtype, large):
    # 65504 is the largest fp16 value, but its scale rounds up and 7 * scale overflows fp16.
    x = torch.zeros(2, group_size(dtype))
    x[1, -1] = large
    if out_type(dtype) == torch.float16:
        with pytest.raises(ValueError, match=r"Rows \[1\] can't be quantized"):
            nve_dtypes.quantize_int4_group(x, dtype)
    else:
        decoded = nve_dtypes.dequantize_int4_group(nve_dtypes.quantize_int4_group(x, dtype), dtype)
        torch.testing.assert_close(decoded, x, rtol=1e-6, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_int4_codec_on_cuda(dtype):
    # Two groups with scales 1 and 2.
    half = group_size(dtype) // 2
    values = torch.tensor([[7., -3.] * half + [-14., 4.] * half])
    raw = nve_dtypes.quantize_int4_group(values.cuda(), dtype)
    assert raw.is_cuda and torch.equal(raw.cpu(), nve_dtypes.quantize_int4_group(values, dtype))
    assert torch.equal(nve_dtypes.dequantize_int4_group(raw, dtype).cpu(),
                       values.to(out_type(dtype)))


def test_int4_rejects_malformed_raw_initialization(dtype):
    options = dict(optimize_for_training=False)
    dimension, row_bytes = group_size(dtype), group_bytes(dtype)
    with pytest.raises(ValueError, match=f"last dimension {row_bytes}"):
        nve_layers.NVEmbedding(1, dimension, dtype, nve_layers.LayerType.GPULayer,
                               weight_init=torch.zeros((1, row_bytes - 1), dtype=torch.uint8), **options)
    with pytest.raises(TypeError, match="uint8 or int8"):
        nve_layers.NVEmbedding(1, dimension, dtype, nve_layers.LayerType.GPULayer,
                               weight_init=torch.zeros((1, dimension)), **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("backend", [nve_layers.LayerType.GPULayer, nve_layers.LayerType.LinearUVM])
def test_int4_gpu_lookup_update_and_reload(dtype, backend):
    torch_type = out_type(dtype)
    dimension = 96  # Rows of 54 to 72 bytes have varying alignment and distinct group scales.
    rows = 128
    x = torch.randn(rows, dimension, generator=torch.Generator().manual_seed(91))
    x *= torch.tensor([0.25, 32., 2., 8., 0.5, 1.]).repeat_interleave(16)
    raw = nve_dtypes.quantize_int4_group(x, dtype)
    assert raw.shape == (rows, nve.row_size_in_bytes(dtype, dimension))
    expected = nve_dtypes.dequantize_int4_group(raw, dtype)
    options = dict(optimize_for_training=False, device=torch.device("cuda"),
                   gpu_cache_size=1 << 20, id=123)
    layer = nve_layers.NVEmbedding(rows, dimension, dtype, backend, weight_init=raw, **options)
    if backend == nve_layers.LayerType.LinearUVM:
        # Put a different row into the cache only. A correct hit must return its bytes.
        probe = torch.tensor([37], device="cuda")
        cached = nve_dtypes.quantize_int4_group(torch.full((1, dimension), -7.), dtype).cuda()
        layer.insert(probe, cached, 0)
        torch.cuda.synchronize()
        torch.testing.assert_close(layer(probe).cpu(), torch.full((1, dimension), -7., dtype=torch_type),
                                   rtol=0, atol=0)
        layer.clear()
        torch.cuda.synchronize()
        torch.testing.assert_close(layer(probe).cpu(), expected[37:38], rtol=0, atol=0)

    keys = torch.tensor([9, 1, 7, 9, 0], device="cuda")
    for _ in range(2):
        result = layer(keys)
        assert result.dtype == torch_type
        torch.testing.assert_close(result.cpu(), expected[keys.cpu()], rtol=0, atol=0)

    updated_raw = nve_dtypes.quantize_int4_group(torch.ones(1, dimension), dtype)
    layer.update(keys[:1], updated_raw.cuda())
    torch.cuda.synchronize()
    expected[9] = nve_dtypes.dequantize_int4_group(updated_raw, dtype)[0]
    torch.testing.assert_close(layer(keys).cpu(), expected[keys.cpu()], rtol=0, atol=0)

    stream = io.BytesIO()
    nve.TensorFileFormat().write_table_file_header(stream)
    nve.write_tensor_to_stream(layer.emb_layer, stream, layer.id)
    restored = nve_layers.NVEmbedding(rows, dimension, dtype, backend, **options)
    stream.seek(0)
    restored.load_from_stream(stream)
    torch.testing.assert_close(restored(keys).cpu(), expected[keys.cpu()], rtol=0, atol=0)


def test_int4_and_rowwise_codecs_reject_each_others_types(dtype):
    with pytest.raises(ValueError, match="not a rowwise-quantized type"):
        nve_dtypes.quantize_rowwise(torch.zeros((1, 32)), dtype)
    with pytest.raises(ValueError, match="not a rowwise-quantized type"):
        nve_dtypes.dequantize_rowwise(torch.zeros((1, group_bytes(dtype)), dtype=torch.uint8), dtype)
    rowwise = T.QInt8RowwiseF16
    with pytest.raises(ValueError, match="not a group-wise 4-bit type"):
        nve_dtypes.quantize_int4_group(torch.zeros((1, 32)), rowwise)
    with pytest.raises(ValueError, match="not a group-wise 4-bit type"):
        nve_dtypes.dequantize_int4_group(torch.zeros((1, 18), dtype=torch.uint8), rowwise)
