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

import torch
from pynve.torch.nve_tensors import CachedTable, _current_stream_handle
from pynve.torch.nve_dtypes import nve_type_to_torch_type
import pynve.nve as nve


# The reducing pooling modes NVE supports ('concat' is not a reduction; 'max' is not implemented).
POOLING_MODES = ("sum", "mean")


def pooling_type_from_mode(mode: str, weighted: bool) -> "nve.PoolingType_t":
    """Convert a torch.nn.EmbeddingBag-style pooling mode to an nve.PoolingType_t.

    Only the reducing modes are mapped here: 'sum' and 'mean' (and their weighted
    variants when `weighted` is True). 'concat' is handled by the caller (it is not
    a pooled reduction and routes through the plain embedding op), so it is rejected
    here along with every other value. In particular 'max' — which torch supports
    but NVE does not (there is no PoolingType_t.Max / kernel support) — raises rather
    than silently degrading to mean.
    """
    if mode == 'sum':
        return nve.PoolingType_t.WeightedSum if weighted else nve.PoolingType_t.Sum
    if mode == 'mean':
        return nve.PoolingType_t.WeightedMean if weighted else nve.PoolingType_t.Mean
    raise ValueError(
        f"Unsupported pooling mode {mode!r}; expected one of {POOLING_MODES} "
        "('concat' is handled separately). 'max' pooling is not implemented.")

# ---------------------------------------------------------------------------
# torch.export-compatible ops
#
# These wrap torch.ops.nve_ops.embedding_lookup / embedding_lookup_with_pooling
# (registered in nve.so via STABLE_TORCH_LIBRARY) so that:
#   - Forward: the custom op is traced by torch.export / torch.jit.trace.
#   - Backward: two variants per op:
#       *Training  — takes weight (CachedTable), returns sparse gradient
#                    for use with any PyTorch optimizer.
#       *Inference — no weight input, raises on backward.
# ---------------------------------------------------------------------------


# ===== Embedding =====

class NVEmbeddingOp(torch.autograd.Function):
    """Inference-only embedding lookup via torch.ops.nve_ops.embedding_lookup.

    Forward is traceable by torch.export / torch.jit.trace.
    Backward raises RuntimeError — use NVEmbeddingOpTraining for training.
    """

    @staticmethod
    def forward(marker: torch.Tensor, keys: torch.Tensor,
                embedding_size: int, dtype: int):
        return torch.ops.nve_ops.embedding_lookup(
            marker, keys, embedding_size, dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad_output):
        raise RuntimeError(
            "NVEmbeddingOp does not support backward. "
            "Use optimize_for_training=True to enable gradient computation.")


class NVEmbeddingOpTraining(torch.autograd.Function):
    """Training embedding lookup via torch.ops.nve_ops.embedding_lookup.

    Forward is traceable by torch.export / torch.jit.trace.
    weight (CachedTable) is an unused tensor input in the forward graph but
    receives a sparse gradient in backward, compatible with any optimizer.
    """

    @staticmethod
    def forward(marker: torch.Tensor, keys: torch.Tensor, weight: CachedTable,
                embedding_size: int, dtype: int):
        return torch.ops.nve_ops.embedding_lookup(
            marker, keys, embedding_size, dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        marker, keys, weight, embedding_size, dtype = inputs
        ctx.save_for_backward(keys, weight)

    @staticmethod
    def backward(ctx, grad_output):
        # The kernel reads packed rows; autograd may pass strided/expanded grads.
        grad_output = grad_output.contiguous()
        keys, weight = ctx.saved_tensors
        keys_flat = keys.reshape((1, -1))
        num_keys = keys_flat.numel()
        embed_dim = grad_output.shape[-1]
        unique_keys = torch.empty(num_keys, dtype=torch.int64, device=keys.device)
        result = torch.empty(num_keys, embed_dim, dtype=grad_output.dtype, device=keys.device)
        stream = _current_stream_handle(keys.device)
        nve_op = weight.emb_layer
        num_unique = nve_op.concat_backprop(
            num_keys, keys_flat.data_ptr(), grad_output.data_ptr(),
            unique_keys.data_ptr(), result.data_ptr(), stream)
        unique_keys = unique_keys[:num_unique].reshape((1, -1))
        result = result[:num_unique]
        grad_weight = torch.sparse_coo_tensor(
            unique_keys, result, weight.shape, device=weight.device)
        # grads for (marker, keys, weight, embedding_size, dtype)
        return None, None, grad_weight, None, None


# ===== EmbeddingBag =====

class NVEmbeddingBagOp(torch.autograd.Function):
    """Inference-only embedding bag lookup via torch.ops.nve_ops.embedding_lookup_with_pooling.

    Forward is traceable by torch.export / torch.jit.trace.
    Backward raises RuntimeError — use NVEmbeddingBagOpTraining for training.
    """

    @staticmethod
    def forward(marker: torch.Tensor, keys: torch.Tensor, offsets: torch.Tensor,
                per_sample_weights, pooling_type: int,
                embedding_size: int, dtype: int):
        return torch.ops.nve_ops.embedding_lookup_with_pooling(
            marker, keys, offsets, per_sample_weights, pooling_type,
            embedding_size, dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad_output):
        raise RuntimeError(
            "NVEmbeddingBagOp does not support backward. "
            "Use optimize_for_training=True to enable gradient computation.")


class NVEmbeddingBagOpTraining(torch.autograd.Function):
    """Training embedding bag lookup via torch.ops.nve_ops.embedding_lookup_with_pooling.

    Forward is traceable by torch.export / torch.jit.trace.
    weight (CachedTable) is an unused tensor input in the forward graph but
    receives a sparse gradient in backward, compatible with any optimizer.
    """

    @staticmethod
    def forward(marker: torch.Tensor, keys: torch.Tensor, weight: CachedTable,
                offsets: torch.Tensor, per_sample_weights, pooling_type: int,
                embedding_size: int, dtype: int):
        return torch.ops.nve_ops.embedding_lookup_with_pooling(
            marker, keys, offsets, per_sample_weights, pooling_type,
            embedding_size, dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (marker, keys, weight, offsets, per_sample_weights, pooling_type,
         embedding_size, dtype) = inputs
        ctx.pooling_type = pooling_type
        if per_sample_weights is not None:
            ctx.save_for_backward(keys, weight, offsets, per_sample_weights)
            ctx.has_per_sample_weights = True
        else:
            ctx.save_for_backward(keys, weight, offsets)
            ctx.has_per_sample_weights = False

    @staticmethod
    def backward(ctx, grad_output):
        # The kernel reads packed rows; autograd may pass strided/expanded grads.
        grad_output = grad_output.contiguous()
        if ctx.has_per_sample_weights:
            keys, weight, offsets, per_sample_weights = ctx.saved_tensors
        else:
            keys, weight, offsets = ctx.saved_tensors
            per_sample_weights = None

        num_keys = keys.numel()
        embed_dim = grad_output.shape[-1]
        unique_keys = torch.empty(num_keys, dtype=torch.int64, device=keys.device)
        result = torch.empty(num_keys, embed_dim, dtype=grad_output.dtype, device=keys.device)
        stream = _current_stream_handle(keys.device)
        nve_op = weight.emb_layer

        weight_dtype = nve.DataType_t.Unknown
        weight_ptr = 0
        if per_sample_weights is not None:
            # Backprop reads weights as the gradient (table) dtype; forward allows either.
            per_sample_weights = per_sample_weights.to(grad_output.dtype)
            weight_dtype = nve.DataType_t.Float32 if per_sample_weights.dtype == torch.float32 \
                           else nve.DataType_t.Float16
            weight_ptr = per_sample_weights.data_ptr()

        num_unique = nve_op.pooling_backprop(
            num_keys, keys.data_ptr(), grad_output.data_ptr(),
            unique_keys.data_ptr(), result.data_ptr(),
            ctx.pooling_type, offsets.numel() - 1, offsets.data_ptr(),
            weight_dtype, weight_ptr, stream)

        unique_keys = unique_keys[:num_unique].reshape((1, -1))
        result = result[:num_unique]
        grad_weight = torch.sparse_coo_tensor(
            unique_keys, result, weight.shape, device=weight.device)
        # grads for (marker, keys, weight, offsets, per_sample_weights,
        #            pooling_type, embedding_size, dtype)
        return None, None, grad_weight, None, None, None, None, None


# ---------------------------------------------------------------------------
# Legacy ops (pybind11 direct calls, no torch custom ops)
#
# Used as fallback when HAS_TORCH_OPS is False (torch bindings unavailable).
# Not traceable by torch.export / torch.jit.trace.
# Output geometry comes from the binding: weight holds raw bytes for quantized layers.
# ---------------------------------------------------------------------------

class CacheEmbeddingOp(torch.autograd.Function):
    @staticmethod
    def forward(keys: torch.Tensor, weight: CachedTable):
        nve_op = weight.emb_layer
        result = torch.empty(keys.numel(), nve_op.get_embedding_dim(),
                             dtype=nve_type_to_torch_type(nve_op.get_output_data_type()),
                             device=keys.device)
        nve_op.lookup(keys.numel(), keys.data_ptr(), result.data_ptr(),
                      _current_stream_handle(keys.device))
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        keys, weight = inputs
        ctx.save_for_backward(keys, weight)

    @staticmethod
    def backward(ctx, grad_output):
        # The kernel reads packed rows; autograd may pass strided/expanded grads.
        grad_output = grad_output.contiguous()
        keys, weight = ctx.saved_tensors
        keys_flat = keys.reshape((1, -1))
        num_keys = keys_flat.numel()
        embed_dim = grad_output.shape[-1]
        unique_keys = torch.empty(num_keys, dtype=torch.int64, device=keys.device)
        result = torch.empty(num_keys, embed_dim, dtype=grad_output.dtype, device=keys.device)
        nve_op = weight.emb_layer
        num_unique = nve_op.concat_backprop(
            num_keys, keys_flat.data_ptr(), grad_output.data_ptr(),
            unique_keys.data_ptr(), result.data_ptr(),
            _current_stream_handle(keys.device))
        unique_keys = unique_keys[:num_unique].reshape((1, -1))
        result = result[:num_unique]
        return None, torch.sparse_coo_tensor(unique_keys, result, weight.shape, device=weight.device)


class CacheEmbeddingBagOp(torch.autograd.Function):
    @staticmethod
    def forward(keys: torch.Tensor, weight: CachedTable, offsets: torch.Tensor,
                mode: str, per_sample_weights: torch.Tensor):
        nve_op = weight.emb_layer
        device = keys.device
        result = torch.empty(offsets.numel() - 1, nve_op.get_embedding_dim(),
                             dtype=nve_type_to_torch_type(nve_op.get_output_data_type()),
                             device=device)
        stream = _current_stream_handle(device)
        if per_sample_weights is not None:
            w_type = nve.DataType_t.Float32 if per_sample_weights.dtype == torch.float32 \
                     else nve.DataType_t.Float16
            pool = pooling_type_from_mode(mode, weighted=True)
            nve_op.lookup_with_pooling(keys.numel(), keys.data_ptr(), result.data_ptr(),
                                       pool, offsets.numel(), offsets.data_ptr(),
                                       w_type, per_sample_weights.data_ptr(), stream)
        else:
            pool = pooling_type_from_mode(mode, weighted=False)
            nve_op.lookup_with_pooling(keys.numel(), keys.data_ptr(), result.data_ptr(),
                                       pool, offsets.numel(), offsets.data_ptr(),
                                       nve.DataType_t.Float32, 0, stream)
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        keys, weight, offsets, mode, per_sample_weights = inputs
        ctx.mode = mode
        ctx.save_for_backward(keys, weight, offsets, per_sample_weights)

    @staticmethod
    def backward(ctx, grad_output):
        # The kernel reads packed rows; autograd may pass strided/expanded grads.
        grad_output = grad_output.contiguous()
        keys, weight, offsets, per_sample_weights = ctx.saved_tensors
        num_keys = keys.numel()
        embed_dim = grad_output.shape[-1]
        unique_keys = torch.empty(num_keys, dtype=torch.int64, device=weight.device)
        result = torch.empty(num_keys, embed_dim, dtype=grad_output.dtype, device=weight.device)
        nve_op = weight.emb_layer
        stream = _current_stream_handle(weight.device)
        if per_sample_weights is not None:
            # Backprop reads weights as the gradient (table) dtype; forward allows either.
            per_sample_weights = per_sample_weights.to(grad_output.dtype)
            w_type = nve.DataType_t.Float32 if per_sample_weights.dtype == torch.float32 \
                     else nve.DataType_t.Float16
            pool = pooling_type_from_mode(ctx.mode, weighted=True)
            num_unique = nve_op.pooling_backprop(
                num_keys, keys.data_ptr(), grad_output.data_ptr(),
                unique_keys.data_ptr(), result.data_ptr(),
                pool, offsets.numel() - 1, offsets.data_ptr(),
                w_type, per_sample_weights.data_ptr(), stream)
        else:
            pool = pooling_type_from_mode(ctx.mode, weighted=False)
            num_unique = nve_op.pooling_backprop(
                num_keys, keys.data_ptr(), grad_output.data_ptr(),
                unique_keys.data_ptr(), result.data_ptr(),
                pool, offsets.numel() - 1, offsets.data_ptr(),
                nve.DataType_t.Float32, 0, stream)
        unique_keys = unique_keys[:num_unique].reshape((1, -1))
        result = result[:num_unique]
        return None, torch.sparse_coo_tensor(unique_keys, result, weight.shape, device=weight.device), None, None, None
