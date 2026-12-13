/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Device-agnostic bodies of the collection ops. CUDA-free: the collection binding does all CUDA
// work, and the caller stream comes from the dispatch wrappers.

#include "nve_collection_ops.hpp"

#include <torch/csrc/stable/ops.h>
#include <array>

#include "include/common.hpp"
#include "nve_collection.hpp"
#include "nve_registry.hpp"
#include "nve_torch_ops_checks.hpp"

namespace ts = torch::stable;

namespace nve {

namespace {

ts::ScalarType output_scalar_type(int tag) {
    if (tag == kBindingDtypeFloat32) return ts::ScalarType::Float;
    if (tag == kBindingDtypeFloat16) return ts::ScalarType::Half;
    NVE_THROW_("nve-torch-ops: unsupported collection output dtype tag ", tag);
}

void check_device(const ts::Tensor& t, int device_id, const char* name) {
    if (device_id >= 0) {
        NVE_CHECK_ARG_(t.is_cuda() && t.get_device_index() == device_id,
                       "nve-torch-ops: ", name, " must be on cuda:", device_id,
                       " (the collection's device)");
    } else {
        NVE_CHECK_ARG_(t.is_cpu(), "nve-torch-ops: ", name,
                       " must be on the CPU (the collection's device)");
    }
}

struct CollectionInputs {
    std::shared_ptr<NVEmbeddingCollectionBinding> collection;
    int64_t batch_size = 0;
    std::vector<int64_t> boundaries;
};

// Shared validation; reads the feature boundaries (one caller-stream sync on CUDA).
CollectionInputs prepare(const ts::Tensor& marker, const ts::Tensor& values,
                         const ts::Tensor& offsets, std::uint64_t stream) {
    CollectionInputs in;
    in.collection = NVELayerRegistry::instance().get_collection(marker.data_ptr());
    const int device_id = in.collection->device_id();
    check_index_tensor(values, "values");
    check_index_tensor(offsets, "offsets");
    check_device(values, device_id, "values");
    check_device(offsets, device_id, "offsets");

    const int64_t num_features = in.collection->num_features();
    NVE_CHECK_ARG_(offsets.numel() >= 1 && (offsets.numel() - 1) % num_features == 0,
                   "nve-torch-ops: offsets must have F * B + 1 entries for F = ", num_features,
                   " features, got ", offsets.numel());
    in.batch_size = (offsets.numel() - 1) / num_features;
    in.boundaries = in.collection->read_boundaries(
        static_cast<const int64_t*>(offsets.data_ptr()), in.batch_size, values.numel(), stream);
    return in;
}

}  // namespace

ts::Tensor collection_lookup_pooled_impl(const ts::Tensor& marker, const ts::Tensor& values,
                                         const ts::Tensor& offsets,
                                         const std::optional<ts::Tensor>& weights,
                                         const std::vector<int64_t>& pooling_types,
                                         int64_t total_dim, std::uint64_t stream) {
    CollectionInputs in = prepare(marker, values, offsets, stream);
    NVEmbeddingCollectionBinding& collection = *in.collection;
    const int64_t num_features = collection.num_features();
    const int64_t batch_size = in.batch_size;
    NVE_CHECK_ARG_(total_dim == collection.total_dim(), "nve-torch-ops: total_dim ", total_dim,
                   " doesn't match the collection's ", collection.total_dim());
    NVE_CHECK_ARG_(static_cast<int64_t>(pooling_types.size()) == num_features,
                   "nve-torch-ops: expected one pooling type per feature (", num_features,
                   "), got ", pooling_types.size());

    int weight_dtype = kBindingDtypeUnknown;
    const void* weight_ptr = nullptr;
    if (weights.has_value()) {
        check_device(*weights, collection.device_id(), "per_sample_weights");
        weight_dtype = check_pooling_weights(*weights, values.numel());
        weight_ptr = weights->data_ptr();
    }

    const ts::ScalarType out_type = output_scalar_type(collection.output_dtype_tag());
    std::array<int64_t, 2> out_sizes = {batch_size, total_dim};
    ts::Tensor output = ts::new_empty(values, ts::IntHeaderOnlyArrayRef(out_sizes.data(), 2), out_type);
    std::array<int64_t, 1> rebased_sizes = {num_features * (batch_size + 1)};
    ts::Tensor rebased = ts::new_empty(offsets, ts::IntHeaderOnlyArrayRef(rebased_sizes.data(), 1));
    // Per-feature [B, D_f] blocks, interleaved into the output after pooling.
    std::optional<ts::Tensor> scratch;
    if (num_features > 1) {
        std::array<int64_t, 1> scratch_sizes = {batch_size * total_dim};
        scratch = ts::new_empty(values, ts::IntHeaderOnlyArrayRef(scratch_sizes.data(), 1), out_type);
    }

    collection.lookup_pooled(static_cast<const int64_t*>(values.data_ptr()),
                             static_cast<const int64_t*>(offsets.data_ptr()), batch_size,
                             in.boundaries, weight_ptr, weight_dtype, pooling_types,
                             static_cast<int64_t*>(rebased.data_ptr()),
                             scratch.has_value() ? scratch->data_ptr() : nullptr,
                             output.data_ptr(), stream);
    return output;
}

std::vector<ts::Tensor> collection_lookup_impl(const ts::Tensor& marker, const ts::Tensor& values,
                                               const ts::Tensor& offsets,
                                               const std::vector<int64_t>& embedding_dims,
                                               std::uint64_t stream) {
    CollectionInputs in = prepare(marker, values, offsets, stream);
    NVEmbeddingCollectionBinding& collection = *in.collection;
    const int64_t num_features = collection.num_features();
    NVE_CHECK_ARG_(static_cast<int64_t>(embedding_dims.size()) == num_features,
                   "nve-torch-ops: expected one embedding dim per feature (", num_features,
                   "), got ", embedding_dims.size());

    const ts::ScalarType out_type = output_scalar_type(collection.output_dtype_tag());
    std::vector<ts::Tensor> outputs;
    std::vector<void*> output_ptrs;
    outputs.reserve(static_cast<size_t>(num_features));
    for (int64_t f = 0; f < num_features; f++) {
        const size_t i = static_cast<size_t>(f);
        NVE_CHECK_ARG_(embedding_dims[i] == collection.feature_dim(f), "nve-torch-ops: feature ",
                       f, " embedding dim ", embedding_dims[i], " doesn't match the table's ",
                       collection.feature_dim(f));
        std::array<int64_t, 2> sizes = {in.boundaries[i + 1] - in.boundaries[i], embedding_dims[i]};
        outputs.push_back(ts::new_empty(values, ts::IntHeaderOnlyArrayRef(sizes.data(), 2), out_type));
        output_ptrs.push_back(outputs.back().data_ptr());
    }

    collection.lookup(static_cast<const int64_t*>(values.data_ptr()), in.boundaries, output_ptrs,
                      stream);
    return outputs;
}

}  // namespace nve
