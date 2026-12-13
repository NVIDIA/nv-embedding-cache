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

#pragma once

// nve_ops::collection_lookup_pooled / collection_lookup. The bodies are device-agnostic
// (nve_collection_ops.cpp); the CPU and CUDA dispatch wrappers only supply the caller stream.
//
//   collection_lookup_pooled(Tensor marker, Tensor values, Tensor offsets, Tensor? weights,
//                            int[] pooling_types, int total_dim, int dtype) -> Tensor   [B, ΣD]
//   collection_lookup(Tensor marker, Tensor values, Tensor offsets, int[] embedding_dims,
//                     int dtype) -> Tensor[]                                  per feature [N_f, D_f]
//
// total_dim / embedding_dims / dtype exist for the Python fakes; the kernels check the dims
// against the registered collection.

#include <torch/csrc/stable/tensor.h>
#include <cstdint>
#include <optional>
#include <vector>

namespace nve {

torch::stable::Tensor collection_lookup_pooled_impl(
    const torch::stable::Tensor& marker, const torch::stable::Tensor& values,
    const torch::stable::Tensor& offsets, const std::optional<torch::stable::Tensor>& weights,
    const std::vector<int64_t>& pooling_types, int64_t total_dim, std::uint64_t stream);

std::vector<torch::stable::Tensor> collection_lookup_impl(
    const torch::stable::Tensor& marker, const torch::stable::Tensor& values,
    const torch::stable::Tensor& offsets, const std::vector<int64_t>& embedding_dims,
    std::uint64_t stream);

// Dispatch entry points (TORCH_BOX-ed in torch_binding.cpp / torch_binding_cuda.cpp).
torch::stable::Tensor collection_lookup_pooled_cpu(
    torch::stable::Tensor marker, torch::stable::Tensor values, torch::stable::Tensor offsets,
    std::optional<torch::stable::Tensor> weights, std::vector<int64_t> pooling_types,
    int64_t total_dim, int64_t dtype);
std::vector<torch::stable::Tensor> collection_lookup_cpu(
    torch::stable::Tensor marker, torch::stable::Tensor values, torch::stable::Tensor offsets,
    std::vector<int64_t> embedding_dims, int64_t dtype);

torch::stable::Tensor collection_lookup_pooled_cuda(
    torch::stable::Tensor marker, torch::stable::Tensor values, torch::stable::Tensor offsets,
    std::optional<torch::stable::Tensor> weights, std::vector<int64_t> pooling_types,
    int64_t total_dim, int64_t dtype);
std::vector<torch::stable::Tensor> collection_lookup_cuda(
    torch::stable::Tensor marker, torch::stable::Tensor values, torch::stable::Tensor offsets,
    std::vector<int64_t> embedding_dims, int64_t dtype);

}  // namespace nve
