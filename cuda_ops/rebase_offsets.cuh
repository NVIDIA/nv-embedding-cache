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
#include <stdint.h>
#include <cuda_runtime.h>
#include "cuda_ops/cuda_common.h"
#include "include/bit_ops.hpp"
#include "include/common.hpp"

namespace nve {

template<typename IndexType>
__global__ void rebase_feature_offsets_kernel(const IndexType* __restrict__ offsets,
                                              IndexType* __restrict__ out,
                                              const int64_t batch_size,
                                              const int64_t num_out)
{
    const int64_t id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= num_out) {
      return;
    }

    const int64_t row_size = batch_size + 1;
    const int64_t feature = id / row_size;
    const int64_t bag = id - feature * row_size;
    const int64_t base = feature * batch_size;
    out[id] = offsets[base + bag] - offsets[base];
}

// Splits flat feature-major CSR offsets into one zero-based row per feature.
//
// offsets holds num_features * batch_size + 1 entries; feature f's bags are
// offsets[f*B .. f*B + B] (consecutive features share a boundary). out receives
// num_features rows of batch_size + 1 entries each:
//   out[f*(B+1) + b] = offsets[f*B + b] - offsets[f*B]
// so row f indexes feature f's key slice values[offsets[f*B] .. offsets[(f+1)*B]). The feature
// boundaries are validated by the caller. Malformed interior offsets are kept as they are, so the
// layer that pools feature f checks them per its bounds_check_mode.
template<typename IndexType>
void launch_rebase_feature_offsets_kernel(const IndexType* offsets,
                                          IndexType* out,
                                          const int64_t num_features,
                                          const int64_t batch_size,
                                          const cudaStream_t stream)
{
    NVE_CHECK_ARG_(num_features > 0, "num_features must be positive, got ", num_features);
    NVE_CHECK_ARG_(batch_size >= 0, "batch_size must be non-negative, got ", batch_size);

    const int64_t num_out = num_features * (batch_size + 1);
    constexpr uint32_t block_size = 256;
    const auto grid_size = static_cast<uint32_t>(ceil_div(num_out, static_cast<int64_t>(block_size)));
    rebase_feature_offsets_kernel<IndexType><<<grid_size, block_size, 0, stream>>>(
        offsets, out, batch_size, num_out);
    NVE_CHECK_(cudaGetLastError()); // Check kernel launch didn't generate an error
}

}  // namespace nve
