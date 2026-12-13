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

// Value of *first_bad when every bag is well formed.
constexpr unsigned long long kNoBadOffset = ~0ull;

template<typename IndexType>
__global__ void find_first_bad_offset_kernel(const IndexType* __restrict__ offsets,
                                             const int64_t num_bags,
                                             const IndexType num_keys,
                                             unsigned long long* __restrict__ first_bad,
                                             IndexType* __restrict__ clamped)
{
    // One thread per offset: offset i is clamped by thread i, bag i is checked by thread i.
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i > num_bags) {
      return;
    }
    const IndexType start = offsets[i];
    if (clamped != nullptr) {
      // Bound by the clamped trailing sentinel, as the layers' pooling does, so every layer pools
      // the clamped copy alike.
      const IndexType zero = 0;
      const IndexType last = offsets[num_bags];
      const IndexType bound = last < zero ? zero : (last > num_keys ? num_keys : last);
      clamped[i] = start < zero ? zero : (start > bound ? bound : start);
    }
    if (i == num_bags) {
      return;
    }
    const IndexType end = offsets[i + 1];
    if (start < 0 || start > end || end > num_keys) {
      atomicMin(first_bad, static_cast<unsigned long long>(i));
    }
}

// Validates CSR bag offsets: bag b (0 <= b < num_bags) is well formed iff
//   0 <= offsets[b] <= offsets[b + 1] <= num_keys.
// Writes the smallest malformed bag index to *first_bad, which the caller must initialize to
// kNoBadOffset (e.g. cudaMemsetAsync(first_bad, 0xFF, ...)) on `stream`; it stays kNoBadOffset when
// every bag is well formed. offsets holds num_bags + 1 entries. When `clamped` is not null it
// receives the num_bags + 1 offsets clamped to [0, bound], bound = clamp(offsets[num_bags], 0,
// num_keys) (a decreasing bag stays decreasing, which pooling treats as empty).
template<typename IndexType>
void launch_find_first_bad_offset_kernel(const IndexType* offsets,
                                         const int64_t num_bags,
                                         const IndexType num_keys,
                                         unsigned long long* first_bad,
                                         IndexType* clamped,
                                         const cudaStream_t stream)
{
    NVE_CHECK_ARG_(num_bags >= 0, "num_bags must be non-negative, got ", num_bags);
    if (num_bags == 0 && clamped == nullptr) {
      return;
    }
    constexpr uint32_t block_size = 256;
    const auto grid_size =
        static_cast<uint32_t>(ceil_div(num_bags + 1, static_cast<int64_t>(block_size)));
    find_first_bad_offset_kernel<IndexType><<<grid_size, block_size, 0, stream>>>(
        offsets, num_bags, num_keys, first_bad, clamped);
    NVE_CHECK_(cudaGetLastError()); // Check kernel launch didn't generate an error
}

}  // namespace nve
