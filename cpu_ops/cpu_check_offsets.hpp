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

#include "include/common.hpp"
#include <cstdint>

namespace nve {

// Host counterpart of launch_find_first_bad_offset_kernel (cuda_ops/check_offsets.cuh): returns the
// smallest bag b with !(0 <= offsets[b] <= offsets[b + 1] <= num_keys), or -1 when every bag is
// well formed. offsets holds num_bags + 1 entries.
template <typename IndexType>
int64_t cpu_find_first_bad_offset(const IndexType* offsets,
                                  const int64_t num_bags,
                                  const IndexType num_keys)
{
  NVE_CHECK_ARG_(num_bags >= 0, "num_bags must be non-negative, got ", num_bags);
  for (int64_t b = 0; b < num_bags; b++) {
    const IndexType start = offsets[b];
    const IndexType end = offsets[b + 1];
    if (start < 0 || start > end || end > num_keys) {
      return b;
    }
  }
  return -1;
}

}  // namespace nve
