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

// Host counterpart of launch_rebase_feature_offsets_kernel (cuda_ops/rebase_offsets.cuh):
//   out[f*(B+1) + b] = offsets[f*B + b] - offsets[f*B]
// offsets holds num_features * batch_size + 1 entries, out num_features * (batch_size + 1).
template <typename IndexType>
void cpu_rebase_feature_offsets(const IndexType* offsets,
                                IndexType* out,
                                const int64_t num_features,
                                const int64_t batch_size)
{
  NVE_CHECK_ARG_(num_features > 0, "num_features must be positive, got ", num_features);
  NVE_CHECK_ARG_(batch_size >= 0, "batch_size must be non-negative, got ", batch_size);

  for (int64_t f = 0; f < num_features; f++) {
    const IndexType* in_row = offsets + f * batch_size;
    IndexType* out_row = out + f * (batch_size + 1);
    const IndexType base = in_row[0];
    for (int64_t b = 0; b <= batch_size; b++) {
      out_row[b] = in_row[b] - base;
    }
  }
}

}  // namespace nve
