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

#include <atomic>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>
#include <nve_types.hpp>

namespace nve {

/**
 * Applies a BoundsCheckMode to the CSR offsets of pooled lookups. The embedding layers don't check
 * offsets themselves; callers that want a check (the Python bindings, or a C++ user) run this
 * before EmbeddingLayerBase::lookup and pass the offsets it returns.
 *
 * A bag b is malformed unless 0 <= offsets[b] <= offsets[b + 1] <= num_keys. In Warning mode the
 * first malformed lookup is logged (once per checker) and pooling uses the offsets clamped to
 * [0, bound], bound = clamp(offsets[num_bags], 0, num_keys) (the bound the layers' pooling uses),
 * which makes a decreasing bag empty and truncates an overlong one. In Fatal mode
 * the check throws. In None mode nothing runs. Checking synchronizes the lookup stream.
 */
class OffsetChecker {
 public:
  OffsetChecker(BoundsCheckMode mode, std::string layer_name);
  OffsetChecker(const OffsetChecker&) = delete;
  OffsetChecker& operator=(const OffsetChecker&) = delete;

  BoundsCheckMode mode() const { return mode_; }
  bool enabled() const { return mode_ != BoundsCheckMode::None; }

  // Checks host-resident offsets (num_offsets = num_bags + 1). Returns the offsets to pool from: in
  // Warning mode, when a bag is malformed, a copy clamped as above that `ctx` owns;
  // otherwise `offsets`.
  template <typename KeyType>
  const KeyType* check_host(context_ptr_t& ctx, const KeyType* offsets, int64_t num_offsets,
                            int64_t num_keys);

  // Checks device-resident offsets on `stream` and synchronizes it. Returns the offsets to pool
  // from: in Warning mode, when a bag is malformed, a copy clamped as above that `ctx`
  // owns; otherwise `offsets`.
  template <typename KeyType>
  const KeyType* check_device(context_ptr_t& ctx, const KeyType* offsets, int64_t num_offsets,
                              int64_t num_keys, cudaStream_t stream);

 private:
  // Throws (Fatal) or logs once (Warning) about bag `bag` spanning [start, end).
  void report(int64_t bag, int64_t start, int64_t end, int64_t num_keys);

  const BoundsCheckMode mode_;
  const std::string layer_name_;
  std::atomic<bool> warned_{false};
};

}  // namespace nve
