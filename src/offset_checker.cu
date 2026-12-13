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

#include <offset_checker.hpp>

#include <algorithm>
#include <utility>

#include <common.hpp>
#include <execution_context.hpp>
#include "cpu_ops/cpu_check_offsets.hpp"
#include "cuda_ops/check_offsets.cuh"

namespace nve {

NVE_DEFINE_JSON_ENUM_CONVERSION_(BoundsCheckMode, BoundsCheckMode::None, BoundsCheckMode::Warning,
                                 BoundsCheckMode::Fatal)

OffsetChecker::OffsetChecker(const BoundsCheckMode mode, std::string layer_name)
    : mode_(mode), layer_name_(std::move(layer_name)) {
  NVE_CHECK_ARG_(mode == BoundsCheckMode::None || mode == BoundsCheckMode::Warning ||
                     mode == BoundsCheckMode::Fatal,
                 "Invalid bounds_check_mode ", static_cast<uint64_t>(mode));
}

template <typename KeyType>
const KeyType* OffsetChecker::check_host(context_ptr_t& ctx, const KeyType* offsets,
                                         const int64_t num_offsets, const int64_t num_keys) {
  if (!enabled() || num_offsets < 2) {
    return offsets;
  }
  const int64_t bag = cpu_find_first_bad_offset<KeyType>(offsets, num_offsets - 1,
                                                         static_cast<KeyType>(num_keys));
  if (bag < 0) {
    return offsets;
  }
  report(bag, static_cast<int64_t>(offsets[bag]), static_cast<int64_t>(offsets[bag + 1]),
         num_keys);

  // Warning: clamp each offset to [0, bound], bound = clamp(offsets[last], 0, num_keys), like the
  // device kernel.
  NVE_CHECK_(ctx != nullptr, "Invalid context");
  auto* clamped = static_cast<KeyType*>(ctx->get_buffer(
      "offset_check_clamped", static_cast<size_t>(num_offsets) * sizeof(KeyType),
      true /*host_alloc*/));
  NVE_CHECK_(clamped != nullptr, "Failed to allocate the offset check buffers");
  const auto max_offset =
      std::clamp<KeyType>(offsets[num_offsets - 1], KeyType{0}, static_cast<KeyType>(num_keys));
  for (int64_t i = 0; i < num_offsets; i++) {
    clamped[i] = std::clamp<KeyType>(offsets[i], KeyType{0}, max_offset);
  }
  return clamped;
}

template <typename KeyType>
const KeyType* OffsetChecker::check_device(context_ptr_t& ctx, const KeyType* offsets,
                                           const int64_t num_offsets, const int64_t num_keys,
                                           const cudaStream_t stream) {
  if (!enabled() || num_offsets < 2) {
    return offsets;
  }
  NVE_CHECK_(ctx != nullptr, "Invalid context");
  auto* d_first_bad = static_cast<unsigned long long*>(
      ctx->get_buffer("offset_check_result", sizeof(unsigned long long), false /*host_alloc*/));
  auto* h_first_bad = static_cast<unsigned long long*>(
      ctx->get_buffer("offset_check_result", sizeof(unsigned long long), true /*host_alloc*/));
  KeyType* clamped = nullptr;
  if (mode_ == BoundsCheckMode::Warning) {
    clamped = static_cast<KeyType*>(ctx->get_buffer(
        "offset_check_clamped", static_cast<size_t>(num_offsets) * sizeof(KeyType),
        false /*host_alloc*/));
  }
  NVE_CHECK_(d_first_bad != nullptr && h_first_bad != nullptr &&
                 (mode_ != BoundsCheckMode::Warning || clamped != nullptr),
             "Failed to allocate the offset check buffers");

  NVE_CHECK_(cudaMemsetAsync(d_first_bad, 0xFF, sizeof(unsigned long long), stream));
  launch_find_first_bad_offset_kernel<KeyType>(offsets, num_offsets - 1,
                                               static_cast<KeyType>(num_keys), d_first_bad,
                                               clamped, stream);
  NVE_CHECK_(cudaMemcpyAsync(h_first_bad, d_first_bad, sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost, stream));
  NVE_CHECK_(cudaStreamSynchronize(stream));
  const unsigned long long found = *h_first_bad;
  if (found == kNoBadOffset) {
    return offsets;
  }

  // Error path only: one more round trip for the report.
  const auto bag = static_cast<int64_t>(found);
  KeyType span[2] = {0, 0};
  NVE_CHECK_(cudaMemcpyAsync(span, offsets + bag, sizeof(span), cudaMemcpyDeviceToHost, stream));
  NVE_CHECK_(cudaStreamSynchronize(stream));
  report(bag, static_cast<int64_t>(span[0]), static_cast<int64_t>(span[1]), num_keys);
  return clamped;
}

void OffsetChecker::report(const int64_t bag, const int64_t start, const int64_t end,
                           const int64_t num_keys) {
  const std::string message =
      to_string("malformed offsets: bag ", bag, " spans offsets[", bag, "] = ", start,
                " to offsets[", bag + 1, "] = ", end, ", outside [0, ", num_keys,
                "] or decreasing");
  if (mode_ == BoundsCheckMode::Fatal) {
    NVE_THROW_ARG_(message);
  }
  if (!warned_.exchange(true)) {
    NVE_LOG_WARNING_("Layer '", layer_name_, "': ", message, "; pooling clamps the offsets to [0, ",
                     num_keys, "]. Further malformed lookups of this layer are not reported.");
  }
}

template const int32_t* OffsetChecker::check_host<int32_t>(context_ptr_t&, const int32_t*, int64_t,
                                                            int64_t);
template const int64_t* OffsetChecker::check_host<int64_t>(context_ptr_t&, const int64_t*, int64_t,
                                                            int64_t);
template const int32_t* OffsetChecker::check_device<int32_t>(context_ptr_t&, const int32_t*,
                                                              int64_t, int64_t, cudaStream_t);
template const int64_t* OffsetChecker::check_device<int64_t>(context_ptr_t&, const int64_t*,
                                                              int64_t, int64_t, cudaStream_t);

}  // namespace nve
