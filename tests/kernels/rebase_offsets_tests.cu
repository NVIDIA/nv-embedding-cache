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

#include "gtest/gtest.h"
#include <algorithm>
#include <random>
#include <vector>
#include "cuda_ops/rebase_offsets.cuh"
#include "cpu_ops/cpu_rebase_offsets.hpp"
#include "../common/test_buffer.h"

namespace {

// Flat feature-major CSR offsets with random bag sizes (including empty bags).
template <typename IndexType>
std::vector<IndexType> make_flat_offsets(int64_t num_features, int64_t batch_size, uint32_t seed) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> bag_size(0, 5);
  std::vector<IndexType> offsets(num_features * batch_size + 1);
  offsets[0] = 0;
  for (size_t i = 1; i < offsets.size(); i++) {
    offsets[i] = offsets[i - 1] + static_cast<IndexType>(bag_size(gen));
  }
  return offsets;
}

template <typename IndexType>
std::vector<IndexType> reference_rebase(const std::vector<IndexType>& offsets,
                                        int64_t num_features, int64_t batch_size) {
  std::vector<IndexType> out;
  for (int64_t f = 0; f < num_features; f++) {
    const IndexType base = offsets[f * batch_size];
    for (int64_t b = 0; b <= batch_size; b++) {
      out.push_back(offsets[f * batch_size + b] - base);
    }
  }
  return out;
}

template <typename IndexType>
std::vector<IndexType> run_gpu(const std::vector<IndexType>& offsets,
                               int64_t num_features, int64_t batch_size) {
  const size_t num_out = num_features * (batch_size + 1);
  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
  TestBuffer<IndexType> d_in(offsets.size() * sizeof(IndexType));
  TestBuffer<IndexType> d_out(num_out * sizeof(IndexType));
  std::copy(offsets.begin(), offsets.end(), d_in.ph);
  d_in.HtoD(stream);
  nve::launch_rebase_feature_offsets_kernel<IndexType>(d_in.pd, d_out.pd, num_features,
                                                       batch_size, stream);
  d_out.DtoH(stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
  return std::vector<IndexType>(d_out.ph, d_out.ph + num_out);
}

template <typename IndexType>
std::vector<IndexType> run_cpu(const std::vector<IndexType>& offsets,
                               int64_t num_features, int64_t batch_size) {
  std::vector<IndexType> out(num_features * (batch_size + 1));
  nve::cpu_rebase_feature_offsets<IndexType>(offsets.data(), out.data(), num_features, batch_size);
  return out;
}

}  // namespace

// The example from docs/aoti_parallel_lookup_plan.md: F=2, B=2.
TEST(RebaseFeatureOffsets, PlanExample) {
  const std::vector<int64_t> offsets{0, 1, 3, 5, 7};
  const std::vector<int64_t> expected{0, 1, 3, 0, 2, 4};
  EXPECT_EQ(expected, run_gpu<int64_t>(offsets, 2, 2));
  EXPECT_EQ(expected, run_cpu<int64_t>(offsets, 2, 2));
}

template <typename IndexType>
class RebaseFeatureOffsetsTest : public ::testing::Test {};
using RebaseIndexTypes = ::testing::Types<int32_t, int64_t>;
TYPED_TEST_SUITE(RebaseFeatureOffsetsTest, RebaseIndexTypes);

TYPED_TEST(RebaseFeatureOffsetsTest, MatchesReference) {
  // (num_features, batch_size); the larger cases span several thread blocks.
  const std::vector<std::pair<int64_t, int64_t>> shapes{
      {1, 1}, {1, 7}, {3, 1}, {5, 4}, {26, 256}, {7, 1000}};
  uint32_t seed = 0;
  for (const auto& [num_features, batch_size] : shapes) {
    const auto offsets = make_flat_offsets<TypeParam>(num_features, batch_size, seed++);
    const auto expected = reference_rebase(offsets, num_features, batch_size);
    EXPECT_EQ(expected, run_gpu(offsets, num_features, batch_size))
        << "F=" << num_features << " B=" << batch_size;
    EXPECT_EQ(expected, run_cpu(offsets, num_features, batch_size))
        << "F=" << num_features << " B=" << batch_size;
  }
}

// Offsets that don't start at 0 (e.g. a slice of a larger batch) still rebase per feature.
TEST(RebaseFeatureOffsets, NonZeroGlobalBase) {
  const std::vector<int64_t> offsets{10, 12, 12, 15};  // F=3, B=1
  const std::vector<int64_t> expected{0, 2, 0, 0, 0, 3};
  EXPECT_EQ(expected, run_gpu<int64_t>(offsets, 3, 1));
  EXPECT_EQ(expected, run_cpu<int64_t>(offsets, 3, 1));
}

// B=0: every feature has no bags, so each row is the single entry 0.
TEST(RebaseFeatureOffsets, EmptyBatch) {
  const std::vector<int64_t> offsets{4};
  const std::vector<int64_t> expected{0, 0, 0};
  EXPECT_EQ(expected, run_gpu<int64_t>(offsets, 3, 0));
  EXPECT_EQ(expected, run_cpu<int64_t>(offsets, 3, 0));
}

// Malformed interior offsets are rebased as they are (not clamped), so the layer that pools each
// feature sees, and can check, exactly the bad bags the caller passed.
TEST(RebaseFeatureOffsets, KeepsMalformedInteriorOffsets) {
  // F=2, B=3. Feature 0 (keys 0..3): 100 runs past its keys and -5 is below its start. Feature 1
  // (keys 3..6): 2 points into feature 0.
  const std::vector<int64_t> offsets{0, 100, -5, 3, 2, 5, 6};
  const std::vector<int64_t> expected{0, 100, -5, 3, 0, -1, 2, 3};
  EXPECT_EQ(expected, run_gpu<int64_t>(offsets, 2, 3));
  EXPECT_EQ(expected, run_cpu<int64_t>(offsets, 2, 3));
}

TEST(RebaseFeatureOffsets, RejectsInvalidShape) {
  int64_t dummy[2] = {0, 0};
  EXPECT_THROW(nve::cpu_rebase_feature_offsets<int64_t>(dummy, dummy, 0, 1), nve::Exception);
  EXPECT_THROW(nve::cpu_rebase_feature_offsets<int64_t>(dummy, dummy, 1, -1), nve::Exception);
  EXPECT_THROW(nve::launch_rebase_feature_offsets_kernel<int64_t>(nullptr, nullptr, 0, 1, 0),
               nve::Exception);
  EXPECT_THROW(nve::launch_rebase_feature_offsets_kernel<int64_t>(nullptr, nullptr, 1, -1, 0),
               nve::Exception);
}
