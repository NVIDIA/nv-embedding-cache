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
#include <tuple>
#include <vector>
#include "cuda_ops/check_offsets.cuh"
#include "cpu_ops/cpu_check_offsets.hpp"
#include "include/default_allocator.hpp"
#include "include/layer_utils.hpp"
#include "include/offset_checker.hpp"
#include "../common/test_buffer.h"

namespace {

// First bad bag found by the kernel, or -1.
template <typename IndexType>
int64_t run_gpu(const std::vector<IndexType>& offsets, IndexType num_keys) {
  const int64_t num_bags = static_cast<int64_t>(offsets.size()) - 1;
  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
  TestBuffer<IndexType> d_offsets(offsets.size() * sizeof(IndexType));
  TestBuffer<unsigned long long> d_first_bad(sizeof(unsigned long long));
  std::copy(offsets.begin(), offsets.end(), d_offsets.ph);
  d_offsets.HtoD(stream);
  CHECK_CUDA_ERROR(cudaMemsetAsync(d_first_bad.pd, 0xFF, sizeof(unsigned long long), stream));
  nve::launch_find_first_bad_offset_kernel<IndexType>(d_offsets.pd, num_bags, num_keys,
                                                      d_first_bad.pd, nullptr, stream);
  d_first_bad.DtoH(stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
  const unsigned long long found = *d_first_bad.ph;
  return found == nve::kNoBadOffset ? -1 : static_cast<int64_t>(found);
}

template <typename IndexType>
int64_t run_cpu(const std::vector<IndexType>& offsets, IndexType num_keys) {
  return nve::cpu_find_first_bad_offset<IndexType>(
      offsets.data(), static_cast<int64_t>(offsets.size()) - 1, num_keys);
}

}  // namespace

template <typename IndexType>
class FindFirstBadOffsetTest : public ::testing::Test {};
using CheckIndexTypes = ::testing::Types<int32_t, int64_t>;
TYPED_TEST_SUITE(FindFirstBadOffsetTest, CheckIndexTypes);

TYPED_TEST(FindFirstBadOffsetTest, FirstBadBag) {
  using T = TypeParam;
  // {offsets, num_keys, first bad bag}
  const std::vector<std::tuple<std::vector<T>, T, int64_t>> cases{
      {{0, 1, 3, 3, 6}, 6, -1},           // well formed, with an empty bag
      {{0}, 0, -1},                       // no bags
      {{0, 2, 1, 3}, 3, 1},               // decreasing pair
      {{0, 1, 100, 6}, 6, 1},             // runs past the keys (and the next bag decreases)
      {{-1, 1, 2}, 2, 0},                 // negative start
      {{0, 1, 2, 3}, 2, 2},               // last offset past the keys
      {{0, 3, 2, 1, 0}, 3, 1},            // several bad bags: the first one is reported
  };
  for (const auto& [offsets, num_keys, expected] : cases) {
    EXPECT_EQ(expected, run_gpu<T>(offsets, num_keys)) << "num_keys=" << num_keys;
    EXPECT_EQ(expected, run_cpu<T>(offsets, num_keys)) << "num_keys=" << num_keys;
  }
}

// Spans several thread blocks; only the bad bag near the end must be reported.
TEST(FindFirstBadOffset, ManyBlocks) {
  const int64_t num_bags = 5000;
  std::vector<int64_t> offsets(num_bags + 1);
  for (int64_t i = 0; i <= num_bags; i++) {
    offsets[i] = i;
  }
  EXPECT_EQ(-1, run_gpu<int64_t>(offsets, num_bags));
  offsets[4321] = 4323;  // bag 4321 now ends after bag 4322 does
  EXPECT_EQ(4321, run_gpu<int64_t>(offsets, num_bags));
  EXPECT_EQ(4321, run_cpu<int64_t>(offsets, num_bags));
}

TEST(FindFirstBadOffset, RejectsNegativeBagCount) {
  int64_t dummy[1] = {0};
  EXPECT_THROW(nve::cpu_find_first_bad_offset<int64_t>(dummy, -1, 0), nve::Exception);
  EXPECT_THROW(
      nve::launch_find_first_bad_offset_kernel<int64_t>(nullptr, -1, 0, nullptr, nullptr, 0),
      nve::Exception);
}

// Warning mode pools from a copy with every offset clamped to [0, clamp(offsets[-1], 0, num_keys)];
// the check result is
// the same as without the copy.
TYPED_TEST(FindFirstBadOffsetTest, WritesClampedCopy) {
  using T = TypeParam;
  const std::vector<T> offsets{-3, 2, 1, 100, 6};
  const T num_keys = 6;
  const std::vector<T> expected{0, 2, 1, 6, 6};
  const int64_t num_bags = static_cast<int64_t>(offsets.size()) - 1;

  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
  TestBuffer<T> d_offsets(offsets.size() * sizeof(T));
  TestBuffer<T> d_clamped(offsets.size() * sizeof(T));
  TestBuffer<unsigned long long> d_first_bad(sizeof(unsigned long long));
  std::copy(offsets.begin(), offsets.end(), d_offsets.ph);
  d_offsets.HtoD(stream);
  CHECK_CUDA_ERROR(cudaMemsetAsync(d_first_bad.pd, 0xFF, sizeof(unsigned long long), stream));
  nve::launch_find_first_bad_offset_kernel<T>(d_offsets.pd, num_bags, num_keys, d_first_bad.pd,
                                              d_clamped.pd, stream);
  d_clamped.DtoH(stream);
  d_first_bad.DtoH(stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
  EXPECT_EQ(expected, std::vector<T>(d_clamped.ph, d_clamped.ph + offsets.size()));
  EXPECT_EQ(0ull, *d_first_bad.ph);  // bag 0 starts below 0
  EXPECT_EQ(0, run_cpu<T>(offsets, num_keys));
}

// A trailing sentinel short of num_keys bounds every clamped offset, as the layers' pooling does.
TYPED_TEST(FindFirstBadOffsetTest, ClampedCopyBoundedBySentinel) {
  using T = TypeParam;
  const std::vector<T> offsets{1, 9, 4};
  const T num_keys = 6;
  const std::vector<T> expected{1, 4, 4};
  const int64_t num_bags = static_cast<int64_t>(offsets.size()) - 1;

  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
  TestBuffer<T> d_offsets(offsets.size() * sizeof(T));
  TestBuffer<T> d_clamped(offsets.size() * sizeof(T));
  TestBuffer<unsigned long long> d_first_bad(sizeof(unsigned long long));
  std::copy(offsets.begin(), offsets.end(), d_offsets.ph);
  d_offsets.HtoD(stream);
  CHECK_CUDA_ERROR(cudaMemsetAsync(d_first_bad.pd, 0xFF, sizeof(unsigned long long), stream));
  nve::launch_find_first_bad_offset_kernel<T>(d_offsets.pd, num_bags, num_keys, d_first_bad.pd,
                                              d_clamped.pd, stream);
  d_clamped.DtoH(stream);
  d_first_bad.DtoH(stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
  EXPECT_EQ(expected, std::vector<T>(d_clamped.ph, d_clamped.ph + offsets.size()));
  EXPECT_EQ(0ull, *d_first_bad.ph);  // bag 0 ends past num_keys
}

// OffsetChecker is the opt-in check C++ callers run before a pooled lookup.
class OffsetCheckerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    CHECK_CUDA_ERROR(cudaStreamCreate(&stream_));
    ctx_ = std::make_shared<nve::LayerExecutionContext>(stream_, stream_, nullptr,
                                                        nve::GetDefaultAllocator(),
                                                        std::vector<nve::context_ptr_t>{});
  }
  void TearDown() override {
    ctx_.reset();
    CHECK_CUDA_ERROR(cudaStreamDestroy(stream_));
  }

  // Runs check_device on `offsets` and returns {returned the input pointer, offsets pooled from}.
  std::pair<bool, std::vector<int64_t>> run_device(nve::OffsetChecker& checker,
                                                   const std::vector<int64_t>& offsets) {
    TestBuffer<int64_t> d_offsets(offsets.size() * sizeof(int64_t));
    std::copy(offsets.begin(), offsets.end(), d_offsets.ph);
    d_offsets.HtoD(stream_);
    const int64_t* result = checker.check_device<int64_t>(
        ctx_, d_offsets.pd, static_cast<int64_t>(offsets.size()), kNumKeys, stream_);
    std::vector<int64_t> pooled(offsets.size());
    CHECK_CUDA_ERROR(cudaMemcpyAsync(pooled.data(), result, pooled.size() * sizeof(int64_t),
                                     cudaMemcpyDeviceToHost, stream_));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream_));
    return {result == d_offsets.pd, pooled};
  }

  static constexpr int64_t kNumKeys = 6;
  const std::vector<int64_t> good_{0, 2, 4, 6};
  const std::vector<int64_t> bad_{0, 2, 1, 9};  // bag 1 decreases, bag 2 runs past the keys
  cudaStream_t stream_{};
  nve::context_ptr_t ctx_;
};

TEST_F(OffsetCheckerTest, NoneChecksNothing) {
  nve::OffsetChecker checker(nve::BoundsCheckMode::None, "test");
  EXPECT_FALSE(checker.enabled());
  const auto [same, pooled] = run_device(checker, bad_);
  EXPECT_TRUE(same);
  EXPECT_EQ(pooled, bad_);
  EXPECT_EQ(checker.check_host<int64_t>(ctx_, bad_.data(), 4, kNumKeys), bad_.data());
}

TEST_F(OffsetCheckerTest, FatalThrowsOnTheFirstBadBag) {
  nve::OffsetChecker checker(nve::BoundsCheckMode::Fatal, "test");
  const auto [same, pooled] = run_device(checker, good_);
  EXPECT_TRUE(same);
  for (const bool device : {true, false}) {
    try {
      if (device) {
        run_device(checker, bad_);
      } else {
        checker.check_host<int64_t>(ctx_, bad_.data(), 4, kNumKeys);
      }
      ADD_FAILURE() << "expected a throw, device=" << device;
    } catch (const nve::InvalidArgumentError& e) {
      EXPECT_NE(std::string(e.what()).find("malformed offsets: bag 1 spans offsets[1] = 2 to "
                                           "offsets[2] = 1"),
                std::string::npos)
          << e.what();
    }
  }
}

TEST_F(OffsetCheckerTest, WarningReturnsAClampedCopy) {
  nve::OffsetChecker checker(nve::BoundsCheckMode::Warning, "test");
  {
    const auto [same, pooled] = run_device(checker, good_);
    EXPECT_TRUE(same);
  }
  // Each offset clamped to [0, 6] (the sentinel); pooling treats the still-decreasing bag 1 as empty.
  const auto [same, pooled] = run_device(checker, bad_);
  EXPECT_FALSE(same);
  EXPECT_EQ(pooled, (std::vector<int64_t>{0, 2, 1, 6}));
  // Host offsets get the same clamped copy.
  EXPECT_EQ(checker.check_host<int64_t>(ctx_, good_.data(), 4, kNumKeys), good_.data());
  const int64_t* host = checker.check_host<int64_t>(ctx_, bad_.data(), 4, kNumKeys);
  EXPECT_NE(host, bad_.data());
  EXPECT_EQ(std::vector<int64_t>(host, host + 4), (std::vector<int64_t>{0, 2, 1, 6}));
  // A short trailing sentinel bounds every offset, on device and host alike.
  const std::vector<int64_t> short_sentinel{1, 9, 4, 4};
  EXPECT_EQ(run_device(checker, short_sentinel).second, (std::vector<int64_t>{1, 4, 4, 4}));
  host = checker.check_host<int64_t>(ctx_, short_sentinel.data(), 4, kNumKeys);
  EXPECT_EQ(std::vector<int64_t>(host, host + 4), (std::vector<int64_t>{1, 4, 4, 4}));
}
