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

// Tests for EmbeddingForwardScatter (cuda_ops/scatter.cuh).

#include "kernel_test_common.cuh"
#include <cstring>
#include <functional>
#include <vector>

namespace {

constexpr int8_t kDstSentinel = 0x55;

// Fills src with a per-(index,byte) distinguishable pattern, dst with a sentinel that
// never collides with the src pattern, runs EmbeddingForwardScatter, and verifies:
// a hit_mask bit set for an index means scatter must skip it (dst stays the sentinel),
// a bit unset means dst must equal src for that row.
void RunScatterHitMaskTest(int32_t num_indices, uint32_t embed_width_in_bytes,
                            const std::function<bool(int32_t)>& is_hit) {
  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));

  TestBuffer<int8_t> src(static_cast<size_t>(num_indices) * embed_width_in_bytes);
  TestBuffer<int8_t> dst(static_cast<size_t>(num_indices) * embed_width_in_bytes);
  const int64_t hitmask_elems = nve::ceil_div<int64_t>(num_indices, 64);
  TestBuffer<uint64_t> hit_mask(static_cast<size_t>(hitmask_elems) * sizeof(uint64_t));
  std::memset(hit_mask.ph, 0, hit_mask.size_);

  for (int32_t i = 0; i < num_indices; i++) {
    for (uint32_t b = 0; b < embed_width_in_bytes; b++) {
      src.ph[i * embed_width_in_bytes + b] = static_cast<int8_t>((i * 31 + b) & 0x7f);
      dst.ph[i * embed_width_in_bytes + b] = kDstSentinel;
    }
    if (is_hit(i)) {
      hit_mask.ph[i / 64] |= (uint64_t{1} << (i % 64));
    }
  }
  src.HtoD(stream);
  dst.HtoD(stream);
  hit_mask.HtoD(stream);

  nve::EmbeddingForwardScatter(src.pd, dst.pd, embed_width_in_bytes, embed_width_in_bytes,
                               embed_width_in_bytes, hit_mask.pd, num_indices, stream);

  dst.DtoH(stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

  for (int32_t i = 0; i < num_indices; i++) {
    const int8_t* src_row = src.ph + i * embed_width_in_bytes;
    const int8_t* dst_row = dst.ph + i * embed_width_in_bytes;
    if (is_hit(i)) {
      for (uint32_t b = 0; b < embed_width_in_bytes; b++) {
        EXPECT_EQ(dst_row[b], kDstSentinel) << "hit index " << i << " byte " << b
                                            << " should not have been scattered";
      }
    } else {
      EXPECT_TRUE(std::equal(src_row, src_row + embed_width_in_bytes, dst_row))
          << "miss index " << i << " was not scattered correctly";
    }
  }
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}

}  // namespace

// ---------------------------------------------------------------------------------
// hit_mask bit set vs unset: scatter must skip writing when the corresponding
// bit is 1 (scatter.cuh:47-49), and write when 0.
// ---------------------------------------------------------------------------------
TEST(ScatterHitMask, AlternatingBitsAreSkipped) {
  RunScatterHitMaskTest(200, 64, [](int32_t i) { return (i % 2) == 0; });
}

TEST(ScatterHitMask, AllHitsProduceNoWrites) {
  RunScatterHitMaskTest(80, 32, [](int32_t) { return true; });
}

TEST(ScatterHitMask, AllMissesScatterEverything) {
  RunScatterHitMaskTest(80, 32, [](int32_t) { return false; });
}

// ---------------------------------------------------------------------------------
// Mask boundary indices: embed values at mask_entry boundaries (63, 64, 65) to
// catch off-by-one errors in `embed/64` / `embed%64` (scatter.cuh:42-45).
// ---------------------------------------------------------------------------------
TEST(ScatterHitMask, MaskWordBoundaryIndices) {
  // Spans two uint64_t hit_mask words; only the three indices straddling the boundary
  // between word 0 (bits 0-63) and word 1 (bits 0-63, entry 64) are hits.
  RunScatterHitMaskTest(130, 16, [](int32_t i) { return i == 63 || i == 64 || i == 65; });
}

TEST(ScatterHitMask, LastIndexInWordIsHit) {
  RunScatterHitMaskTest(65, 16, [](int32_t i) { return i == 63; });
}

TEST(ScatterHitMask, FirstIndexOfSecondWordIsHit) {
  RunScatterHitMaskTest(65, 16, [](int32_t i) { return i == 64; });
}

// ---------------------------------------------------------------------------------
// Each embed_width_in_bytes branch in EmbeddingForwardScatter (mod 16/8/4/2,
// scatter.cuh:122-134): confirm correct vector width is selected and data is
// correctly copied for each. All-miss so every row must be scattered.
// ---------------------------------------------------------------------------------
TEST(ScatterWidthBranch, Width16UsesVec4Float) {
  RunScatterHitMaskTest(50, 16, [](int32_t) { return false; });
}

TEST(ScatterWidthBranch, Width8UsesVec2Float) {
  RunScatterHitMaskTest(50, 8, [](int32_t) { return false; });
}

TEST(ScatterWidthBranch, Width4UsesVec1Float) {
  RunScatterHitMaskTest(50, 4, [](int32_t) { return false; });
}

TEST(ScatterWidthBranch, Width2UsesVec1Half) {
  RunScatterHitMaskTest(50, 2, [](int32_t) { return false; });
}

// Widths that are multiples of a larger branch but not the largest one should still
// take the coarsest matching branch (e.g. 48 is a multiple of both 16 and 8; the %16
// check comes first in EmbeddingForwardScatter so it wins).
TEST(ScatterWidthBranch, Width48PrefersVec4Branch) {
  RunScatterHitMaskTest(50, 48, [](int32_t) { return false; });
}

// ---------------------------------------------------------------------------------
// Rows whose width and strides share no common vector size: an odd width falls back to byte copies.
// Unaligned strides: rows start at multiples of the strides, so a 64-byte row with 68/72-byte
// strides must not use 16-byte accesses (that faults with a misaligned address).
// ---------------------------------------------------------------------------------
static void RunScatterStrideTest(uint32_t width, uint32_t src_stride, uint32_t dst_stride) {
  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));

  constexpr int32_t num_indices = 10;
  TestBuffer<int8_t> src(static_cast<size_t>(num_indices) * src_stride);
  TestBuffer<int8_t> dst(static_cast<size_t>(num_indices) * dst_stride);
  TestBuffer<uint64_t> hit_mask(sizeof(uint64_t));
  std::memset(hit_mask.ph, 0, hit_mask.size_);  // all misses: every row is scattered
  for (size_t b = 0; b < src.size_; b++) src.ph[b] = static_cast<int8_t>((b * 17) & 0x7f);
  std::memset(dst.ph, kDstSentinel, dst.size_);
  src.HtoD(stream);
  dst.HtoD(stream);
  hit_mask.HtoD(stream);

  nve::EmbeddingForwardScatter(src.pd, dst.pd, width, src_stride, dst_stride, hit_mask.pd,
                               num_indices, stream);

  dst.DtoH(stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
  for (int32_t i = 0; i < num_indices; i++) {
    for (uint32_t b = 0; b < dst_stride; b++) {
      const int8_t expected = b < width ? src.ph[i * src_stride + b] : kDstSentinel;
      ASSERT_EQ(dst.ph[i * dst_stride + b], expected) << "index " << i << " byte " << b;
    }
  }
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}

TEST(ScatterOddWidth, CopiesBytewise) { RunScatterStrideTest(5, 5, 5); }
TEST(ScatterStride, UnalignedStridesCopyRows) { RunScatterStrideTest(64, 68, 72); }

// ---------------------------------------------------------------------------------
// Destination offsets past 4 GiB: with a 2 GiB destination stride, index 2 starts exactly at
// byte 2^32, which a 32-bit offset would wrap onto index 0.
// ---------------------------------------------------------------------------------
TEST(ScatterLargeBuffer, DstOffsetBeyond4GiB) {
  constexpr uint32_t width = 64;
  constexpr int32_t num_indices = 3;
  constexpr uint32_t dst_stride = 1u << 31;
  const size_t dst_bytes = static_cast<size_t>(num_indices - 1) * dst_stride + width;

  size_t free_mem = 0, total_mem = 0;
  CHECK_CUDA_ERROR(cudaMemGetInfo(&free_mem, &total_mem));
  if (free_mem < dst_bytes + (512ull << 20)) {
    GTEST_SKIP() << "Needs ~4.5 GiB of free GPU memory";
  }

  cudaStream_t stream;
  CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
  void* d_dst = nullptr;
  CHECK_CUDA_ERROR(cudaMalloc(&d_dst, dst_bytes));
  CHECK_CUDA_ERROR(cudaMemsetAsync(d_dst, kDstSentinel, dst_bytes, stream));

  TestBuffer<int8_t> src(static_cast<size_t>(num_indices) * width);
  TestBuffer<uint64_t> hit_mask(sizeof(uint64_t));
  hit_mask.ph[0] = 0;  // all misses: every row is scattered
  for (uint32_t i = 0; i < num_indices * width; i++) {
    src.ph[i] = static_cast<int8_t>((i * 7 + 1) & 0x3f);
  }
  src.HtoD(stream);
  hit_mask.HtoD(stream);

  nve::EmbeddingForwardScatter(src.pd, d_dst, width, width, dst_stride, hit_mask.pd, num_indices,
                               stream);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

  std::vector<int8_t> row(width);
  for (int32_t i = 0; i < num_indices; i++) {
    const auto* dst_row = static_cast<const int8_t*>(d_dst) + static_cast<uint64_t>(i) * dst_stride;
    CHECK_CUDA_ERROR(cudaMemcpy(row.data(), dst_row, width, cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::equal(row.begin(), row.end(), src.ph + i * width)) << "index " << i;
  }
  CHECK_CUDA_ERROR(cudaFree(d_dst));
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}
