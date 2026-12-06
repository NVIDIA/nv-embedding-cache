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

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <bit_ops.hpp>
#include <buffer_wrapper.hpp>
#include <common.hpp>
#include <cstdint>
#include <default_allocator.hpp>
#include <include/ecache/embedding_cache_combined.cuh>
#include <include/execution_context.hpp>
#include <include/gpu_table.hpp>
#include <limits>
#include <memory>
#include <vector>

namespace {

struct CudaFreeDeleter {
  void operator()(void* ptr) const noexcept {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
};

template <typename T>
using DevicePtr = std::unique_ptr<T, CudaFreeDeleter>;

template <typename T>
DevicePtr<T> AllocDeviceArray(size_t count) {
  T* raw = nullptr;
  NVE_CHECK_(cudaMalloc(&raw, count * sizeof(T)));
  return DevicePtr<T>(raw);
}

using IndexT = int64_t;
using TagT = int64_t;
using CacheT = nve::EmbedCacheSA<IndexT, TagT>;
constexpr uint32_t kNumWays = CacheT::NUM_WAYS;

struct UpdateKernelRunResult {
  std::vector<CacheT::ModifyEntry> entries;
  int8_t* cache_base = nullptr;
  const int8_t* values_base = nullptr;
  uint64_t num_sets = 0;
  uint64_t row_bytes = 0;
  uint64_t lo_set = 3;
  uint32_t lo_way = 2;
  TagT lo_tag = 2;
  uint64_t hi_set = 0;
  uint32_t hi_way = 5;
  TagT hi_tag = 7;
};

// Launches ComputeSetUpdateData on a cache geometry whose total data bytes exceed 4 GiB,
// returning ModifyEntry records for one low-offset key and one >4 GiB high-offset key.
UpdateKernelRunResult RunSetUpdateDataAbove4GiB(uint64_t value_stride) {
  UpdateKernelRunResult out;
  out.row_bytes = 4096;
  // Ensure (hi_set * kNumWays + hi_way) * row_bytes > UINT32_MAX.
  out.num_sets = (uint64_t{1} << 32) / (kNumWays * out.row_bytes) + 16;
  out.hi_set = out.num_sets - 1;

  constexpr uint32_t kMaxUpdateSize = 16;
  constexpr TagT kSentinel = -1;

  const size_t total_tag_slots = static_cast<size_t>(out.num_sets * kNumWays);
  auto d_tags = AllocDeviceArray<TagT>(total_tag_slots);
  NVE_CHECK_(cudaMemset(d_tags.get(), 0xFF, total_tag_slots * sizeof(TagT)));

  const size_t lo_slot = static_cast<size_t>(out.lo_set * kNumWays + out.lo_way);
  const size_t hi_slot = static_cast<size_t>(out.hi_set * kNumWays + out.hi_way);
  NVE_CHECK_(cudaMemcpy(d_tags.get() + lo_slot, &out.lo_tag, sizeof(TagT), cudaMemcpyHostToDevice));
  NVE_CHECK_(cudaMemcpy(d_tags.get() + hi_slot, &out.hi_tag, sizeof(TagT), cudaMemcpyHostToDevice));

  const std::vector<IndexT> h_keys{
      static_cast<IndexT>(static_cast<uint64_t>(out.lo_tag) * out.num_sets + out.lo_set),
      static_cast<IndexT>(static_cast<uint64_t>(out.hi_tag) * out.num_sets + out.hi_set),
  };
  auto d_keys = AllocDeviceArray<IndexT>(h_keys.size());
  NVE_CHECK_(cudaMemcpy(d_keys.get(), h_keys.data(), h_keys.size() * sizeof(IndexT),
                        cudaMemcpyHostToDevice));

  auto d_entries = AllocDeviceArray<CacheT::ModifyEntry>(kMaxUpdateSize);
  auto d_list = AllocDeviceArray<CacheT::ModifyList>(1);

  CacheT::ModifyList h_list{};
  h_list.entries = d_entries.get();
  h_list.num_entries = 0;
  NVE_CHECK_(cudaMemcpy(d_list.get(), &h_list, sizeof(CacheT::ModifyList), cudaMemcpyHostToDevice));

  // SetUpdateDataKernel only performs pointer arithmetic on cache_base/values_base and
  // never dereferences them; using distinct synthetic bases avoids allocating >4 GiB.
  out.cache_base = reinterpret_cast<int8_t*>(uintptr_t{1} << 40);
  out.values_base = reinterpret_cast<const int8_t*>(uintptr_t{1} << 41);

  NVE_CHECK_((nve::ComputeSetUpdateData<IndexT, TagT, kNumWays>(
      out.cache_base, out.values_base, d_keys.get(), h_keys.size(), out.num_sets,
      value_stride, out.row_bytes, d_tags.get(), kMaxUpdateSize, d_list.get(), kSentinel, 0)));
  NVE_CHECK_(cudaDeviceSynchronize());

  NVE_CHECK_(cudaMemcpy(&h_list, d_list.get(), sizeof(CacheT::ModifyList), cudaMemcpyDeviceToHost));
  out.entries.resize(h_list.num_entries);
  if (h_list.num_entries > 0) {
    NVE_CHECK_(cudaMemcpy(out.entries.data(), d_entries.get(),
                          h_list.num_entries * sizeof(CacheT::ModifyEntry),
                          cudaMemcpyDeviceToHost));
  }
  return out;
}

const CacheT::ModifyEntry* FindEntryBySet(
    const std::vector<CacheT::ModifyEntry>& entries, uint32_t set_idx) {
  for (const auto& entry : entries) {
    if (entry.set == set_idx) {
      return &entry;
    }
  }
  return nullptr;
}

void ExpectTwoKeysRows(nve::GpuTable<int64_t>& tb, nve::context_ptr_t& ctx,
                       int64_t* d_keys, nve::bitmask64_t* d_hitmask, float* d_out,
                       int64_t row_bytes, float expected_lo, float expected_hi) {
  const int64_t row_floats = row_bytes / static_cast<int64_t>(sizeof(float));
  NVE_CHECK_(cudaMemset(d_out, 0, 2 * static_cast<size_t>(row_bytes)));
  NVE_CHECK_(cudaMemset(d_hitmask, 0, sizeof(nve::bitmask64_t)));

  auto keys_bw = std::make_shared<nve::BufferWrapper<const void>>(
      ctx, "keys", d_keys, 2 * sizeof(int64_t));
  auto hitmask_bw = std::make_shared<nve::BufferWrapper<nve::bitmask64_t>>(
      ctx, "hit_mask", d_hitmask, sizeof(nve::bitmask64_t));
  auto out_bw = std::make_shared<nve::BufferWrapper<void>>(
      ctx, "values", d_out, 2 * static_cast<size_t>(row_bytes));
  tb.find(ctx, 2, std::move(keys_bw), std::move(hitmask_bw), row_bytes, std::move(out_bw),
          nullptr);
  NVE_CHECK_(cudaDeviceSynchronize());

  nve::bitmask64_t h_hitmask = 0;
  std::vector<float> h_out(2 * static_cast<size_t>(row_floats), 0.0f);
  NVE_CHECK_(cudaMemcpy(&h_hitmask, d_hitmask, sizeof(nve::bitmask64_t), cudaMemcpyDeviceToHost));
  NVE_CHECK_(cudaMemcpy(h_out.data(), d_out, 2 * static_cast<size_t>(row_bytes),
                        cudaMemcpyDeviceToHost));

  ASSERT_EQ(h_hitmask & nve::bitmask64_t{0x3}, nve::bitmask64_t{0x3});
  for (int64_t i = 0; i < row_floats; ++i) {
    ASSERT_FLOAT_EQ(h_out[static_cast<size_t>(i)], expected_lo) << "low alias key corrupted at " << i;
    ASSERT_FLOAT_EQ(h_out[static_cast<size_t>(row_floats + i)], expected_hi)
        << "high key mismatch at " << i;
  }
}

}  // namespace

TEST(SetUpdateDataOffset, DstOffsetDoesNotWrapAbove4GiB) {
  const auto res = RunSetUpdateDataAbove4GiB(4096);
  ASSERT_EQ(res.entries.size(), 2u);

  const auto* lo_entry = FindEntryBySet(res.entries, static_cast<uint32_t>(res.lo_set));
  ASSERT_NE(lo_entry, nullptr);
  EXPECT_EQ(lo_entry->way, res.lo_way);
  EXPECT_EQ(lo_entry->tag, res.lo_tag);
  EXPECT_EQ(lo_entry->dst,
            res.cache_base + (res.lo_set * kNumWays + res.lo_way) * res.row_bytes);
  EXPECT_EQ(lo_entry->src, res.values_base);

  const auto* hi_entry = FindEntryBySet(res.entries, static_cast<uint32_t>(res.hi_set));
  ASSERT_NE(hi_entry, nullptr);
  EXPECT_EQ(hi_entry->way, res.hi_way);
  EXPECT_EQ(hi_entry->tag, res.hi_tag);
  const uint64_t hi_byte_offset = (res.hi_set * kNumWays + res.hi_way) * res.row_bytes;
  ASSERT_GT(hi_byte_offset, uint64_t{std::numeric_limits<uint32_t>::max()});
  EXPECT_EQ(hi_entry->dst, res.cache_base + hi_byte_offset);
  EXPECT_EQ(hi_entry->src, res.values_base + res.row_bytes);
}

TEST(SetUpdateDataOffset, SrcStrideDoesNotWrapAbove4GiB) {
  constexpr uint64_t kLargeStride = (uint64_t{1} << 32) + 4096;
  const auto res = RunSetUpdateDataAbove4GiB(kLargeStride);
  ASSERT_EQ(res.entries.size(), 2u);

  const auto* lo_entry = FindEntryBySet(res.entries, static_cast<uint32_t>(res.lo_set));
  ASSERT_NE(lo_entry, nullptr);
  EXPECT_EQ(lo_entry->src, res.values_base);

  const auto* hi_entry = FindEntryBySet(res.entries, static_cast<uint32_t>(res.hi_set));
  ASSERT_NE(hi_entry, nullptr);
  EXPECT_EQ(hi_entry->src, res.values_base + kLargeStride);
}

TEST(GpuTableLargeCacheUpdateTest, UpdateAbove4GiBDoesNotOverwriteLowAliasSlot) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) {
    GTEST_SKIP() << "requires at least one CUDA GPU";
  }
  NVE_CHECK_(cudaSetDevice(0));
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  NVE_CHECK_(cudaMemGetInfo(&free_bytes, &total_bytes));
  constexpr size_t kMinFreeBytes = size_t{7} << 30;
  if (free_bytes < kMinFreeBytes) {
    GTEST_SKIP() << "requires >= 7 GiB free GPU memory, got " << free_bytes;
  }

  constexpr int64_t kRowBytes = 4096;
  constexpr int64_t kRowFloats = kRowBytes / static_cast<int64_t>(sizeof(float));
  // 5 GiB cache at 4 KiB/row yields ~163k sets (> 131072 sets = 4 GiB data boundary).
  constexpr size_t kCacheBytes = size_t{5} << 30;

  nve::GPUTableConfig cfg;
  cfg.device_id = 0;
  cfg.cache_size = kCacheBytes;
  cfg.row_size_in_bytes = kRowBytes;
  cfg.value_dtype = nve::DataType_t::Float32;
  cfg.uvm_table = nullptr;
  cfg.modify_on_gpu = true;
  cfg.max_modify_size = 64;

  auto tb = std::make_shared<nve::GpuTable<int64_t>>(cfg);
  auto ctx = tb->create_execution_context(0, 0, nullptr, nullptr);

  // Set 131082 * 8 * 4096 = 2^32 + 10 * 8 * 4096, so k_hi aliases k_lo under 32-bit math.
  const std::vector<int64_t> h_keys{10, 131072 + 10};
  auto d_keys = AllocDeviceArray<int64_t>(2);
  NVE_CHECK_(cudaMemcpy(d_keys.get(), h_keys.data(), 2 * sizeof(int64_t), cudaMemcpyHostToDevice));

  std::vector<float> h_init(2 * static_cast<size_t>(kRowFloats));
  std::fill(h_init.begin(), h_init.begin() + kRowFloats, 1.0f);
  std::fill(h_init.begin() + kRowFloats, h_init.end(), 2.0f);
  auto d_values = AllocDeviceArray<float>(2 * static_cast<size_t>(kRowFloats));
  NVE_CHECK_(cudaMemcpy(d_values.get(), h_init.data(), 2 * static_cast<size_t>(kRowBytes),
                        cudaMemcpyHostToDevice));

  auto d_out = AllocDeviceArray<float>(2 * static_cast<size_t>(kRowFloats));
  auto d_hitmask = AllocDeviceArray<nve::bitmask64_t>(1);

  {
    auto keys_bw = std::make_shared<nve::BufferWrapper<const void>>(
        ctx, "keys", d_keys.get(), 2 * sizeof(int64_t));
    auto values_bw = std::make_shared<nve::BufferWrapper<const void>>(
        ctx, "values", d_values.get(), 2 * static_cast<size_t>(kRowBytes));
    tb->insert(ctx, 2, std::move(keys_bw), kRowBytes, kRowBytes, std::move(values_bw));
    NVE_CHECK_(cudaDeviceSynchronize());
  }

  ExpectTwoKeysRows(*tb, ctx, d_keys.get(), d_hitmask.get(), d_out.get(), kRowBytes, 1.0f, 2.0f);

  std::vector<float> h_update(static_cast<size_t>(kRowFloats), 3.0f);
  auto d_single_val = AllocDeviceArray<float>(static_cast<size_t>(kRowFloats));
  NVE_CHECK_(cudaMemcpy(d_single_val.get(), h_update.data(), static_cast<size_t>(kRowBytes),
                        cudaMemcpyHostToDevice));

  {
    auto hi_key_bw = std::make_shared<nve::BufferWrapper<const void>>(
        ctx, "hi_key", d_keys.get() + 1, sizeof(int64_t));
    auto update_bw = std::make_shared<nve::BufferWrapper<const void>>(
        ctx, "update_val", d_single_val.get(), static_cast<size_t>(kRowBytes));
    tb->update(ctx, 1, std::move(hi_key_bw), kRowBytes, kRowBytes, std::move(update_bw));
    NVE_CHECK_(cudaDeviceSynchronize());
  }

  ExpectTwoKeysRows(*tb, ctx, d_keys.get(), d_hitmask.get(), d_out.get(), kRowBytes, 1.0f, 3.0f);

  std::vector<float> h_accum(static_cast<size_t>(kRowFloats), 4.0f);
  NVE_CHECK_(cudaMemcpy(d_single_val.get(), h_accum.data(), static_cast<size_t>(kRowBytes),
                        cudaMemcpyHostToDevice));
  {
    auto hi_key_bw = std::make_shared<nve::BufferWrapper<const void>>(
        ctx, "hi_key", d_keys.get() + 1, sizeof(int64_t));
    auto accum_bw = std::make_shared<nve::BufferWrapper<const void>>(
        ctx, "accum_val", d_single_val.get(), static_cast<size_t>(kRowBytes));
    tb->update_accumulate(ctx, 1, std::move(hi_key_bw), kRowBytes, kRowBytes, std::move(accum_bw),
                          nve::DataType_t::Float32);
    NVE_CHECK_(cudaDeviceSynchronize());
  }

  ExpectTwoKeysRows(*tb, ctx, d_keys.get(), d_hitmask.get(), d_out.get(), kRowBytes, 1.0f, 7.0f);
}
