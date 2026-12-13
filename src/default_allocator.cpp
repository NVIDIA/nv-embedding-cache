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

#include <cuda_support.hpp>
#include <bit_ops.hpp>
#include "include/default_allocator.hpp"
#include "cuda_ops/cuda_common.h"
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <sstream>
#include <fstream>

// Define debug print macro before CUDA error macro
#ifdef DEBUG_DEFAULT_ALLOCATOR
#include <cstdio>
  #define ALLOC_DEBUG_PRINT(...) printf(__VA_ARGS__)
#else
  #define ALLOC_DEBUG_PRINT(...)
#endif

#ifdef RETURN_IF_CUDA_ERROR_
#error RETURN_IF_CUDA_ERROR_ was already defined.
#endif
#define RETURN_IF_CUDA_ERROR_(_expr_)   \
do {                                    \
  auto res = _expr_;                    \
  if (res != cudaSuccess) {             \
    return res;                         \
  }                                     \
} while (false)

namespace nve {

allocator_ptr_t GetDefaultAllocator() {
  // Function-local static initialization is thread-safe (C++11): make_shared runs
  // exactly once even under concurrent first calls (and throws, never returns null,
  // on allocation failure).
  static const allocator_ptr_t global_default_allocator =
    std::make_shared<DefaultAllocator>(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD);
  return global_default_allocator;
}

size_t get_largest_hugepage_bits(size_t alloc_size) noexcept {
  const std::filesystem::path hugepage_dir{"/sys/devices/system/node/node0/hugepages"};

  size_t largest_bits = 0;

  // Called from the noexcept allocator: a missing sysfs directory (common in containers), an
  // iteration error or a parse failure simply means "no huge pages available".
  try {
    std::error_code ec;
    std::filesystem::directory_iterator dir{hugepage_dir, ec};
    if (ec) {
      return 0;
    }
    for (auto const& entry : dir) {
      std::string path_str(entry.path().c_str());

      // Get page size in kB
      std::string start_token("-");
      std::string end_token("kB");
      auto start = path_str.find(start_token);
      auto end = path_str.find(end_token);
      if ((start == std::string::npos) || (end == std::string::npos)) {
        continue;
      }
      start += start_token.size(); // advance start to remove the start token
      size_t page_size_kb = 0;
      std::istringstream(path_str.substr(start, end - start)) >> page_size_kb;
      if (popcount(page_size_kb) != 1) {
        continue; // not a page size we can express as a MAP_HUGE_* shift
      }
      const size_t page_size = page_size_kb << 10;

      // Check free pages
      size_t needed_hugepages = ceil_div(alloc_size, page_size);
      size_t free_hugepages = 0;
      std::ifstream free_hugepages_stream(std::move(path_str) + "/free_hugepages");
      if (free_hugepages_stream.is_open()) {
        free_hugepages_stream >> free_hugepages;
      }

      if (free_hugepages >= needed_hugepages) {
        auto page_size_bits = countr_zero(page_size);// convert from 1024kB to 20 etc.
        largest_bits = std::max(largest_bits, static_cast<size_t>(page_size_bits));
      }
    }
  } catch (...) {
    return 0;
  }
  return largest_bits;
}

namespace {

constexpr size_t kThpSize = size_t(1) << 21;  // 2 MB transparent huge page

// sz rounded up to a multiple of align, with room for slack more bytes on top; false if that overflows.
bool padded_size(size_t sz, size_t align, size_t slack, size_t& rounded) noexcept {
  if (sz > std::numeric_limits<size_t>::max() - (align - 1) - slack) {
    return false;
  }
  rounded = round_up(sz, align);
  return true;
}

// Anonymous private mapping, nullptr on failure.
void* map_anonymous(size_t bytes, int extra_flags) noexcept {
  void* mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | extra_flags, -1, 0);
  return (mapped == MAP_FAILED) ? nullptr : mapped;
}

// Mapping backed by reserved huge pages of size 1 << hugepage_bits; bytes must be a multiple of that size.
void* map_hugetlb(size_t bytes, size_t hugepage_bits) noexcept {
  return map_anonymous(bytes, MAP_HUGETLB | (static_cast<int>(hugepage_bits) << MAP_HUGE_SHIFT));
}

// 2 MB-aligned mapping (bytes a non-zero multiple of 2 MB) with transparent huge pages requested, so
// random row accesses don't pay a page walk per 4 KB page. Over-maps by 2 MB and trims to the alignment.
void* map_thp(size_t bytes) noexcept {
  if (bytes == 0 || bytes % kThpSize != 0 || bytes > std::numeric_limits<size_t>::max() - kThpSize) {
    return nullptr;
  }
  auto* raw = static_cast<uint8_t*>(map_anonymous(bytes + kThpSize, 0));
  if (raw == nullptr) {
    return nullptr;
  }
  const auto raw_addr = reinterpret_cast<uintptr_t>(raw);
  auto* aligned = reinterpret_cast<uint8_t*>(round_up<uintptr_t>(raw_addr, kThpSize));
  const size_t head = static_cast<size_t>(aligned - raw);
  if (head > 0) {
    munmap(raw, head);
  }
  munmap(aligned + bytes, kThpSize - head);  // head < kThpSize, so the tail is never empty
  // Best effort: with THP disabled the mapping still works on 4 KB pages.
  if (madvise(aligned, bytes, MADV_HUGEPAGE) != 0) {
    NVE_LOG_INFO_("madvise(MADV_HUGEPAGE) failed, host allocation uses 4 KB pages");
  }
  return aligned;
}

}  // namespace

DefaultAllocator::DefaultAllocator(size_t host_alloc_threshold_bytes) : host_alloc_threshold_(host_alloc_threshold_bytes) {}

DefaultAllocator::~DefaultAllocator() {
  // Report (don't free) mappings the app never released: freeing could turn a leak into a
  // use-after-free. The global logger is never destroyed, so logging here is safe even at exit.
  if (host_mmap_allocations_.empty()) {
    return;
  }
  try {
    size_t leaked_bytes = 0;
    for (const auto& [ptr, bytes] : host_mmap_allocations_) {
      leaked_bytes += bytes;
    }
    NVE_LOG_WARNING_("DefaultAllocator destroyed with ", host_mmap_allocations_.size(),
                     " unfreed host mapping(s), ", leaked_bytes, " bytes");
  } catch (...) {
    // Destructors must not throw; drop the report if formatting/logging fails.
  }
}

cudaError_t DefaultAllocator::driverless_host_allocate(void** ptr, size_t sz) noexcept {
  *ptr = nullptr;
  if (sz == 0 || sz < host_alloc_threshold_) {
    *ptr = std::malloc(sz);  // malloc(0) may return nullptr, which host_free accepts
    return (*ptr == nullptr && sz > 0) ? cudaErrorMemoryAllocation : cudaSuccess;
  }
  // Large buffers (embedding tables) get huge pages: reserved ones when available, else THP.
  const size_t hugepage_bits = hugepage_bits_for(sz);
  size_t total_bytes = 0;
  void* mapped = nullptr;
  if (hugepage_bits > 0 && padded_size(sz, size_t(1) << hugepage_bits, 0, total_bytes)) {
    mapped = map_hugetlb(total_bytes, hugepage_bits);
  }
  // map_thp over-maps by one huge page to align the mapping.
  if (mapped == nullptr && padded_size(sz, kThpSize, kThpSize, total_bytes)) {
    mapped = map_thp(total_bytes);
  }
  if (mapped == nullptr) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  {
    std::lock_guard lock(mutex_);
    host_mmap_allocations_[mapped] = total_bytes;
  }
  *ptr = mapped;
  ALLOC_DEBUG_PRINT("[%s] Driverless mmap allocation: ptr=%p, requested=%ld, allocated=%ld\n", __FUNCTION__, *ptr, sz, total_bytes);
  return cudaSuccess;
}

cudaError_t DefaultAllocator::device_allocate(void** ptr, size_t sz, int device_id) noexcept {
  // Figure out if we need to change current device
  int curr_device;
  RETURN_IF_CUDA_ERROR_(cudaGetDevice(&curr_device));
  const bool swap_device = (device_id >= 0) && (device_id != curr_device);
  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(device_id));
  }

  // coverity[error_interface]
  auto res = cudaMalloc(ptr,sz); // not returning on error before changing back to original device
  // Error will be returned to caller, therefore the coverity error is disabled as intentional

  // Swap back to original device
  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(curr_device));
  }
  ALLOC_DEBUG_PRINT("[%s] ptr=%p, sz=%ld, device=%d\n", __FUNCTION__, *ptr, sz, device_id);
  return res;
}

cudaError_t DefaultAllocator::device_free(void* ptr, int device_id) noexcept {
  ALLOC_DEBUG_PRINT("[%s] ptr=%p, device=%d\n", __FUNCTION__, ptr, device_id);
  int curr_device;
  RETURN_IF_CUDA_ERROR_(cudaGetDevice(&curr_device));
  const bool swap_device = (device_id >= 0) && (device_id != curr_device);
  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(device_id));
  }

  // coverity[error_interface]
  auto res = cudaFree(ptr); // not returning on error before changing back to original device
  // Error will be returned to caller, therefore the coverity error is disabled as intentional

  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(curr_device));
  }
  return res;
}

cudaError_t DefaultAllocator::device_allocate_async(void** ptr, size_t sz, cudaStream_t stream, int device_id) noexcept {
  // Figure out if we need to change current device
  int curr_device;
  RETURN_IF_CUDA_ERROR_(cudaGetDevice(&curr_device));
  const bool swap_device = (device_id >= 0) && (device_id != curr_device);

  // Get memory pool if available
  cudaMemPool_t mem_pool;
  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(device_id));
    mem_pool = get_mem_pool(device_id);
  } else {
    mem_pool = get_mem_pool(curr_device);
  }

  // Allocate
  // coverity[error_interface]
  cudaError_t res = mem_pool ? cudaMallocFromPoolAsync(ptr, sz, mem_pool, stream) : cudaMalloc(ptr,sz);
  // not returning on error before changing back to original device
  // Error will be returned to caller, therefore the coverity error is disabled as intentional

  // Swap back to original device
  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(curr_device));
  }
  ALLOC_DEBUG_PRINT("[%s] ptr=%p, sz=%ld, stream=%p, device=%d\n", __FUNCTION__, *ptr, sz, stream, device_id);
  return res;
}

cudaError_t DefaultAllocator::device_free_async(void* ptr, cudaStream_t stream, int device_id) noexcept {
  ALLOC_DEBUG_PRINT("[%s] ptr=%p, stream=%p, device=%d\n", __FUNCTION__, ptr, stream, device_id);
  int curr_device;
  RETURN_IF_CUDA_ERROR_(cudaGetDevice(&curr_device));
  const bool swap_device = (device_id >= 0) && (device_id != curr_device);
  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(device_id));
  }

  // coverity[error_interface]
  auto res = cudaFreeAsync(ptr, stream); // not returning on error before changing back to original device
  // Error will be returned to caller, therefore the coverity error is disabled as intentional

  if (swap_device) {
    RETURN_IF_CUDA_ERROR_(cudaSetDevice(curr_device));
  }
  return res;
}

cudaError_t DefaultAllocator::host_allocate(void** ptr, size_t sz) noexcept {
  if (!driver_available()) {
    return driverless_host_allocate(ptr, sz);
  }
  size_t hugepage_bits = 0;
  if (sz >= host_alloc_threshold_) {
    hugepage_bits = hugepage_bits_for(sz);
    if (hugepage_bits == 0) {
      NVE_LOG_WARNING_("Not enough huge pages available to allocate, performance will be impacted.");
    }
  }
  if (hugepage_bits > 0) {
    // Allocate huge pages
    size_t totalBytes = 0;
    void* mapped = padded_size(sz, size_t(1) << hugepage_bits, 0, totalBytes) ? map_hugetlb(totalBytes, hugepage_bits)
                                                                               : nullptr;
    if (mapped != nullptr) {
      if (cudaHostRegister(mapped, totalBytes, cudaHostRegisterDefault) == cudaSuccess) {
        {
          std::lock_guard lock(mutex_);
          host_mmap_allocations_[mapped] = totalBytes;
        }
        *ptr = mapped;
        ALLOC_DEBUG_PRINT("[%s] Huge pages allocation: ptr=%p, requested=%ld, allocated=%ld\n", __FUNCTION__, *ptr, sz, totalBytes);
        return cudaSuccess;
      }
      // Don't leak the mapping, and clear the error so later cudaGetLastError checks don't see it.
      munmap(mapped, totalBytes);
      (void)cudaGetLastError();
    }
    // free_hugepages also counts pages other processes reserved but haven't faulted in yet, so the
    // mapping can fail even though the probe found enough pages.
    NVE_LOG_WARNING_("Huge pages allocation failed, falling back to pinned memory; performance will be impacted.");
  }
  // Allocate using cudaMallocHost
  auto res = cudaMallocHost(ptr, sz);
  ALLOC_DEBUG_PRINT("[%s] cudaMallocHost allocation: ptr=%p, sz=%ld\n", __FUNCTION__, *ptr, sz);
  return res;
}

size_t DefaultAllocator::untrack_mapping(void* ptr) noexcept {
  std::lock_guard lock(mutex_);
  auto ptr_alloc_data = host_mmap_allocations_.find(ptr);
  if (ptr_alloc_data == host_mmap_allocations_.end()) {
    return 0;
  }
  const size_t mapped_bytes = ptr_alloc_data->second;
  host_mmap_allocations_.erase(ptr_alloc_data);
  return mapped_bytes;
}

cudaError_t DefaultAllocator::host_free(void* ptr) noexcept {
  // Look up (and forget) the mapping under the lock; the CUDA/munmap calls run outside it.
  const size_t mapped_bytes = untrack_mapping(ptr);
  // Mirror host_allocate: on a driverless system the buffer is an unregistered mapping or came from malloc.
  if (!driver_available()) {
    if (mapped_bytes == 0) {
      std::free(ptr);
      return cudaSuccess;
    }
    return (munmap(ptr, mapped_bytes) == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  if (mapped_bytes > 0) {
    // Unmap even if unregistering failed: the bookkeeping entry is already gone, so skipping
    // munmap would leak the mapping with no way for the caller to recover it.
    const cudaError_t unregister_res = cudaHostUnregister(ptr);
    const bool unmap_failed = (munmap(ptr, mapped_bytes) != 0);
    if (unregister_res != cudaSuccess) {
      return unregister_res;
    }
    if (unmap_failed) {
      ALLOC_DEBUG_PRINT("[%s] Failed to free: ptr=%p, sz=%ld\n", __FUNCTION__, ptr, mapped_bytes);
      return cudaErrorInvalidValue;
    }
    ALLOC_DEBUG_PRINT("[%s] ptr=%p\n", __FUNCTION__, ptr);
    return cudaSuccess;
  }
  else {
    ALLOC_DEBUG_PRINT("[%s] ptr=%p\n", __FUNCTION__, ptr);
    return cudaFreeHost(ptr);
  }
}

cudaMemPool_t DefaultAllocator::get_mem_pool(int device) noexcept {
  std::lock_guard lock(mutex_);
  if (mem_pools_.find(device) == mem_pools_.end()) {
    mem_pools_[device] = nullptr;
    int mem_pool_supported;
    if (cudaDeviceGetAttribute(&mem_pool_supported, cudaDevAttrMemoryPoolsSupported, device)) {
      // Silently defaulting to no mem pool
      mem_pool_supported = 0;
    }
    if (mem_pool_supported) {
      cudaMemPool_t mem_pool;
      size_t free, total;
      if ( ((cudaDeviceGetDefaultMemPool(&mem_pool, device)) == cudaSuccess) &&
         ((cudaMemGetInfo(&free, &total)) == cudaSuccess) ) {
        uint64_t threshold = total;
        if (cudaMemPoolSetAttribute(mem_pool, cudaMemPoolAttrReleaseThreshold, &threshold) == cudaSuccess) {
        mem_pools_[device] = mem_pool;
        }
      }
      // Implciti else - silently defaulting to no mem pool
    }
  }
  return mem_pools_.at(device);
}

#undef RETURN_IF_CUDA_ERROR_
#undef ALLOC_DEBUG_PRINT

}  // namespace nve
