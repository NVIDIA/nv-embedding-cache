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

#include <cuda_runtime_api.h>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <nve_types.hpp>
#include <unordered_map>
#include <sys/mman.h>
#include <common.hpp>
#include <allocator.hpp>

namespace nve {

/**
 * Get largest available huge page bits for a given size. This value is needed when calling mmap()
 * @param alloc_size Size of the allocation needed in bytes
 * @returns Number of bits in the huge page enum or 0 if there aren't enough huge pages.
 *          E.g. if there are enough 2MB pages for the desired size the return value will be 21 (1<<21 is 2MB for the page size)
 * @note Never throws: a missing or unreadable sysfs hugepage directory also yields 0.
 */
size_t get_largest_hugepage_bits(size_t alloc_size) noexcept;

/**
 * Default allocator for large memory allocation.
 */
allocator_ptr_t GetDefaultAllocator();

class DefaultAllocator : public Allocator {
public:
  static constexpr size_t DEFAULT_HOST_ALLOC_THRESHOLD = 1ULL << 30; // 1GB

  DefaultAllocator(size_t host_alloc_threshold_bytes);
  virtual ~DefaultAllocator() override;
  virtual cudaError_t device_allocate(void** ptr, size_t sz, int device_id = -1) noexcept override;
  virtual cudaError_t device_free(void* ptr, int device_id = -1) noexcept override;
  virtual cudaError_t device_allocate_async(void** ptr, size_t sz, cudaStream_t stream, int device_id = -1) noexcept override;
  virtual cudaError_t device_free_async(void* ptr, cudaStream_t stream, int device_id = -1) noexcept override;
  virtual cudaError_t host_allocate(void** ptr, size_t sz) noexcept override;
  virtual cudaError_t host_free(void* ptr) noexcept override;

protected:
  // Huge page size (as bits) to back a host allocation of sz bytes, 0 for none. Virtual so tests
  // can force a page size the system can't provide.
  virtual size_t hugepage_bits_for(size_t sz) const noexcept { return get_largest_hugepage_bits(sz); }

private:
  // The default allocator is a process-wide singleton shared by every context, so the bookkeeping
  // maps below are guarded.
  std::mutex mutex_;
  std::unordered_map<int,cudaMemPool_t> mem_pools_;
  cudaMemPool_t get_mem_pool(int device) noexcept;
  // No CUDA driver: malloc below the threshold, else an unregistered huge page mapping.
  cudaError_t driverless_host_allocate(void** ptr, size_t sz) noexcept;
  // Forget a host_mmap_allocations_ entry; returns its size, 0 if ptr is not a tracked mapping.
  size_t untrack_mapping(void* ptr) noexcept;
  const size_t host_alloc_threshold_;
  std::unordered_map<void*, size_t> host_mmap_allocations_;  // mmap'd host buffers and their sizes
};

}  // namespace nve
