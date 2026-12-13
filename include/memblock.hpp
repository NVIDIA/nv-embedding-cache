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
#include <cuda.h>
#include <cuda_runtime.h>
#include "include/common.hpp"
#include "include/allocator.hpp"
#include "include/nve_types.hpp"
#include <memory>
#include <vector>

namespace nve {

enum class MemBlockType {
    LINEAR,
    NVL,
    MPI,
    MANAGED,
    USER,
    HOST,
};

class MemBlock {
public:
    MemBlock(MemBlockType type) : type_(type) {}
    MemBlockType get_type() const { return type_; }
    virtual void* get_ptr() const = 0;
    // Size in bytes of the memory backing get_ptr().
    virtual size_t get_size_in_bytes() const = 0;
    virtual ~MemBlock() = default;
    uint64_t get_handle() const { return reinterpret_cast<uint64_t>(get_ptr()); }
protected:
    MemBlockType type_;
};

// Bytes needed for num_embeddings rows of row_size elements; throws on overflow.
size_t memblock_size_in_bytes(size_t row_size, size_t num_embeddings, nve::DataType_t dtype);

// Plain allocation on one GPU (device_id >= 0) or in pinned host memory (device_id = -1).
// For a host table with a GPU cache prefer ManagedMemBlock: the CUDA driver handles its
// pages better than a host LinearMemBlock.
class LinearMemBlock : public MemBlock {
public:
    LinearMemBlock(size_t row_size, size_t num_embeddings, nve::DataType_t dtype, int device_id = -1);
    LinearMemBlock(size_t size_to_alloc, int device_id = -1);
    ~LinearMemBlock();
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override { return size_; }
    // Devices this block was allocated on or bound to. Empty means host-only.
    std::vector<int> get_device_ids() const {
        return device_id_ < 0 ? std::vector<int>{} : std::vector<int>{device_id_};
    }

private:
    void* ptr_;
    size_t size_;
    allocator_ptr_t allocator_;
    int device_id_;
};

// Managed memory preferring the host, with access hints for gpu_ids. The preferred
// storage for a host table with a GPU cache (e.g. LinearUVM).
class ManagedMemBlock : public MemBlock {
public:
    ManagedMemBlock(size_t row_size, size_t num_embeddings, nve::DataType_t dtype, const std::vector<int>& gpu_ids);
    ManagedMemBlock(size_t size_to_alloc, const std::vector<int>& gpu_ids);
    ~ManagedMemBlock();
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override { return size_; }
    // Devices this block was set up for (the gpu_ids it was built with). The memory
    // itself lives in host memory and migrates.
    const std::vector<int>& get_device_ids() const { return gpu_ids_; }

private:
    void* ptr_;
    size_t size_;
    std::vector<int> gpu_ids_;
};

class NVLMemBlock : public MemBlock {
public:
    NVLMemBlock(size_t row_size, size_t num_embeddings, nve::DataType_t dtype, const std::vector<int>& gpu_ids);
    NVLMemBlock(size_t size_to_alloc, const std::vector<int>& gpu_ids);
    ~NVLMemBlock();
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override { return total_bytes_; }
    // Devices this block was allocated on (the GPUs it spans).
    const std::vector<int>& get_device_ids() const { return gpu_ids_; }

private:
    CUdeviceptr ptr_;
    std::vector<CUmemGenericAllocationHandle> handles_;
    size_t total_bytes_;
    std::vector<int> gpu_ids_;
};

class CUDADistributedBuffer;
class MPIMemBlock : public MemBlock {
public:
    MPIMemBlock(size_t row_size, size_t num_embeddings, nve::DataType_t dtype, const std::vector<size_t> ranks, const std::vector<int> devices);
    MPIMemBlock(size_t size_to_alloc, const std::vector<size_t> ranks, const std::vector<int> devices);
    ~MPIMemBlock() = default;
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override;

private:
    std::shared_ptr<CUDADistributedBuffer> mpi_buffer_;
};

class DistributedEnv;
class DistMemBlock : public MemBlock {
public:
    DistMemBlock(std::shared_ptr<DistributedEnv> env, size_t row_size, size_t num_embeddings, nve::DataType_t dtype);
    ~DistMemBlock() = default;
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override;

private:
    std::shared_ptr<CUDADistributedBuffer> dist_buffer_;
};


class DistHostMemBlock : public MemBlock {
public:
    DistHostMemBlock(std::shared_ptr<DistributedEnv> env, size_t row_size, size_t num_embeddings, nve::DataType_t dtype);
    ~DistHostMemBlock() = default;
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override;

private:
    std::shared_ptr<CUDADistributedBuffer> dist_buffer_;
};

// Memblock to allow application to provide a raw ptr that's GPU accessible
class UserMemBlock : public MemBlock {
public:
    UserMemBlock(uint64_t ptr, size_t size);
    ~UserMemBlock() = default;
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override { return size_; }

private:
    void* ptr_;
    size_t size_;
};

// Owning host-resident block backed by the default allocator's host_allocate,
// which uses pinned memory when a CUDA driver is present and falls back to a
// plain malloc on a driverless system.
class HostMemBlock : public MemBlock {
public:
    HostMemBlock(size_t row_size, size_t num_embeddings, nve::DataType_t dtype);
    HostMemBlock(size_t size_to_alloc);
    ~HostMemBlock();
    void* get_ptr() const override;
    size_t get_size_in_bytes() const override { return size_; }
    // Always empty: host-only.
    std::vector<int> get_device_ids() const { return {}; }

private:
    void* ptr_;
    size_t size_;
    allocator_ptr_t allocator_;
};
// Helper function returns the gpu_ids to use when reconstructing a memblock of the given type
// at load time. For NVL, spans [def_index, cudaGetDeviceCount()-1] unless
// override is non-empty, in which case override is returned as-is.
// For all other types returns {def_index} (single device).
std::vector<int> resolve_memblock_devices(
    MemBlockType type, int def_index,
    const std::vector<int>& override = {});

}  // namespace nve
