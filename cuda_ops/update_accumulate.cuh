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
#include <stdint.h>
#include <cuda_runtime.h>
#include "kernels_common.cuh"
#include "cuda_ops/cuda_common.h"
#include "include/key_utils.hpp"

namespace nve {

template<uint32_t SubwarpWidth, typename KeyType, typename DataType>
__global__ void UpdateTableKernel
    (const int8_t* __restrict__ src,
    const KeyType* __restrict__ indices,
    int8_t* __restrict__ embedding_table,
    const uint32_t embed_width_in_bytes,
    const uint32_t embed_src_stride_in_bytes,
    const uint32_t embed_dst_stride_in_bytes,
    const int32_t num_indices,
    const uint64_t num_rows)
{
    const int id = blockIdx.x * blockDim.y + threadIdx.y;

    if (id >= num_indices) {
      return;
    }

    KeyType key = indices[id];

    // Silently ignore keys that fall outside the table
    if (!key_in_range(key, num_rows)) {
      return;
    }

    const DataType* embed_src = reinterpret_cast<const DataType*>(src + static_cast<uint64_t>(id) * embed_src_stride_in_bytes);
    DataType* embed_dst = reinterpret_cast<DataType*>(embedding_table + static_cast<uint64_t>(key) * embed_dst_stride_in_bytes);

    auto num_elements = embed_width_in_bytes / sizeof(DataType);

    for (int el = threadIdx.x; el < num_elements; el += SubwarpWidth) {
      embed_dst[el] = embed_src[el];
    }
}

template<uint32_t SubwarpWidth, typename KeyType, typename DataType>
__global__ void UpdateAccumulateTableKernel(
      const DataType* __restrict__ src,
      const KeyType* __restrict__ indices,
      DataType* __restrict__ embedding_table,
      const uint32_t embed_width,
      const uint32_t embed_src_stride,
      const uint32_t embed_dst_stride,
      const int32_t num_indices,
      const uint64_t num_rows)
{
    const int id = blockIdx.x * blockDim.y + threadIdx.y;

    if (id >= num_indices) {
      return;
    }

    KeyType key = indices[id];

    // Silently ignore keys that fall outside the table
    if (!key_in_range(key, num_rows)) {
      return;
    }

    const DataType* embed_src = src + static_cast<uint64_t>(id) * embed_src_stride;
    DataType* embed_dst = embedding_table + static_cast<uint64_t>(key) * embed_dst_stride;

    for (int el = threadIdx.x; el < embed_width; el += SubwarpWidth) {
      atomicAdd(embed_dst + el, embed_src[el]);
    }
}

template<uint32_t SubwarpWidth, typename KeyType, typename DataType>
void CallUpdateKernelVecTypeSubwarp(
                              const int8_t* __restrict__ src,
                              const KeyType* __restrict__ indices,
                              int8_t* __restrict__ embedding_table,
                              const uint32_t embed_width_in_bytes,
                              const uint32_t embed_src_stride_in_bytes,
                              const uint32_t embed_dst_stride_in_bytes,
                              const int32_t num_indices,
                              const uint64_t num_rows,
                              const cudaStream_t stream = 0)
{
    uint32_t indices_per_warp = 32 / SubwarpWidth;
    dim3 grid_size (ceil_div(static_cast<uint32_t>(num_indices), indices_per_warp), 1);
    dim3 block_size (SubwarpWidth, indices_per_warp);
    UpdateTableKernel<SubwarpWidth, KeyType, DataType><<<grid_size, block_size, 0, stream>>>(
        src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows);
    NVE_CHECK_(cudaGetLastError()); // Check kernel launch didn't generate an error
}

template<typename KeyType, typename DataType>
void CallUpdatKernelVecType(const int8_t* __restrict__ src,
                            const KeyType* __restrict__ indices,
                            int8_t* __restrict__ embedding_table,
                            const uint32_t embed_width_in_bytes,
                            const uint32_t embed_src_stride_in_bytes,
                            const uint32_t embed_dst_stride_in_bytes,
                            const int32_t num_indices,
                            const uint64_t num_rows,
                            const cudaStream_t stream = 0)
{
    uint32_t subgroupWidth = std::min(nextPow2(embed_width_in_bytes / sizeof(DataType)), 32u);
    switch (subgroupWidth)
    {
    case 32:
        CallUpdateKernelVecTypeSubwarp<32, KeyType, DataType>(src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
        break;
    case 16:
        CallUpdateKernelVecTypeSubwarp<16, KeyType, DataType>(src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
        break;
    case 8:
        CallUpdateKernelVecTypeSubwarp<8, KeyType, DataType>(src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
        break;
    case 4:
        CallUpdateKernelVecTypeSubwarp<4, KeyType, DataType>(src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
        break;
    case 2:
        CallUpdateKernelVecTypeSubwarp<2, KeyType, DataType>(src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
        break;
    case 1:
        CallUpdateKernelVecTypeSubwarp<1, KeyType, DataType>(src, indices, embedding_table, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
        break;
    default:
        NVE_THROW_("Unsupported kernel dimensions ", subgroupWidth);
    }
}

// Writes src rows into embedding_table[key]. num_rows is the row count of embedding_table:
// keys outside [0, num_rows) are ignored.
template<typename KeyType>
void UpdateTable(const void* src,
                 const KeyType* indices,
                 void* embedding_table,
                 const uint32_t embed_width_in_bytes,
                 const uint32_t embed_src_stride_in_bytes,
                 const uint32_t embed_dst_stride_in_bytes,
                 const int32_t num_indices,
                 const uint64_t num_rows,
                 const cudaStream_t stream)
{
    const auto* src_bytes = reinterpret_cast<const int8_t*>(src);
    auto* table_bytes = reinterpret_cast<int8_t*>(embedding_table);
    switch (row_copy_alignment(embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes)) {
    case 16:
      CallUpdatKernelVecType<KeyType, typename VecWidthHelper<float>::Vec4>(src_bytes, indices, table_bytes, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
      break;
    case 8:
      CallUpdatKernelVecType<KeyType, typename VecWidthHelper<float>::Vec2>(src_bytes, indices, table_bytes, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
      break;
    case 4:
      CallUpdatKernelVecType<KeyType, float>(src_bytes, indices, table_bytes, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
      break;
    case 2:
      CallUpdatKernelVecType<KeyType, __half>(src_bytes, indices, table_bytes, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
      break;
    default:
      CallUpdatKernelVecType<KeyType, int8_t>(src_bytes, indices, table_bytes, embed_width_in_bytes, embed_src_stride_in_bytes, embed_dst_stride_in_bytes, num_indices, num_rows, stream);
      break;
    }
}

template<uint32_t SubwarpWidth, typename KeyType, typename DataType>
void CallUpdateAccumulateKernelSubwarp(
                              const DataType* __restrict__ src,
                              const KeyType* __restrict__ indices,
                              DataType* __restrict__ embedding_table,
                              const uint32_t embed_width,
                              const uint32_t embed_src_stride,
                              const uint32_t embed_dst_stride,
                              const int32_t num_indices,
                              const uint64_t num_rows,
                              const cudaStream_t stream = 0)
{
    uint32_t indices_per_warp = 32 / SubwarpWidth;
    dim3 grid_size (ceil_div(static_cast<uint32_t>(num_indices), indices_per_warp), 1);
    dim3 block_size (SubwarpWidth, indices_per_warp);
    UpdateAccumulateTableKernel<SubwarpWidth, KeyType, DataType><<<grid_size, block_size, 0, stream>>>(
        src, indices, embedding_table, embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows);
    NVE_CHECK_(cudaGetLastError()); // Check kernel launch didn't generate an error
}

// Accumulates src rows into embedding_table[key]. num_rows is the row count of embedding_table:
// keys outside [0, num_rows) are ignored.
template<typename KeyType, typename DataType>
void UpdateAccumulateTable(const DataType* src,
                           const KeyType* indices,
                           DataType* embedding_table,
                           const uint32_t embed_width,
                           const uint32_t embed_src_stride,
                           const uint32_t embed_dst_stride,
                           const int32_t num_indices,
                           const uint64_t num_rows,
                           const cudaStream_t stream)
{
    uint32_t subgroupWidth = std::min(nextPow2(embed_width), 32u);
    switch (subgroupWidth)
    {
      case 32:
          CallUpdateAccumulateKernelSubwarp<32, KeyType, DataType>(
              src, indices, embedding_table,
              embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows, stream);
          break;
      case 16:
          CallUpdateAccumulateKernelSubwarp<16, KeyType, DataType>(
              src, indices, embedding_table,
              embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows, stream);
          break;
      case 8:
          CallUpdateAccumulateKernelSubwarp<8, KeyType, DataType>(
              src, indices, embedding_table,
              embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows, stream);
          break;
      case 4:
          CallUpdateAccumulateKernelSubwarp<4, KeyType, DataType>(
              src, indices, embedding_table,
              embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows, stream);
          break;
      case 2:
          CallUpdateAccumulateKernelSubwarp<2, KeyType, DataType>(
              src, indices, embedding_table,
              embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows, stream);
          break;
      case 1:
          CallUpdateAccumulateKernelSubwarp<1, KeyType, DataType>(
              src, indices, embedding_table,
              embed_width, embed_src_stride, embed_dst_stride, num_indices, num_rows, stream);
          break;
      default:
          NVE_THROW_("Unsupported kernel dimensions ", subgroupWidth);
    }
}

}  // namespace nve
