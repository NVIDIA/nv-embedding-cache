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
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_support.hpp>

// helper class to store and recover device when use multi gpu
// this class assumes single context and always restore to the default context
class ScopedDevice
{
public:
    ScopedDevice(int device_id) : device_id_(device_id), curr_device_(0), swap_device_(false)
    {
        // device_id < 0 is the host-only sentinel — do not touch the CUDA runtime.
        if (device_id_ < 0) {
            return;
        }
        // Destructor chains construct ScopedDevice at process exit; once the CUDA
        // runtime is unloading there is no device state left to save or restore.
        const cudaError_t res = cudaGetDevice(&curr_device_);
        if (nve::cuda_runtime_unloading(res, "device switch")) {
            return;
        }
        NVE_CHECK_(res, "cudaGetDevice failed");
        swap_device_ = curr_device_ != device_id_;
        if (swap_device_) {
            NVE_CHECK_(cudaSetDevice(device_id_));
        }

    }
    ~ScopedDevice()
    {
        if (swap_device_) {
            const cudaError_t res = cudaSetDevice(curr_device_);
            if (nve::cuda_runtime_unloading(res, "device restore")) {
                return;
            }
            NVE_CHECK_(res, "cudaSetDevice failed");
        }
    }
private:
    int device_id_;
    int curr_device_;
    bool swap_device_;
};

// Widest vector access (16, 8, 4, 2 or 1 bytes) dividing the row width and both strides, so copying
// rows that start at multiples of the strides never makes a misaligned access.
inline uint32_t row_copy_alignment(uint64_t width, uint64_t src_stride, uint64_t dst_stride)
{
    const uint64_t bits = width | src_stride | dst_stride;
    for (uint32_t alignment = 16; alignment > 1; alignment /= 2) {
        if (bits % alignment == 0) {
            return alignment;
        }
    }
    return 1;
}

// True iff a usable CUDA driver and at least one device are present in this process.
// Code paths that may run without a GPU/driver (e.g. host-only inference) use this to gate CUDA calls.
inline bool driver_available()
{
    static const bool available = []() {
        int device_count = 0;
        const bool ok = (cudaGetDeviceCount(&device_count) == cudaSuccess) && (device_count > 0);
        cudaGetLastError();  // clear the sticky error from a failed probe
        return ok;
    }();
    return available;
}
