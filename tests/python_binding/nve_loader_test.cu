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

#include <gtest/gtest.h>

#include <vector>

#include <nlohmann/json.hpp>

#include "include/memblock.hpp"
#include "python/pynve/torch_bindings/nve_loader.hpp"

namespace {

using nlohmann::json;

// A "Linear" resource is placed on a GPU by an override, else by "device_ids", else by the
// layer-type guess (exports from 26.07-26.11 have no "device_ids").
TEST(NveLoaderLinearPlacement, OverrideWins) {
    const json host_cfg = {{"type", "Linear"}, {"device_ids", json::array()}};
    EXPECT_TRUE(nve::linear_memblock_on_device(host_cfg, /*has_override=*/true, false));
}

TEST(NveLoaderLinearPlacement, DeviceIdsDecideIgnoringLayerGuess) {
    const json host_cfg = {{"type", "Linear"}, {"device_ids", json::array()}};
    const json dev_cfg = {{"type", "Linear"}, {"device_ids", {3}}};
    // The layer guess must not matter, so a shared block lands in the same place
    // whichever layer reaches it first.
    for (bool guess : {false, true}) {
        EXPECT_FALSE(nve::linear_memblock_on_device(host_cfg, false, guess));
        EXPECT_TRUE(nve::linear_memblock_on_device(dev_cfg, false, guess));
    }
}

TEST(NveLoaderLinearPlacement, MissingDeviceIdsKeepsLayerGuess) {
    const json old_cfg = {{"type", "Linear"}};
    EXPECT_FALSE(nve::linear_memblock_on_device(old_cfg, false, false));
    EXPECT_TRUE(nve::linear_memblock_on_device(old_cfg, false, true));
}

TEST(MemBlockDeviceIds, PerType) {
    int num_devices = 0;
    if (cudaGetDeviceCount(&num_devices) != cudaSuccess || num_devices == 0) {
        cudaGetLastError();
        GTEST_SKIP() << "CUDA device unavailable";
    }
    const auto f32 = nve::DataType_t::Float32;
    EXPECT_TRUE(nve::LinearMemBlock(8, 16, f32).get_device_ids().empty());
    EXPECT_EQ(nve::LinearMemBlock(8, 16, f32, 0).get_device_ids(), std::vector<int>{0});
    EXPECT_TRUE(nve::HostMemBlock(8, 16, f32).get_device_ids().empty());
    EXPECT_EQ(nve::ManagedMemBlock(8, 16, f32, {0}).get_device_ids(), std::vector<int>{0});
    EXPECT_TRUE(nve::ManagedMemBlock(8, 16, f32, {}).get_device_ids().empty());
    EXPECT_EQ(nve::NVLMemBlock(8, 16, f32, {0}).get_device_ids(), std::vector<int>{0});
}

}  // namespace
