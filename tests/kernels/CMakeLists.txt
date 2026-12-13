# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The GPU kernel tests are split across one .cu per kernel family (shared fixtures live in
# kernel_test_common.cuh) so they compile in parallel instead of as one monolithic TU.
add_executable(kernel_unit_tests
    find_and_combine_lookup_tests.cu
    quant_lookup_tests.cu
    pooling_backprop_tests.cu
    find_and_dequant_tests.cu
    misc_kernel_tests.cu
    deduper_tests.cu
    gather_keys_data_ptrs_tests.cu
    scatter_tests.cu
    update_accumulate_tests.cu
    gpu_insert_tests.cu
    rebase_offsets_tests.cu
    check_offsets_tests.cu
    cpu_kernel_unit_tests.cpp
    cpu_pooling_unit_tests.cpp
    ../embedding_layer/emb_layer_utils.cpp)

include_directories(${PROJECT_SOURCE_DIR})
include_directories(${PROJECT_SOURCE_DIR}/include/ecache)
include_directories(${PROJECT_SOURCE_DIR}/samples/common)
include_directories(${PROJECT_SOURCE_DIR}/tests/embedding_layer)

target_link_libraries(kernel_unit_tests PUBLIC gtest_main nve-common)
