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

file(GLOB SOURCE_FILES
     *.h
     *.hpp
     *.cpp
     *.cu
     *.cuh
)

add_executable(gpu_table_test ${SOURCE_FILES})
include_directories(${PROJECT_SOURCE_DIR}/googletest/googletest/include)
target_link_libraries(gpu_table_test PUBLIC gtest_main)
target_link_libraries(gpu_table_test PUBLIC nve-common)
target_link_libraries(gpu_table_test PUBLIC CUDA::cuda_driver CUDA::cudart)
if (NVE_DRIVERLESS_BUILD)
  # Lets tests skip cases that need driver-API features (e.g. NVLMemBlock).
  target_compile_definitions(gpu_table_test PRIVATE NVE_DRIVERLESS_BUILD)
endif()
