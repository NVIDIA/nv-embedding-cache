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

#include <nve_c_api.h>

#include <embedding_layer.hpp>
#include <gpu_table.hpp>
#include <host_table.hpp>
#include <insert_heuristic.hpp>
#include <plugin/external_plugin_table.hpp>
#include <thread_pool.hpp>
#include <allocator.hpp>
#include <cuda_support.hpp>
#ifndef NVE_DRIVERLESS_BUILD
#include <cuda_driver_support.hpp>
#endif

#include <memory>
#include <string>

/* ============================================================================
 * Thread-local error state
 * ============================================================================ */

nve_status_t nve_set_error(nve_status_t status, const char* message) noexcept;
nve_status_t nve_set_error(nve_status_t status, const std::string& message) noexcept;

/* ============================================================================
 * Exception-catching macros
 * ============================================================================ */

#define NVE_C_TRY try {

/* Maps the exception being handled to a status and writes its message into the fixed buffer
 * (truncated, never allocates); call it only from a catch block. Shared by NVE_C_CATCH and the
 * external-plugin NVE services so both report the same category. */
nve_status_t nve_status_from_exception(char* message, size_t message_size) noexcept;

#define NVE_C_CATCH                                                 \
  }                                                                 \
  catch (...) {                                                     \
    char nve_c_message[1024];                                       \
    const nve_status_t nve_c_status =                               \
        nve_status_from_exception(nve_c_message, sizeof(nve_c_message)); \
    return nve_set_error(nve_c_status, nve_c_message);              \
  }

/* ============================================================================
 * Handle struct definitions (opaque to consumers)
 * ============================================================================ */

struct nve_context_s {
  nve::context_ptr_t ptr;
};

struct nve_table_s {
  nve::table_ptr_t ptr;
  nve_key_type_t key_type;
};

struct nve_layer_s {
  std::shared_ptr<nve::EmbeddingLayerBase> ptr;
  nve_key_type_t key_type;
};

struct nve_thread_pool_s {
  nve::thread_pool_ptr_t ptr;
};

struct nve_allocator_s {
  nve::allocator_ptr_t ptr;
};

struct nve_heuristic_s {
  std::shared_ptr<nve::InsertHeuristic> ptr;
};

struct nve_table_factory_s {
  nve::table_factory_ptr_t ptr;
};

/* ============================================================================
 * Enum conversion helpers
 * ============================================================================ */

/* Thin wrapper over nve::convert_external_dtype (plugin/external_plugin_table.hpp),
 * the mapping shared with the external-plugin adapter: out-of-range values
 * become Unknown instead of throwing. */
nve::DataType_t convert_dtype(nve_data_type_t dt);
nve::SparseType_t convert_sparse_type(nve_sparse_type_t st);
nve::PoolingType_t convert_pooling_type(nve_pooling_type_t pt);
nve::Partitioner_t convert_partitioner(nve_partitioner_t p);
nve::OverflowHandler_t convert_overflow_handler(nve_overflow_handler_t oh);

/* ============================================================================
 * Handle unwrapping helpers
 * ============================================================================ */

inline nve::allocator_ptr_t unwrap_allocator(nve_allocator_t a) {
  return a ? a->ptr : nve::allocator_ptr_t{};
}

inline nve::thread_pool_ptr_t unwrap_thread_pool(nve_thread_pool_t tp) {
  return tp ? tp->ptr : nve::thread_pool_ptr_t{};
}

inline std::shared_ptr<nve::InsertHeuristic> unwrap_heuristic(nve_heuristic_t h) {
  return h ? h->ptr : nullptr;
}
