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

#include "nve_c_api_internal.hpp"

#include <cstdio>

#include <layer_utils.hpp>
#include <nve_types.hpp>

static thread_local std::string g_last_error;

// Best effort: if the message can't be copied, keep the status and leave the message empty.
nve_status_t nve_set_error(nve_status_t status, const char* message) noexcept {
  try {
    g_last_error = message ? message : "";
  } catch (...) {
    g_last_error.clear();
  }
  return status;
}

nve_status_t nve_set_error(nve_status_t status, const std::string& message) noexcept {
  return nve_set_error(status, message.c_str());
}

namespace {

nve_status_t status_from_ec_error(const nve::ECError error) noexcept {
  switch (error) {
    case ECERROR_MEMORY_ALLOCATION:
      return NVE_ERROR_OUT_OF_MEMORY;
    case ECERROR_INVALID_ARGUMENT:
    case ECERROR_MEMORY_ALLOCATED_TO_CACHE_TOO_SMALL:
    case ECERROR_BAD_KEY_TAG_CONFIG:
      return NVE_ERROR_INVALID_ARGUMENT;
    case ECERROR_NOT_IMPLEMENTED:
      return NVE_ERROR_NOT_IMPLEMENTED;
    case ECERROR_CUDA_ERROR:
      return NVE_ERROR_CUDA;
    default:
      return NVE_ERROR_RUNTIME;
  }
}

// Never allocates: truncates into the caller's fixed buffer.
void copy_message(char* out, size_t out_size, const char* message) noexcept {
  std::snprintf(out, out_size, "%s", message ? message : "");
}

// to_string() carries the error name but allocates; fall back to what() if it throws.
template <class E>
void copy_detailed_message(char* out, size_t out_size, const E& e) noexcept {
  try {
    copy_message(out, out_size, e.to_string().c_str());
  } catch (...) {
    copy_message(out, out_size, e.what());
  }
}

}  // namespace

nve_status_t nve_status_from_exception(char* message, size_t message_size) noexcept {
  try {
    throw;
  } catch (const nve::ExternalPluginError& e) {
    // round-trip the external plugin's validated status category
    copy_message(message, message_size, e.what());
    return e.status();
  } catch (const std::bad_alloc& e) {
    copy_message(message, message_size, e.what());
    return NVE_ERROR_OUT_OF_MEMORY;
  } catch (const nve::InvalidArgumentError& e) {
    copy_message(message, message_size, e.what());
    return NVE_ERROR_INVALID_ARGUMENT;
  } catch (const std::invalid_argument& e) {
    copy_message(message, message_size, e.what());
    return NVE_ERROR_INVALID_ARGUMENT;
  } catch (const nve::NotImplementedError& e) {
    copy_message(message, message_size, e.what());
    return NVE_ERROR_NOT_IMPLEMENTED;
  } catch (const nve::RuntimeError<cudaError_t>& e) {
    // to_string() carries the CUDA error name, what() only the expression
    copy_detailed_message(message, message_size, e);
    return e.error() == cudaErrorMemoryAllocation ? NVE_ERROR_OUT_OF_MEMORY : NVE_ERROR_CUDA;
#ifndef NVE_DRIVERLESS_BUILD
  } catch (const nve::RuntimeError<CUresult>& e) {
    copy_detailed_message(message, message_size, e);
    return e.result() == CUDA_ERROR_OUT_OF_MEMORY ? NVE_ERROR_OUT_OF_MEMORY : NVE_ERROR_CUDA;
#endif
  } catch (const nve::RuntimeError<nve::ECError>& e) {
    copy_detailed_message(message, message_size, e);
    return status_from_ec_error(e.error());
  } catch (const std::exception& e) {
    copy_message(message, message_size, e.what());
    return NVE_ERROR_RUNTIME;
  } catch (...) {
    copy_message(message, message_size, "Unknown error");
    return NVE_ERROR_RUNTIME;
  }
}

extern "C" {

nve_status_t nve_get_last_error(const char** message) {
  if (message) {
    *message = g_last_error.c_str();
  }
  return NVE_SUCCESS;
}

}  // extern "C"
