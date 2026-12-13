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

#include "nve_collection.hpp"
#include "nve_registry.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include <exception>
#include <string>
#include <utility>

#include "cuda_ops/cuda_common.h"
#include "cuda_ops/rebase_offsets.cuh"
#include "cpu_ops/cpu_rebase_offsets.hpp"
#include "include/allocator.hpp"
#include "include/common.hpp"
#include "include/cuda_support.hpp"
#include "include/default_allocator.hpp"
#include "include/nve_types.hpp"
#include "include/thread_pool.hpp"

namespace nve {

namespace {

int64_t dtype_tag_size(int tag) {
    switch (tag) {
        case kBindingDtypeFloat32: return 4;
        case kBindingDtypeFloat16: return 2;
        default: NVE_THROW_("Unsupported dtype tag ", tag);
    }
}

// Message of a captured exception, for aggregated error reports.
std::string exception_message(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "unknown exception";
    }
}

// Logs a failed CUDA call instead of throwing, and stays quiet while the CUDA runtime unloads.
// Only for teardown paths that must not throw (the destructor, and cleanup before rethrowing the
// original error); everywhere else use NVE_CHECK_ so the failure reaches the caller.
void check_teardown(cudaError_t res, const char* what) noexcept {
    if (res != cudaSuccess && !cuda_runtime_unloading(res, what)) {
        NVE_LOG_ERROR_("NVEmbeddingCollectionBinding teardown: ", what, " failed: ",
                       cudaGetErrorString(res));
    }
}

}  // namespace

struct NVEmbeddingCollectionBinding::StreamSet {
    // Serializes lookups issued on the same caller stream.
    std::mutex mutex;
    // CUDA only: per-table private streams + done events, one fork event, and a pinned buffer for
    // the F+1 feature boundaries.
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> done;
    cudaEvent_t fork = nullptr;
    int64_t* h_boundaries = nullptr;
    // CPU only: one distinct address per table, used as its host execution-context key.
    std::vector<char> cpu_keys;
};

NVEmbeddingCollectionBinding::NVEmbeddingCollectionBinding(std::vector<binding_ptr> tables,
                                                           std::vector<int64_t> feature_tables,
                                                           CollectionConfig config)
    : config_(std::move(config)), tables_(std::move(tables)),
      feature_tables_(std::move(feature_tables)), allocator_(GetDefaultAllocator()) {
    NVE_CHECK_ARG_(!tables_.empty(), "A collection needs at least one table");
    NVE_CHECK_ARG_(!feature_tables_.empty(), "A collection needs at least one feature");
    for (const binding_ptr& table : tables_) {
        NVE_CHECK_ARG_(table != nullptr, "Collection tables must not be null");
    }

    device_id_ = binding_device_id(tables_[0]);
    output_dtype_tag_ = binding_output_data_type_int(tables_[0]);
    for (size_t t = 1; t < tables_.size(); t++) {
        NVE_CHECK_ARG_(binding_device_id(tables_[t]) == device_id_,
                       "All collection tables must be on one device: table 0 is on device ",
                       device_id_, ", table ", t, " on device ", binding_device_id(tables_[t]));
        NVE_CHECK_ARG_(binding_output_data_type_int(tables_[t]) == output_dtype_tag_,
                       "All collection tables must share one output dtype (table ", t, " differs)");
    }
    output_elem_size_ = dtype_tag_size(output_dtype_tag_);
    for (size_t t = 0; t < tables_.size(); t++) {
        if (device_id_ >= 0 && binding_lookup_is_async(tables_[t])) {
            async_tables_.push_back(t);
        } else {
            blocking_tables_.push_back(t);
        }
    }
    // A single blocking table runs on the caller thread; it has nothing to overlap with on the host.
    if (!config_.serialize && blocking_tables_.size() > 1) {
        pool_ = default_thread_pool();
    }

    table_features_.resize(tables_.size());
    for (size_t f = 0; f < feature_tables_.size(); f++) {
        const int64_t t = feature_tables_[f];
        NVE_CHECK_ARG_(t >= 0 && t < static_cast<int64_t>(tables_.size()),
                       "Feature ", f, " maps to table ", t, ", but the collection has ",
                       tables_.size(), " tables");
        table_features_[t].push_back(static_cast<int64_t>(f));
        const int64_t dim = binding_embedding_dim(tables_[t]);
        feature_dims_.push_back(dim);
        feature_cols_.push_back(total_dim_);
        total_dim_ += dim;
    }
}

NVEmbeddingCollectionBinding::~NVEmbeddingCollectionBinding() {
    std::lock_guard lock(sets_mutex_);
    for (std::pair<const uint64_t, std::shared_ptr<StreamSet>>& entry : sets_) {
        destroy_stream_set(*entry.second);
    }
    sets_.clear();
}

uint64_t NVEmbeddingCollectionBinding::table_stream(const StreamSet& set, size_t table) const {
    if (device_id_ >= 0) {
        return reinterpret_cast<uint64_t>(set.streams[table]);
    }
    return reinterpret_cast<uint64_t>(&set.cpu_keys[table]);
}

std::shared_ptr<NVEmbeddingCollectionBinding::StreamSet>
NVEmbeddingCollectionBinding::get_stream_set(uint64_t caller_stream) {
    std::lock_guard lock(sets_mutex_);
    std::map<uint64_t, std::shared_ptr<StreamSet>>::iterator it = sets_.find(caller_stream);
    if (it != sets_.end()) {
        return it->second;
    }

    std::shared_ptr<StreamSet> set = std::make_shared<StreamSet>();
    const size_t num_tables = tables_.size();
    try {
        ScopedDevice scope_device(device_id_);  // No-op for host-only tables.
        if (device_id_ >= 0) {
            NVE_CHECK_(allocator_->host_allocate(reinterpret_cast<void**>(&set->h_boundaries),
                                                 (feature_tables_.size() + 1) * sizeof(int64_t)));
            if (num_tables > 1) {
                NVE_CHECK_(cudaEventCreateWithFlags(&set->fork, cudaEventDisableTiming));
                for (size_t t = 0; t < num_tables; t++) {
                    cudaStream_t stream = nullptr;
                    NVE_CHECK_(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                    set->streams.push_back(stream);
                    cudaEvent_t done = nullptr;
                    NVE_CHECK_(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
                    set->done.push_back(done);
                }
            }
        } else {
            set->cpu_keys.resize(num_tables);
        }
    } catch (...) {
        destroy_stream_set(*set);
        throw;
    }
    sets_.emplace(caller_stream, set);
    return set;
}

void NVEmbeddingCollectionBinding::destroy_stream_set(StreamSet& set) noexcept {
    try {
        ScopedDevice scope_device(device_id_);
        // Only the keys that exist: a get_stream_set that failed part-way created fewer streams
        // than there are tables.
        const size_t num_keys = device_id_ >= 0 ? set.streams.size() : set.cpu_keys.size();
        for (size_t t = 0; t < num_keys; t++) {
            try {
                binding_release_exec_context(tables_[t], table_stream(set, t));
            } catch (const std::exception& e) {
                NVE_LOG_ERROR_("NVEmbeddingCollectionBinding teardown: releasing table ", t,
                               " context failed: ", e.what());
            }
        }
        for (cudaStream_t stream : set.streams) {
            check_teardown(cudaStreamSynchronize(stream), "private stream synchronize");
            check_teardown(cudaStreamDestroy(stream), "private stream destroy");
        }
        set.streams.clear();
        for (cudaEvent_t event : set.done) {
            check_teardown(cudaEventDestroy(event), "done event destroy");
        }
        set.done.clear();
        if (set.fork != nullptr) {
            check_teardown(cudaEventDestroy(set.fork), "fork event destroy");
            set.fork = nullptr;
        }
        if (set.h_boundaries != nullptr) {
            check_teardown(allocator_->host_free(set.h_boundaries), "boundaries free");
            set.h_boundaries = nullptr;
        }
        set.cpu_keys.clear();
    } catch (const std::exception& e) {
        // Switching to the device failed; whatever was not released yet
        // is leaked rather than thrown out of a destructor or over the original error.
        NVE_LOG_ERROR_("NVEmbeddingCollectionBinding teardown failed: ", e.what());
    } catch (...) {
        NVE_LOG_ERROR_("NVEmbeddingCollectionBinding teardown failed: unknown exception");
    }
}

template <typename Fn>
void NVEmbeddingCollectionBinding::run_tables(StreamSet& set, uint64_t caller_stream, const Fn& fn) {
    const size_t num_tables = tables_.size();
    if (num_tables == 1) {
        fn(size_t{0}, caller_stream);
        return;
    }

    const bool cuda = device_id_ >= 0;
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(caller_stream);
    if (cuda) {
        NVE_CHECK_(cudaEventRecord(set.fork, caller));
    }

    // Each table's failure lands in its own slot; execute_n itself only throws when submitting the
    // tasks failed, or when a task (on a worker or this thread) failed to switch to the device.
    std::vector<std::exception_ptr> table_errors(num_tables);
    std::exception_ptr dispatch_error;
    const auto run_table = [&](const size_t t) {
        std::exception_ptr& error = table_errors[t];
        try {
            if (cuda) {
                NVE_CHECK_(cudaStreamWaitEvent(set.streams[t], set.fork, 0));
            }
            fn(t, table_stream(set, t));
        } catch (...) {
            error = std::current_exception();
        }
        // Recorded even on failure: whatever the task enqueued must be joined back into the
        // caller stream before the op returns and its buffers can be reused.
        if (cuda) {
            const cudaError_t res = cudaEventRecord(set.done[t], set.streams[t]);
            if (res != cudaSuccess && !error) {
                error = std::make_exception_ptr(RuntimeError<cudaError_t>(
                    __FILE__, __LINE__, "cudaEventRecord", res, "done event record"));
            }
        }
    };
    // Async tables only enqueue stream work: launch them all from this thread (the callers have
    // already switched it to the device).
    for (const size_t t : async_tables_) {
        run_table(t);
    }
    // Blocking tables wait on the host, so each gets a thread of the pool (this one included),
    // unless there is no pool.
    try {
        if (pool_ == nullptr) {
            for (const size_t t : blocking_tables_) {
                run_table(t);
            }
        } else {
            pool_->execute_n(0, static_cast<int64_t>(blocking_tables_.size()),
                             [&](const int64_t i) {
                                 ScopedDevice scope_device(device_id_);
                                 run_table(blocking_tables_[static_cast<size_t>(i)]);
                             });
        }
    } catch (...) {
        dispatch_error = std::current_exception();
    }

    // Every failure, labeled with where it came from.
    std::vector<std::pair<std::string, std::exception_ptr>> errors;
    if (dispatch_error) {
        errors.emplace_back("dispatch", dispatch_error);
    }
    for (size_t t = 0; t < num_tables; t++) {
        if (table_errors[t]) {
            errors.emplace_back(nve::to_string("table ", t), table_errors[t]);
        }
    }
    // Joins every table, including any a failed dispatch skipped: waiting on its previous done
    // event is harmless.
    if (cuda) {
        for (size_t t = 0; t < num_tables; t++) {
            const cudaError_t res = cudaStreamWaitEvent(caller, set.done[t], 0);
            if (res != cudaSuccess) {
                errors.emplace_back(nve::to_string("table ", t), std::make_exception_ptr(
                    RuntimeError<cudaError_t>(__FILE__, __LINE__, "cudaStreamWaitEvent", res,
                                              "join wait")));
            }
        }
    }

    if (errors.empty()) {
        return;
    }
    // A single failure keeps its original exception type and message.
    if (errors.size() == 1) {
        std::rethrow_exception(errors.front().second);
    }
    std::string summary;
    for (const std::pair<std::string, std::exception_ptr>& error : errors) {
        const std::string message = exception_message(error.second);
        NVE_LOG_ERROR_("NVEmbeddingCollectionBinding: ", error.first, " lookup failed: ", message);
        summary += nve::to_string("; ", error.first, ": ", message);
    }
    NVE_THROW_(errors.size(), " collection table lookups failed", summary);
}

std::vector<int64_t> NVEmbeddingCollectionBinding::read_boundaries(const int64_t* offsets,
                                                                   int64_t batch_size,
                                                                   int64_t num_values,
                                                                   uint64_t stream) {
    NVE_CHECK_ARG_(batch_size >= 0, "batch_size must be non-negative, got ", batch_size);
    const int64_t num_features = this->num_features();
    std::vector<int64_t> boundaries(num_features + 1);

    if (device_id_ >= 0) {
        std::shared_ptr<StreamSet> set = get_stream_set(stream);
        std::lock_guard lock(set->mutex);
        ScopedDevice scope_device(device_id_);
        const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
        if (batch_size == 0) {
            // Every feature boundary is offsets[0].
            NVE_CHECK_(cudaMemcpyAsync(set->h_boundaries, offsets, sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, caller));
        } else {
            // offsets[f * B] for f = 0..F: one int64 per row of pitch B.
            NVE_CHECK_(cudaMemcpy2DAsync(set->h_boundaries, sizeof(int64_t),
                                         offsets, batch_size * sizeof(int64_t),
                                         sizeof(int64_t), num_features + 1,
                                         cudaMemcpyDeviceToHost, caller));
        }
        NVE_CHECK_(cudaStreamSynchronize(caller));
        for (int64_t f = 0; f <= num_features; f++) {
            boundaries[f] = set->h_boundaries[batch_size == 0 ? 0 : f];
        }
    } else {
        for (int64_t f = 0; f <= num_features; f++) {
            boundaries[f] = offsets[f * batch_size];
        }
    }

    NVE_CHECK_ARG_(boundaries[0] >= 0, "offsets must not be negative, got offsets[0] = ",
                   boundaries[0]);
    for (int64_t f = 0; f < num_features; f++) {
        NVE_CHECK_ARG_(boundaries[f] <= boundaries[f + 1],
                       "offsets must be non-decreasing: feature ", f + 1, " starts at ",
                       boundaries[f + 1], ", before feature ", f, " (", boundaries[f], ")");
    }
    NVE_CHECK_ARG_(boundaries[num_features] <= num_values,
                   "offsets end at ", boundaries[num_features], ", past the ", num_values,
                   " values");
    return boundaries;
}

void NVEmbeddingCollectionBinding::lookup_pooled(const int64_t* values, const int64_t* offsets,
                                                 int64_t batch_size,
                                                 const std::vector<int64_t>& boundaries,
                                                 const void* weights, int weight_dtype_tag,
                                                 const std::vector<int64_t>& pooling_types,
                                                 int64_t* rebased_offsets, void* scratch,
                                                 void* output, uint64_t stream) {
    const int64_t num_features = this->num_features();
    NVE_CHECK_ARG_(static_cast<int64_t>(boundaries.size()) == num_features + 1,
                   "Expected ", num_features + 1, " feature boundaries, got ", boundaries.size());
    NVE_CHECK_ARG_(static_cast<int64_t>(pooling_types.size()) == num_features,
                   "Expected one pooling type per feature (", num_features, "), got ",
                   pooling_types.size());
    // The output and scratch hold one row per bag; Concatenate would write one row per key.
    for (size_t f = 0; f < pooling_types.size(); f++) {
        const int64_t p = pooling_types[f];
        NVE_CHECK_ARG_(p == static_cast<int64_t>(PoolingType_t::Sum) ||
                           p == static_cast<int64_t>(PoolingType_t::Mean) ||
                           p == static_cast<int64_t>(PoolingType_t::WeightedSum) ||
                           p == static_cast<int64_t>(PoolingType_t::WeightedMean),
                       "Feature ", f, ": pooled lookup supports sum and mean pooling only, got "
                       "pooling type ", p);
    }
    if (batch_size == 0) {
        return;
    }

    const bool cuda = device_id_ >= 0;
    // A single feature pools straight into the output: [B, D] is already its layout.
    const bool direct = num_features == 1;
    NVE_CHECK_ARG_(direct || scratch != nullptr, "A multi-feature pooled lookup needs scratch");
    const int64_t weight_elem_size = weights != nullptr ? dtype_tag_size(weight_dtype_tag) : 0;

    std::shared_ptr<StreamSet> set = get_stream_set(stream);
    std::lock_guard lock(set->mutex);
    ScopedDevice scope_device(device_id_);

    // Each feature's bag offsets must start at 0 relative to its own key slice.
    if (cuda) {
        launch_rebase_feature_offsets_kernel<int64_t>(offsets, rebased_offsets, num_features,
                                                      batch_size,
                                                      reinterpret_cast<cudaStream_t>(stream));
    } else {
        cpu_rebase_feature_offsets<int64_t>(offsets, rebased_offsets, num_features, batch_size);
    }

    const int64_t elem = output_elem_size_;
    const int64_t out_pitch = total_dim_ * elem;
    char* out_bytes = static_cast<char*>(output);
    char* scratch_bytes = static_cast<char*>(scratch);
    run_tables(*set, stream, [&](size_t t, uint64_t table_stream) {
        const cudaStream_t s = reinterpret_cast<cudaStream_t>(table_stream);
        for (const int64_t f : table_features_[t]) {
            const int64_t num_keys = boundaries[f + 1] - boundaries[f];
            const int64_t width = feature_dims_[f] * elem;
            // Feature f's [B, D_f] block: the output itself, or its own region of scratch.
            char* dst = direct ? out_bytes : scratch_bytes + batch_size * feature_cols_[f] * elem;
            if (num_keys == 0) {
                // Every bag is empty: sum and mean are both 0.
                if (cuda) {
                    NVE_CHECK_(cudaMemsetAsync(dst, 0, batch_size * width, s));
                } else {
                    std::memset(dst, 0, batch_size * width);
                }
            } else {
                // The table checks feature f's rebased offsets per its own bounds_check_mode.
                try {
                    binding_lookup_with_pooling(
                        tables_[t], static_cast<size_t>(num_keys),
                        reinterpret_cast<uintptr_t>(values + boundaries[f]),
                        reinterpret_cast<uintptr_t>(dst),
                        static_cast<uint32_t>(pooling_types[f]),
                        static_cast<size_t>(batch_size + 1),
                        reinterpret_cast<uintptr_t>(rebased_offsets + f * (batch_size + 1)),
                        weights != nullptr ? weight_dtype_tag : kBindingDtypeUnknown,
                        weights != nullptr
                            ? reinterpret_cast<uintptr_t>(static_cast<const char*>(weights) +
                                                          boundaries[f] * weight_elem_size)
                            : uintptr_t{0},
                        table_stream);
                } catch (const InvalidArgumentError& e) {
                    // The table only knows its own slice: name the feature (bags are numbered
                    // within it).
                    NVE_THROW_ARG_("feature ", f, ": ", e.what());
                }
            }
            if (!direct) {
                // Interleave the block into its columns of the [B, ΣD] output.
                char* out_cols = out_bytes + feature_cols_[f] * elem;
                if (cuda) {
                    NVE_CHECK_(cudaMemcpy2DAsync(out_cols, out_pitch, dst, width, width,
                                                 batch_size, cudaMemcpyDeviceToDevice, s));
                } else {
                    for (int64_t b = 0; b < batch_size; b++) {
                        std::memcpy(out_cols + b * out_pitch, dst + b * width, width);
                    }
                }
            }
        }
    });
}

void NVEmbeddingCollectionBinding::lookup(const int64_t* values,
                                          const std::vector<int64_t>& boundaries,
                                          const std::vector<void*>& outputs, uint64_t stream) {
    const int64_t num_features = this->num_features();
    NVE_CHECK_ARG_(static_cast<int64_t>(boundaries.size()) == num_features + 1,
                   "Expected ", num_features + 1, " feature boundaries, got ", boundaries.size());
    NVE_CHECK_ARG_(static_cast<int64_t>(outputs.size()) == num_features,
                   "Expected one output per feature (", num_features, "), got ", outputs.size());

    std::shared_ptr<StreamSet> set = get_stream_set(stream);
    std::lock_guard lock(set->mutex);
    ScopedDevice scope_device(device_id_);
    run_tables(*set, stream, [&](size_t t, uint64_t table_stream) {
        for (const int64_t f : table_features_[t]) {
            const int64_t num_keys = boundaries[f + 1] - boundaries[f];
            if (num_keys == 0) {
                continue;
            }
            binding_lookup(tables_[t], static_cast<size_t>(num_keys),
                           reinterpret_cast<uintptr_t>(values + boundaries[f]),
                           reinterpret_cast<uintptr_t>(outputs[f]), table_stream);
        }
    });
}

}  // namespace nve
