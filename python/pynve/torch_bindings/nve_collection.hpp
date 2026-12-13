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

// Kept free of CUDA includes (like nve_registry.hpp) so the CPU op TU can use it; streams are
// passed as uint64_t and the per-stream CUDA state lives behind the opaque StreamSet.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace nve {

class Allocator;
class ThreadPool;
template <typename IndexT> class NVEmbedBinding;

// How a collection runs its tables. Parsed from JSON by collection_config_from_json
// (nve_collection_config.hpp); also stored in exported metadata.
struct CollectionConfig {
    // Runs the tables one after another on the caller thread, without the thread pool. Each table
    // still uses its private stream, so device work still overlaps.
    bool serialize = false;
};

/**
 * Runs the lookups of several independent embedding tables concurrently, behind one custom op.
 *
 * Inputs are flat and feature-major (the layout of a TorchRec KeyedJaggedTensor): `values` holds
 * the keys of feature 0, then feature 1, ...; `offsets` holds F * B + 1 CSR bag offsets, feature f
 * owning offsets[f*B .. f*B + B]. Feature f is looked up in table feature_tables[f].
 *
 * Tables whose lookups only enqueue device work are launched from the caller thread. Tables whose
 * lookups block on the host (host lookups, cache-miss handling, offset checks) then run
 * concurrently on NVE's default thread pool (which the tables' execution contexts also use for
 * their host work), or on the caller thread too with CollectionConfig::serialize. Each caller stream gets its own StreamSet: on CUDA, one private stream + done event per table. A lookup forks every
 * table onto its stream after the caller stream and joins them back before returning, so the call
 * stays synchronous to its caller.
 */
class NVEmbeddingCollectionBinding {
public:
    using binding_ptr = std::shared_ptr<NVEmbedBinding<int64_t>>;

    NVEmbeddingCollectionBinding(std::vector<binding_ptr> tables, std::vector<int64_t> feature_tables,
                                 CollectionConfig config = {});
    ~NVEmbeddingCollectionBinding();
    NVEmbeddingCollectionBinding(const NVEmbeddingCollectionBinding&) = delete;
    NVEmbeddingCollectionBinding& operator=(const NVEmbeddingCollectionBinding&) = delete;

    int device_id() const { return device_id_; }
    int64_t num_features() const { return static_cast<int64_t>(feature_tables_.size()); }
    int64_t feature_dim(int64_t feature) const {
        return feature_dims_.at(static_cast<size_t>(feature));
    }
    int64_t total_dim() const { return total_dim_; }
    // BindingDtype tag shared by all tables' outputs.
    int output_dtype_tag() const { return output_dtype_tag_; }
    const CollectionConfig& config() const { return config_; }

    // Returns offsets[0], offsets[B], ..., offsets[F*B] on the host (key range of each feature).
    // CUDA: copies them on `stream` and synchronizes it. Checks they are non-decreasing and lie in
    // [0, num_values].
    std::vector<int64_t> read_boundaries(const int64_t* offsets, int64_t batch_size,
                                         int64_t num_values, uint64_t stream);

    // Pooled lookup into output [B, total_dim()]. pooling_types holds one PoolingType_t per
    // feature. rebased_offsets ([F, B+1]) and scratch (B * total_dim() output elements) are
    // caller-allocated on the collection's device and ordered on `stream`.
    void lookup_pooled(const int64_t* values, const int64_t* offsets, int64_t batch_size,
                       const std::vector<int64_t>& boundaries,
                       const void* weights, int weight_dtype_tag,
                       const std::vector<int64_t>& pooling_types,
                       int64_t* rebased_offsets, void* scratch, void* output, uint64_t stream);

    // Non-pooled lookup: feature f's keys go to outputs[f] ([N_f, feature_dim(f)], contiguous).
    void lookup(const int64_t* values, const std::vector<int64_t>& boundaries,
                const std::vector<void*>& outputs, uint64_t stream);

private:
    struct StreamSet;

    std::shared_ptr<StreamSet> get_stream_set(uint64_t caller_stream);
    // Releases everything `set` holds, including a set get_stream_set built only part-way. Never
    // throws: it runs in the destructor and before get_stream_set rethrows the original error, so
    // failures are logged.
    void destroy_stream_set(StreamSet& set) noexcept;

    // Runs fn(table, table_stream) for every table: the async ones on the caller thread, then the
    // blocking ones concurrently on pool_ (or in turn without it). CUDA: forked after
    // `caller_stream`, joined back into it. Rethrows the first table's error.
    template <typename Fn>
    void run_tables(StreamSet& set, uint64_t caller_stream, const Fn& fn);

    // Lookup stream (CUDA) or host-context key (CPU) of `table` within `set`.
    uint64_t table_stream(const StreamSet& set, size_t table) const;

    CollectionConfig config_;
    std::vector<binding_ptr> tables_;
    std::vector<int64_t> feature_tables_;
    std::vector<std::vector<int64_t>> table_features_;
    std::vector<int64_t> feature_dims_;
    std::vector<int64_t> feature_cols_;   // first output column of each feature (pooled)
    int64_t total_dim_ = 0;
    int output_dtype_tag_ = 0;
    int64_t output_elem_size_ = 0;
    int device_id_ = -1;
    // Tables whose lookups never wait on the host, and the others (always all of them on CPU).
    std::vector<size_t> async_tables_;
    std::vector<size_t> blocking_tables_;
    // NVE's default pool; runs the blocking tables in parallel. Null when serialized or there are
    // fewer than two blocking tables.
    std::shared_ptr<ThreadPool> pool_;

    // Pinned host buffers of the stream sets; declared before sets_ so it outlives them.
    std::shared_ptr<Allocator> allocator_;
    std::mutex sets_mutex_;
    std::map<uint64_t, std::shared_ptr<StreamSet>> sets_;
};

}  // namespace nve
