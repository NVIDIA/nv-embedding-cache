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

#include "include/embedding_layer.hpp"
#include "include/hierarchical_embedding_layer.hpp"
#include "include/host_embedding_layer.hpp"
#include "include/linear_embedding_layer.hpp"
#include "include/gpu_embedding_layer.hpp"
#include "include/offset_checker.hpp"
#include "include/execution_context.hpp"
#include "include/gpu_table.hpp"
#include "include/host_table.hpp"
#include "include/plugin/plugin_loader.hpp"
#include "include/linear_host_table.hpp"
#include "include/insert_heuristic.hpp"
#include <iostream>
#include <fstream>
#include "third_party/dlpack/include/dlpack/dlpack.h"
#include "include/resizeable_buffer.hpp"
#include "include/allocator.hpp"
#include "cuda_ops/cuda_utils.cuh"
#include "cuda_ops/cuda_common.h"
#include "cuda_ops/dedup_grads_kernel.cuh"
#include "cuda_ops/gradient_calculator.cuh"
#include "include/memblock.hpp"
#include "binding_tables.hpp"
#include "binding_layer_config.hpp"
#include "include/serialization.hpp"
#include "cuda_ops/pipeline_gather.cuh"

#include <sys/mman.h>
#include <mutex>

namespace nve {

template<typename IndexT>
class NVEmbedBinding
{
public:
    // Accessors used by torch custom ops for shape inference and output allocation.
    int64_t get_embedding_dim() const { return embedding_dim_; }

    // Storage dtype (may be rowwise-quantized).
    nve::DataType_t get_data_type() const { return data_type_; }

    // Dtype of lookup outputs: the storage dtype, or the dequantized float type for quantized storage.
    nve::DataType_t get_output_data_type() const { return output_dtype_; }

    // CUDA device of the layer, or -1 for a host-only layer.
    int get_device_id() const { return device_id_; }

    // True if lookups only enqueue work on the stream and never wait on the host for it.
    bool lookup_is_async() const { return layer_is_async() && !offset_checker_.enabled(); }

    // Waits for and drops the execution context created for `stream_`, if any. Used by callers that
    // own private streams (e.g. collection bindings) before they destroy those streams.
    void release_exec_context(uint64_t stream_)
    {
        std::shared_ptr<nve::ExecutionContext> ctx;
        {
            std::lock_guard lock(stream_ctx_map_mutex_);
            auto it = stream_ctx_map_.find(reinterpret_cast<cudaStream_t>(stream_));
            if (it == stream_ctx_map_.end()) {
                return;
            }
            ctx = std::move(it->second);
            stream_ctx_map_.erase(it);
        }
        ScopedDevice scope_device(device_id_);
        ctx->wait();
    }

    void lookup(size_t num_keys, uintptr_t keys, uintptr_t output, uint64_t stream_)
    {
        float hitrates[3] = {0};
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));

        // Plain lookup returns raw stored rows; quantized rows need a dequantizing Concatenate.
        EmbeddingLayerBase::PoolingParams dequant_params;
        dequant_params.pooling_type = PoolingType_t::Concatenate;
        dequant_params.fixed_hotness = 1;
        dequant_params.output_type = output_dtype_;
        const bool quantized = is_quantized(data_type_);

        emb_layer_ptr_->lookup(ctx,
                            num_keys,
                            reinterpret_cast<const void*>(keys),
                            reinterpret_cast<void*>(output),
                            output_row_bytes_,
                            nullptr, /* hitmask */
                            quantized ? &dequant_params : nullptr, /* pool_params*/
                            hitrates);

        log_hit_rates(hitrates, sizeof(hitrates) / sizeof(hitrates[0]));
    }

    void lookup_with_pooling(size_t num_keys, uintptr_t keys, uintptr_t output,
                             uint32_t pooling_type, size_t num_offsets, uintptr_t offsets,
                             uint64_t weight_data_type, uintptr_t weights, uint64_t stream_)
    {
        float hitrates[3] = {0};
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));
        
        EmbeddingLayerBase::PoolingParams pool_params;
        pool_params.pooling_type = PoolingType_t(pooling_type);
        pool_params.sparse_type = SparseType_t::CSR;
        pool_params.csr_offsets = check_offsets(ctx, num_keys, num_offsets,
                                                reinterpret_cast<const IndexT*>(offsets),
                                                reinterpret_cast<cudaStream_t>(stream_));
        pool_params.num_csr_offsets = num_offsets;
        pool_params.weights = reinterpret_cast<const void*>(weights);
        pool_params.weight_type = DataType_t(weight_data_type);
        pool_params.output_type = output_dtype_;

        emb_layer_ptr_->lookup(ctx,
                            num_keys,
                            reinterpret_cast<const void*>(keys),
                            reinterpret_cast<void*>(output),
                            output_row_bytes_,
                            nullptr, /* hitmask */
                            &pool_params, /* pool_params*/
                            hitrates);

        log_hit_rates(hitrates, sizeof(hitrates) / sizeof(hitrates[0]));
    }

    size_t concat_backprop(size_t num_keys, uintptr_t keys, uintptr_t grads,
                           uint64_t unique_keys, uintptr_t output_grads, uint64_t stream_)
    {
        check_not_quantized("concat_backprop");
        NVE_CHECK_(device_id_ >= 0,
                   "concat_backprop is not supported on a host-only layer (device_id < 0). "
                   "Gradient computation requires a CUDA device; HostLayer is inference-only.");
        auto stream = reinterpret_cast<cudaStream_t>(stream_);

        if (!backprop_runner_) {
            backprop_runner_ = std::make_shared<GradientCalculator<IndexT, MAX_RUN_SIZE>>(allocator_);
        }
        //TRTREC-55 handle increases in num_keys
        if (num_keys > max_num_keys_) {
            size_t tmp_mem_size_device, tmp_mem_size_host;
            size_t data_element_size = (data_type_ == nve::DataType_t::Float32) ? sizeof(float) : sizeof(__half);
            backprop_runner_->get_alloc_requirements(num_keys, data_element_size, tmp_mem_size_device, tmp_mem_size_host);
            char* tmp_device_mem = reinterpret_cast<char*>(d_tmp_device_buf_.get_ptr(tmp_mem_size_device));
            char* tmp_host_mem = reinterpret_cast<char*>(d_tmp_host_buf_.get_ptr(tmp_mem_size_host));
            backprop_runner_->set_and_init_buffers(num_keys, data_element_size, tmp_device_mem, tmp_host_mem);
            max_num_keys_ = num_keys;
        }

        // CSR 
        constexpr bool is_fixed_hotness = false;
        uint32_t element_size = data_type_ == nve::DataType_t::Float32 ? sizeof(float) : sizeof(__half);
        uint32_t embed_width = static_cast<uint32_t>(row_size_in_bytes_  / element_size);

        if (data_type_ == nve::DataType_t::Float32) {
            uint64_t num_unique_keys = backprop_runner_->template compute_gradients<float, is_fixed_hotness>(
                reinterpret_cast<const IndexT*>(keys),
                nullptr,
                reinterpret_cast<const float*>(grads),
                nullptr,
                reinterpret_cast<float*>(output_grads),
                reinterpret_cast<IndexT*>(unique_keys),
                1, // batch
                num_keys,
                0, // hotness
                embed_width,
                PoolingType_t::Concatenate,
                stream);
            return num_unique_keys;
        } else {
            uint64_t num_unique_keys = backprop_runner_->template compute_gradients<__half, is_fixed_hotness>(
                reinterpret_cast<const IndexT*>(keys),
                nullptr,
                reinterpret_cast<const __half*>(grads),
                nullptr,
                reinterpret_cast<__half*>(output_grads),
                reinterpret_cast<IndexT*>(unique_keys),
                1, // batch
                num_keys,
                0, // hotness
                embed_width,
                PoolingType_t::Concatenate,
                stream);
            return num_unique_keys;
        }
    }

    size_t pooling_backprop(size_t num_keys, uintptr_t keys, uintptr_t grads,
                            uintptr_t unique_keys, uintptr_t output_grads,
                            uint32_t pooling_type, uint32_t num_offsets, uintptr_t offsets,
                            uint64_t weights_data_type, uintptr_t weights, uint64_t stream_)
    {
        check_not_quantized("pooling_backprop");
        // The weights are read as the table element type.
        NVE_CHECK_ARG_(weights == 0 || static_cast<nve::DataType_t>(weights_data_type) == data_type_,
                       "pooling_backprop: per_sample_weights dtype must match the table dtype");
        NVE_CHECK_(device_id_ >= 0,
                   "pooling_backprop is not supported on a host-only layer (device_id < 0). "
                   "Gradient computation requires a CUDA device; HostLayer is inference-only.");
        auto stream = reinterpret_cast<cudaStream_t>(stream_);
        check_backprop_offsets(num_keys, num_offsets, reinterpret_cast<const IndexT*>(offsets), stream);

        if (!backprop_runner_) {
            backprop_runner_ = std::make_shared<GradientCalculator<IndexT, MAX_RUN_SIZE>>(allocator_);
        }
        // handle increases in num_keys
        if (num_keys > max_num_keys_) {
            size_t tmp_mem_size_device, tmp_mem_size_host;
            size_t data_element_size = (data_type_ == nve::DataType_t::Float32) ? sizeof(float) : sizeof(__half);
            backprop_runner_->get_alloc_requirements(num_keys, data_element_size, tmp_mem_size_device, tmp_mem_size_host);
            char* tmp_device_mem = reinterpret_cast<char*>(d_tmp_device_buf_.get_ptr(tmp_mem_size_device));
            char* tmp_host_mem = reinterpret_cast<char*>(d_tmp_host_buf_.get_ptr(tmp_mem_size_host));
            backprop_runner_->set_and_init_buffers(num_keys, data_element_size, tmp_device_mem, tmp_host_mem);
            max_num_keys_ = num_keys;
        }

        // CSR 
        constexpr bool is_fixed_hotness = false;
        uint32_t element_size = data_type_ == nve::DataType_t::Float32 ? sizeof(float) : sizeof(__half);
        uint32_t embed_width = static_cast<uint32_t>(row_size_in_bytes_  / element_size);

        if (data_type_ == nve::DataType_t::Float32) {
            uint64_t num_unique_keys = backprop_runner_->template compute_gradients<float, is_fixed_hotness>(
                reinterpret_cast<const IndexT*>(keys),
                reinterpret_cast<const IndexT*>(offsets),
                reinterpret_cast<const float*>(grads),
                reinterpret_cast<const float*>(weights),
                reinterpret_cast<float*>(output_grads),
                reinterpret_cast<IndexT*>(unique_keys),
                num_offsets, // batch
                num_keys,
                0, // hotness
                embed_width,
                PoolingType_t(pooling_type),
                stream);
            return num_unique_keys;
        } else {
            uint64_t num_unique_keys = backprop_runner_->template compute_gradients<__half, is_fixed_hotness>(
                reinterpret_cast<const IndexT*>(keys),
                reinterpret_cast<const IndexT*>(offsets),
                reinterpret_cast<const __half*>(grads),
                reinterpret_cast<const __half*>(weights),
                reinterpret_cast<__half*>(output_grads),
                reinterpret_cast<IndexT*>(unique_keys),
                num_offsets, // batch
                num_keys,
                0, // hotness
                embed_width,
                PoolingType_t(pooling_type),
                stream);
            return num_unique_keys;
        }
    }

    void accumulate(size_t num_keys, uintptr_t keys, uintptr_t updates, int64_t table_id, uint64_t stream_)
    {
        check_not_quantized("accumulate");
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));
        emb_layer_ptr_->accumulate(ctx, num_keys, 
                            reinterpret_cast<const void*>(keys),
                            row_size_in_bytes_,
                            row_size_in_bytes_,
                            reinterpret_cast<const void*>(updates),
                            data_type_,
                            table_id);
    }

    void update(size_t num_keys, uintptr_t keys, uintptr_t updates, int64_t table_id, uint64_t stream_)
    {
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));
        emb_layer_ptr_->update(ctx, num_keys, 
                            reinterpret_cast<const void*>(keys),
                            row_size_in_bytes_,
                            row_size_in_bytes_,
                            reinterpret_cast<const void*>(updates),
                            table_id);
    }

    void insert(size_t num_keys, uintptr_t keys, uintptr_t values, int64_t table_id, uint64_t stream_)
    {
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));
        emb_layer_ptr_->insert( ctx,
                                num_keys,
                                reinterpret_cast<const void*>(keys),
                                row_size_in_bytes_,
                                row_size_in_bytes_,
                                reinterpret_cast<const void*>(values),
                                table_id);
    }

    void clear(uint64_t stream_)
    {
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));
        emb_layer_ptr_->clear(ctx);
    }

    void erase(size_t num_keys, uintptr_t keys, int64_t table_id, uint64_t stream_)
    {
        auto ctx = get_exec_context(reinterpret_cast<cudaStream_t>(stream_));
        emb_layer_ptr_->erase(ctx, num_keys, reinterpret_cast<const void*>(keys), table_id);
    }

    NVEmbedBinding(int device_id, size_t row_size, nve::DataType_t dtype, EmbedLayerConfig config,
                   const std::string& layer_name) : allocator_(GetDefaultAllocator()), 
                        d_tmp_device_buf_(allocator_, false),
                        d_tmp_host_buf_(allocator_, true),
                        device_id_(device_id),
                        data_type_(dtype),
                        layer_name_(layer_name),
                        offset_checker_(nlohmann::json(config.bounds_check_mode).get<nve::BoundsCheckMode>(),
                                        layer_name)
    {
        embedding_dim_ = static_cast<int64_t>(row_size);
        row_size_in_bytes_ = static_cast<uint64_t>(nve::row_size_in_bytes(dtype, embedding_dim_));
        output_dtype_ = is_quantized(dtype) ? quantized_output_dtype(dtype) : dtype;
        NVE_CHECK_(output_dtype_ == nve::DataType_t::Float32 || output_dtype_ == nve::DataType_t::Float16,
                   "Unsupported layer data type ", dtype,
                   ": expected float32, float16 or a rowwise-quantized type");
        output_row_bytes_ = static_cast<uint64_t>(nve::row_size_in_bytes(output_dtype_, embedding_dim_));

        // allocate two entries - one for number of unique runs, and one for
        // the number of chunks after splitting the runs to avoid exceeding
        // max run size limit

        ScopedDevice scope_device(device_id_);
        if (device_id_ >= 0) {
            // Backprop machinery and CUDA streams only make sense when a real GPU is in play.
            allocator_->host_allocate((void**)&h_num_runs_out_, sizeof(IndexT) * 2);
            NVE_CHECK_(cudaStreamCreate(&modify_stream_));
        }

        logging_interval_ = config.logging_interval;
    }

    virtual ~NVEmbedBinding()
    {
        ScopedDevice scope_device(device_id_);
        // children responsible for releasing contexts
        if (h_num_runs_out_ != nullptr) {
            allocator_->host_free(h_num_runs_out_);
        }
        if (modify_stream_)
        {
            ScopedDevice scope_device(device_id_);
            const cudaError_t res = cudaStreamDestroy(modify_stream_);
            if (!nve::cuda_runtime_unloading(res, "modify stream destroy")) {
                NVE_CHECK_(res, "cudaStreamDestroy failed");
            }
        }
    }

protected:
    // True for layers whose lookup is pure device work (no host sync, no host-side table).
    virtual bool layer_is_async() const { return false; }

    void release_contexts()
    {
        // Wait for all pending work on the contexts to finish before destroying
        std::lock_guard lock(stream_ctx_map_mutex_);
        for (auto& stream_ctx_pair : stream_ctx_map_)
        {
            try {
                stream_ctx_pair.second->wait();
            } catch (const std::exception& e) {
                // Runs in destructors: a failed background auto-insert must not terminate the process
                NVE_LOG_ERROR_("Pending work failed during layer teardown: ", e.what());
            }
            stream_ctx_pair.second.reset();
        }
        stream_ctx_map_.clear();
    }

    std::shared_ptr<nve::ExecutionContext> get_exec_context(cudaStream_t stream)
    {
        // we will be using one modify stream across the layer ctx, I assume for inference this is enough.
        // for training we probably want to use private stream to optimize accumulates
        std::lock_guard lock(stream_ctx_map_mutex_);
        if (stream_ctx_map_.count(stream) != 1)
        {
            // For host-only layers (device_id_ < 0) we need to set the default stream.
            cudaStream_t lookup_stream = (device_id_ < 0) ? cudaStream_t(0) : stream;
            cudaStream_t modify_stream = modify_stream_;

            stream_ctx_map_[stream] = emb_layer_ptr_->create_execution_context(lookup_stream, modify_stream, nullptr, nullptr);
        }

        return stream_ctx_map_[stream];
    }

    // Ensure mem_block can hold num_embeddings rows of row_size elements.
    static void check_mem_block(const std::shared_ptr<MemBlock>& mem_block, size_t row_size,
                                size_t num_embeddings, nve::DataType_t dtype)
    {
        NVE_CHECK_(mem_block != nullptr, "mem_block must not be null");
        const size_t required = nve::memblock_size_in_bytes(row_size, num_embeddings, dtype);
        NVE_CHECK_(mem_block->get_size_in_bytes() >= required,
                   "mem_block is too small: ", mem_block->get_size_in_bytes(),
                   " bytes, layer requires ", required);
    }

    // Tables only agree on row bytes; equal widths can still hold differently encoded rows.
    static void check_table_value_type(const table_ptr_t& table, nve::DataType_t dtype)
    {
        const DataType_t table_dtype = table->get_value_type();
        // Quantized rows are only safe in a table that declares its encoding.
        NVE_CHECK_(table_dtype != DataType_t::Unknown || !is_quantized(dtype),
                   "Quantized layer data type ", dtype, " requires the table to declare its "
                   "value type (e.g. set 'value_dtype' in the table config)");
        NVE_CHECK_(table_dtype == DataType_t::Unknown || table_dtype == dtype,
                   "Table value type ", table_dtype, " doesn't match layer data type ", dtype);
    }

    // Quantized tables are inference-only: gradients and accumulate assume float elements.
    void check_not_quantized(const char* op) const
    {
        NVE_CHECK_(!is_quantized(data_type_), op, " is not supported for quantized layers (",
                   data_type_, "); quantized layers are inference-only.");
    }

    // Serialized geometry of the stored table: quantized rows are written as raw bytes.
    TensorWrapper make_table_wrapper(void* data, uint64_t num_rows) const
    {
        TensorWrapper t;
        t.data = data;
        t.row = num_rows;
        const bool quantized = is_quantized(data_type_);
        t.col = quantized ? row_size_in_bytes_ : static_cast<uint64_t>(embedding_dim_);
        t.element_size_in_bytes = quantized ? 1 : static_cast<uint64_t>(dtype_size(data_type_));
        return t;
    }

    // DLPack view of a memblock-backed table. The tensor holds a reference to mem_block,
    // so it stays valid after the layer is gone. Quantized rows are exposed as raw bytes:
    // uint8 [rows, stored_row_bytes].
    DLManagedTensor* make_dlpack_tensor(const TensorWrapper& table,
                                        const std::shared_ptr<MemBlock>& mem_block,
                                        DLDevice device) const
    {
        DLDataType dl_dtype;
        if (is_quantized(data_type_)) {
            dl_dtype = {kDLUInt, 8, 1};
        } else if (data_type_ == nve::DataType_t::Float32) {
            dl_dtype = {kDLFloat, 32, 1};
        } else if (data_type_ == nve::DataType_t::Float16) {
            dl_dtype = {kDLFloat, 16, 1};
        } else if (data_type_ == nve::DataType_t::BFloat) {
            dl_dtype = {kDLBfloat, 16, 1};
        } else {
            NVE_THROW_("DLPack export is not supported for data type ", data_type_);
        }
        int64_t* shape = new int64_t[2];
        shape[0] = static_cast<int64_t>(table.row);
        shape[1] = static_cast<int64_t>(table.col);
        DLManagedTensor* dlm_tensor = new DLManagedTensor();
        dlm_tensor->dl_tensor.data = table.data;
        dlm_tensor->dl_tensor.device = device;
        dlm_tensor->dl_tensor.ndim = 2;
        dlm_tensor->dl_tensor.dtype = dl_dtype;
        dlm_tensor->dl_tensor.shape = shape;
        dlm_tensor->dl_tensor.strides = nullptr;
        dlm_tensor->dl_tensor.byte_offset = 0;
        dlm_tensor->manager_ctx = new std::shared_ptr<MemBlock>(mem_block);
        dlm_tensor->deleter = [](DLManagedTensor* dl) {
            if (!dl) {
                return;
            }
            delete static_cast<std::shared_ptr<MemBlock>*>(dl->manager_ctx);
            delete[] dl->dl_tensor.shape;
            delete dl;
        };
        return dlm_tensor;
    }

private:
    void log_hit_rates(const float* hit_rates, size_t n)
    {
        if (n == 0) {
            return;
        }

        if (logging_interval_ > 0) {
            if (logging_counter_ % logging_interval_ == 0) {
                std::string s = nve::to_string("Hit rates: ", hit_rates[0]);
                for (size_t i = 1; i < n; i++)
                {
                    s += nve::to_string(", ", hit_rates[i]);
                }
                NVE_LOG_PERF_(s);
            }
            logging_counter_++;   
        }
    }

protected:
    static constexpr int32_t MAX_RUN_SIZE = 1024;

    bool is_device_pointer(const void* ptr) const
    {
        if (device_id_ < 0) {
            return false;
        }
        cudaPointerAttributes attr;
        NVE_CHECK_(cudaPointerGetAttributes(&attr, ptr));
        return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
    }

    // Applies bounds_check_mode to the CSR offsets of a pooled lookup and returns the offsets to pool
    // from: Fatal throws on a malformed bag, Warning returns a copy clamped to [0, num_keys] owned by
    // `ctx`.
    const IndexT* check_offsets(context_ptr_t& ctx, size_t num_keys, size_t num_offsets,
                                const IndexT* offsets, cudaStream_t stream)
    {
        if (!offset_checker_.enabled()) {
            return offsets;
        }
        if (!is_device_pointer(offsets)) {
            return offset_checker_.check_host<IndexT>(ctx, offsets, static_cast<int64_t>(num_offsets),
                                                      static_cast<int64_t>(num_keys));
        }
        ScopedDevice scope_device(device_id_);
        return offset_checker_.check_device<IndexT>(ctx, offsets, static_cast<int64_t>(num_offsets),
                                                    static_cast<int64_t>(num_keys), stream);
    }

    // Backward maps each key to its bag from the original offsets, which must cover [0, num_keys)
    // exactly: every bag in range and non-decreasing, offsets[0] == 0 and offsets[num_bags] ==
    // num_keys. The forward check doesn't cover the endpoints, and 'warning' only recovers the
    // forward by clamping, so both 'warning' and 'fatal' raise here. 'none' leaves it to the
    // caller (undefined behaviour otherwise).
    void check_backprop_offsets(size_t num_keys, size_t num_bags, const IndexT* offsets,
                                cudaStream_t stream)
    {
        if (!offset_checker_.enabled()) {
            return;
        }
        const std::string context = "pooling_backprop on layer '" + layer_name_ + "': ";
        const char* hint = ". Backward needs well-formed offsets that cover the input exactly";
        auto ctx = get_exec_context(stream);
        ScopedDevice scope_device(device_id_);
        nve::OffsetChecker checker(nve::BoundsCheckMode::Fatal, layer_name_);
        const auto num_offsets = static_cast<int64_t>(num_bags + 1);
        const bool on_device = is_device_pointer(offsets);
        try {
            if (on_device) {
                checker.check_device<IndexT>(ctx, offsets, num_offsets, static_cast<int64_t>(num_keys),
                                             stream);
            } else {
                checker.check_host<IndexT>(ctx, offsets, num_offsets, static_cast<int64_t>(num_keys));
            }
        } catch (const nve::InvalidArgumentError& e) {
            NVE_THROW_ARG_(context, e.what(), hint);
        }
        IndexT first, last;
        if (on_device) {
            NVE_CHECK_(cudaMemcpyAsync(&first, offsets, sizeof(IndexT), cudaMemcpyDefault, stream));
            NVE_CHECK_(cudaMemcpyAsync(&last, offsets + num_bags, sizeof(IndexT), cudaMemcpyDefault,
                                       stream));
            NVE_CHECK_(cudaStreamSynchronize(stream));
        } else {
            first = offsets[0];
            last = offsets[num_bags];
        }
        NVE_CHECK_ARG_(first == 0 && static_cast<size_t>(last) == num_keys, context,
                       "offsets must start at 0 and end at the number of keys (", num_keys,
                       "), got offsets[0] = ", first, " and offsets[", num_bags, "] = ", last, hint);
    }

    std::shared_ptr<nve::EmbeddingLayerBase> emb_layer_ptr_;
    int64_t embedding_dim_ = 0;          // values per row (logical width)
    uint64_t row_size_in_bytes_ = 0;     // stored row bytes, including quant metadata
    nve::DataType_t output_dtype_ = nve::DataType_t::Unknown;
    uint64_t output_row_bytes_ = 0;
    std::shared_ptr<GradientCalculator<IndexT, MAX_RUN_SIZE>> backprop_runner_;
    allocator_ptr_t allocator_;
    IndexT* h_num_runs_out_ = nullptr;
    ResizeableBuffer d_tmp_device_buf_;
    ResizeableBuffer d_tmp_host_buf_;
    nve::DataType_t data_type_ = nve::DataType_t::Unknown;
    size_t max_num_keys_ = 0;
    std::map<cudaStream_t, std::shared_ptr<nve::ExecutionContext>> stream_ctx_map_;
    cudaStream_t modify_stream_ = 0;
    int device_id_ = -1;
    // Applies the layer's bounds_check_mode to pooled lookups; the core layers don't check offsets.
    std::string layer_name_;
    nve::OffsetChecker offset_checker_;
    int64_t logging_counter_ = 0;
    int64_t logging_interval_ = -1;
    mutable std::mutex stream_ctx_map_mutex_; // mutex to protect the stream_ctx_map_
};

template<typename IndexT>
class HierarchicalEmbedding : public NVEmbedBinding<IndexT>
{
private:
    using layer_type = nve::HierarchicalEmbeddingLayer<IndexT>;

public:
    HierarchicalEmbedding(size_t row_size, nve::DataType_t dtype,
                          uint64_t gpu_cache_size,
                          uint64_t host_cache_size,
                          table_ptr_t remote,
                          uint64_t num_rows,
                          bool use_private_stream,
                          int device_id,
                          EmbedLayerConfig config) :
                          NVEmbedBinding<IndexT>(device_id, row_size, dtype, config, "ps_layer"),
                          use_private_stream_(use_private_stream),
                          ps_table_(nullptr)
    {
        if (remote) {
            this->check_table_value_type(remote, dtype);
        }
        ScopedDevice scope_device(this->device_id_);
        std::vector<std::shared_ptr<nve::Table>> tables;

        nve::GPUTableConfig cfg;
        cfg.device_id = this->device_id_;
        cfg.cache_size = static_cast<int64_t>(gpu_cache_size);
        cfg.row_size_in_bytes = this->row_size_in_bytes_;
        cfg.uvm_table = nullptr;
        cfg.value_dtype = dtype;
        if (config.max_modify_size > 0) {
            cfg.max_modify_size = config.max_modify_size;
        }
        if (use_private_stream)
        {
            NVE_CHECK_(cudaStreamCreate(&private_stream_));
            cfg.private_stream = private_stream_;
        }

        std::vector<float> insert_heuristic_thresholds;
        auto gpu_table = std::make_shared<nve::GpuTable<IndexT>>(cfg, nullptr /* using default allocator for device 0*/);
        tables.push_back(gpu_table);
        insert_heuristic_thresholds.push_back(DefaultInsertHeuristic::DEFAULT_THRESHOLD);

        if (host_cache_size > 0) {
            table_ptr_t nvhm_table = create_nvhm_table(host_cache_size, this->row_size_in_bytes_, dtype);
            tables.push_back(std::move(nvhm_table));
            if (remote) {
                // Host cache is L2 with remote being L3, set target hitrate to be proportional by size.
                // num_rows == 0 means the remote is unbounded, so the host cache can grow indefinitely.
                float target_hitrate = num_rows > 0 ? float(host_cache_size) / float(num_rows * this->row_size_in_bytes_) : 1.0f;
                if (target_hitrate > 1.f) {
                    NVE_LOG_WARNING_("Cache is initialized with maximal size larger than the embedding table");
                    target_hitrate = std::min(target_hitrate, 1.0f); // Clamping hitrate to 1.0
                }
                insert_heuristic_thresholds.push_back(target_hitrate);
            } else {
                // No remote so host cache is the last level, therefore there's no way to auto-insert and no misses are expected at this level
                insert_heuristic_thresholds.push_back(0.0f);
            }
        }
        if (remote) {
            // we are using a custom table wrapper to be able to do late binding of the parameter server
            ps_table_ = std::make_shared<PyNVETable>(remote);
            tables.push_back(ps_table_);
            // Remote PS is typically updated externally instead of by the layer, so lookups never insert into it
            insert_heuristic_thresholds.push_back(DefaultInsertHeuristic::NEVER_INSERT_THRESHOLD);
        }
        typename layer_type::Config layer_cfg = {"ps_layer", std::make_shared<DefaultInsertHeuristic>(insert_heuristic_thresholds)};
        layer_cfg.default_embedding = config.default_embedding;
        this->emb_layer_ptr_ = std::make_shared<layer_type>(layer_cfg, tables, nullptr /* using default allocator for device 0*/);
    }

    void set_ps_table(std::shared_ptr<nve::Table>& table)
    {
        NVE_CHECK_(ps_table_ != nullptr, "set_ps_table requires a layer created with a remote table");
        ps_table_->set_table(table);
    }

    table_ptr_t create_nvhm_table(uint64_t table_size, uint64_t row_size, nve::DataType_t data_type)
    {
        nve::Plugin plugin("libnve-plugin-nvhm.so");

        constexpr int64_t num_partitions = 1; // Single partition is better for inference, increase if lock contention is an issue during insert
        const int64_t keys_per_partition = table_size / row_size / num_partitions;
        NVE_CHECK_(keys_per_partition > 0, "Host table is too small");

        nlohmann::json nvhm_conf = {
          {"key_size", sizeof(IndexT)},
          {"max_value_size", row_size},
          {"num_partitions", num_partitions},
          {"value_dtype", to_string(data_type)},
          {"value_alignment", 32},
          {"overflow_policy",
            {
              {"handler", "evict_random"}, // Using random eviction, assuming gpu cache handles all hot keys.
                                           // Otherwise, replace with "evict_lru"
              {"overflow_margin", keys_per_partition},
              {"resolution_margin", 0.9}
            }
          }
        };
        nve::table_factory_ptr_t nvhm_fac{
          plugin.create_table_factory(nlohmann::json::object())};
        return nvhm_fac->produce(0, nvhm_conf);
    }

    ~HierarchicalEmbedding()
    {
        ScopedDevice scope_device(this->device_id_);
        this->release_contexts();
        if (use_private_stream_)
        {
            NVE_CHECK_(cudaStreamSynchronize(private_stream_));
            NVE_CHECK_(cudaStreamDestroy(private_stream_));
        }
    }
private:
    bool use_private_stream_{false};
    cudaStream_t private_stream_{0};
    std::shared_ptr<PyNVETable> ps_table_;
};

template<typename IndexT>
class LinearUVMEmbedding : public NVEmbedBinding<IndexT>
{
private:
    using layer_type = nve::LinearUVMEmbeddingLayer<IndexT>;
    public:
    LinearUVMEmbedding( size_t row_size, 
                        size_t num_embeddings, 
                        nve::DataType_t dtype, 
                        std::shared_ptr<MemBlock> mem_block, 
                        size_t gpu_cache_size, 
                        bool use_private_stream, 
                        int device_id,
                        EmbedLayerConfig config) : 
                        NVEmbedBinding<IndexT>(device_id, row_size, dtype, config, "uvm_layer"), 
                        use_private_stream_(use_private_stream),
                        mem_block_(std::move(mem_block))
    {
        this->check_mem_block(mem_block_, row_size, num_embeddings, dtype);
        ScopedDevice scope_device(this->device_id_);

        nve::GPUTableConfig cfg;
        cfg.device_id = this->device_id_;
        cfg.cache_size = static_cast<int64_t>(gpu_cache_size);
        cfg.row_size_in_bytes = this->row_size_in_bytes_;
        cfg.value_dtype = dtype;
        cfg.count_misses = true;
        if (config.max_modify_size > 0) {
            cfg.max_modify_size = config.max_modify_size;
        }

        if (use_private_stream)
        {
            NVE_CHECK_(cudaStreamCreate(&private_stream_));
            cfg.private_stream = private_stream_;
        }

        cfg.uvm_table = mem_block_->get_ptr();
        cfg.uvm_num_rows = num_embeddings;

        // handle kernel mode
        cfg.kernel_mode_type = config.kernel_mode;

        if (cfg.kernel_mode_type == static_cast<uint64_t>(nve::KernelType::SortGather)) {
            cfg.kernel_mode_value = config.kernel_mode_value_1 > 0 ? config.kernel_mode_value_1 : 1024;
        }

        else if (cfg.kernel_mode_type == static_cast<uint64_t>(nve::KernelType::PipelineGather)) {
            gather_pipeline_params_.task_size = config.kernel_mode_value_1 > 0 ? config.kernel_mode_value_1 : 1024;
            gather_pipeline_params_.num_aux_streams = config.kernel_mode_value_2 > 0 ? config.kernel_mode_value_2 : 16;
            cfg.kernel_mode_value = reinterpret_cast<uintptr_t>(&gather_pipeline_params_);
        }

        auto gpu_table = std::make_shared<nve::GpuTable<IndexT>>(cfg, nullptr /* using default allocator for device 0*/);

        typename layer_type::Config layer_cfg = {"uvm_layer", std::make_shared<DefaultInsertHeuristic>(std::vector<float>{DefaultInsertHeuristic::DEFAULT_THRESHOLD})};
        layer_cfg.default_row_index = config.default_row_index;
        this->emb_layer_ptr_ = std::make_shared<layer_type>(layer_cfg, gpu_table, nullptr /* using default allocator for device 0*/);

        uvm_table_ = this->make_table_wrapper(cfg.uvm_table, num_embeddings);
    }

    DLManagedTensor* create_dlpack_tensor()
    {
        return this->make_dlpack_tensor(uvm_table_, mem_block_, {kDLCUDA, this->device_id_});
    }

    void write_tensor_to_stream(nve::StreamWrapperBase& stream, uint64_t name)
    {
        nve::TensorFileFormat writer;
        writer.write_tensor_to_stream(stream, name, uvm_table_);
    }

    void load_tensor_from_stream(nve::StreamWrapperBase& stream, uint64_t name)
    {
        nve::TensorFileFormat reader;
        reader.load_tensor_from_stream(stream, name, uvm_table_);
    }

    ~LinearUVMEmbedding()
    {
        ScopedDevice scope_device(this->device_id_);
        // Wait for all pending work on the contexts to finish before destroying
        this->release_contexts();
        if (use_private_stream_)
        {
            NVE_CHECK_(cudaStreamSynchronize(private_stream_));
            NVE_CHECK_(cudaStreamDestroy(private_stream_));
        }
    }
    
private:
    bool use_private_stream_{false};
    cudaStream_t private_stream_{0};
    TensorWrapper uvm_table_;
    uint64_t num_embeddings_{0};
    std::shared_ptr<MemBlock> mem_block_;
    GatherKernelPipelineParams gather_pipeline_params_;
};

template<typename IndexT>
class GPUEmbedding : public NVEmbedBinding<IndexT>
{
private:
    using layer_type = nve::GPUEmbeddingLayer<IndexT>;
    public:
    GPUEmbedding(size_t row_size,
                size_t num_embeddings,
                nve::DataType_t dtype,
                std::shared_ptr<MemBlock> mem_block,
                int device_id,
                EmbedLayerConfig config) :
                NVEmbedBinding<IndexT>(device_id, row_size, dtype, config, "gpu_layer"),
                num_embeddings_(num_embeddings),
                mem_block_(std::move(mem_block))
    {
        this->check_mem_block(mem_block_, row_size, num_embeddings, dtype);
        ScopedDevice scope_device(this->device_id_);

        gpu_table_ = this->make_table_wrapper(mem_block_->get_ptr(), num_embeddings);

        nve::GPUEmbeddingLayerConfig layer_cfg;
        layer_cfg.device_id = this->device_id_;
        layer_cfg.num_embeddings = num_embeddings;
        layer_cfg.embedding_width_in_bytes = this->row_size_in_bytes_;
        layer_cfg.embedding_table = gpu_table_.data;
        layer_cfg.value_dtype = this->data_type_;
        layer_cfg.layer_name = "gpu_layer";
        layer_cfg.default_row_index = config.default_row_index;
        this->emb_layer_ptr_ = std::make_shared<layer_type>(layer_cfg, nullptr /* using default allocator for device 0*/);
    }

    DLManagedTensor* create_dlpack_tensor()
    {
        return this->make_dlpack_tensor(gpu_table_, mem_block_, {kDLCUDA, this->device_id_});
    }

    void write_tensor_to_stream(nve::StreamWrapperBase& stream, uint64_t name)
    {
        // TensorFileFormat stages device memory through the host itself.
        nve::TensorFileFormat writer;
        writer.write_tensor_to_stream(stream, name, gpu_table_);
    }

    void load_tensor_from_stream(nve::StreamWrapperBase& stream, uint64_t name)
    {
        nve::TensorFileFormat reader;
        reader.load_tensor_from_stream(stream, name, gpu_table_);
    }

    ~GPUEmbedding()
    {
        ScopedDevice scope_device(this->device_id_);
        this->release_contexts();
    }

protected:
    bool layer_is_async() const override { return true; }

private:
    TensorWrapper gpu_table_;
    uint64_t num_embeddings_{0};
    std::shared_ptr<MemBlock> mem_block_;
};

template<typename IndexT>
class HostEmbedding : public NVEmbedBinding<IndexT>
{
private:
    using layer_type = nve::HostEmbeddingLayer<IndexT>;
public:
    HostEmbedding(size_t row_size,
                  size_t num_embeddings,
                  nve::DataType_t dtype,
                  std::shared_ptr<MemBlock> mem_block,
                  int device_id,
                  EmbedLayerConfig config) :
                  NVEmbedBinding<IndexT>(device_id, row_size, dtype, config, "host_layer"),
                  num_embeddings_(num_embeddings),
                  mem_block_(std::move(mem_block))
    {
        this->check_mem_block(mem_block_, row_size, num_embeddings, dtype);
        ScopedDevice scope_device(this->device_id_);

        host_table_ = this->make_table_wrapper(mem_block_->get_ptr(), num_embeddings);

        LinearHostTableConfig cfg;
        cfg.value_dtype = dtype;
        cfg.max_value_size = static_cast<int64_t>(this->row_size_in_bytes_);
        cfg.key_size = sizeof(IndexT);
        cfg.num_rows = static_cast<int64_t>(num_embeddings);
        cfg.emb_table = host_table_.data;
        create_layer(std::make_shared<nve::LinearHostTable<IndexT>>(cfg), config);
    }

    // Layer over an existing host table (e.g. a plugin hash table holding non-linear keys).
    HostEmbedding(size_t row_size,
                  nve::DataType_t dtype,
                  table_ptr_t table,
                  int device_id,
                  EmbedLayerConfig config) :
                  NVEmbedBinding<IndexT>(device_id, row_size, dtype, config, "host_layer")
    {
        NVE_CHECK_(table != nullptr, "table must not be null");
        this->check_table_value_type(table, dtype);
        NVE_CHECK_(table->get_key_size() == static_cast<int64_t>(sizeof(IndexT)),
                   "Table key size ", table->get_key_size(), " doesn't match layer key size ",
                   sizeof(IndexT));
        // HostEmbeddingLayer gathers whole table rows, so the sizes must match exactly.
        NVE_CHECK_(table->get_max_row_size() == static_cast<int64_t>(this->row_size_in_bytes_),
                   "Table max row size ", table->get_max_row_size(),
                   " doesn't match layer row size ", this->row_size_in_bytes_);
        ScopedDevice scope_device(this->device_id_);
        create_layer(std::move(table), config);
        table_backed_ = true;
    }

    DLManagedTensor* create_dlpack_tensor()
    {
        check_linear_storage("create_dlpack_tensor");
        return this->make_dlpack_tensor(host_table_, mem_block_, {kDLCPU, 0});
    }

    void write_tensor_to_stream(nve::StreamWrapperBase& stream, uint64_t name)
    {
        check_linear_storage("write_tensor_to_stream");
        nve::TensorFileFormat writer;
        writer.write_tensor_to_stream(stream, name, host_table_);
    }

    void load_tensor_from_stream(nve::StreamWrapperBase& stream, uint64_t name)
    {
        check_linear_storage("load_tensor_from_stream");
        nve::TensorFileFormat reader;
        reader.load_tensor_from_stream(stream, name, host_table_);
    }

    ~HostEmbedding()
    {
        ScopedDevice scope_device(this->device_id_);
        this->release_contexts();
    }

private:
    void create_layer(table_ptr_t table, const EmbedLayerConfig& config)
    {
        typename layer_type::Config layer_cfg;
        layer_cfg.layer_name = "host_layer";
        layer_cfg.default_embedding = config.default_embedding;
        layer_cfg.disable_threadpool = config.disable_threadpool;
        this->emb_layer_ptr_ = std::make_shared<layer_type>(layer_cfg, std::move(table),
                                                            /*allocator=*/nullptr);
    }

    // Table-backed layers have no dense tensor; their data is saved through the table.
    void check_linear_storage(const char* op) const
    {
        NVE_CHECK_(!table_backed_, op, " is not supported for a table-backed HostLayer");
    }

    TensorWrapper host_table_;
    uint64_t num_embeddings_{0};
    std::shared_ptr<MemBlock> mem_block_;
    bool table_backed_{false};
};

}  // namespace nve
