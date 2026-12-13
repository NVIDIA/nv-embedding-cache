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

#include "third_party/pybind11/include/pybind11/pybind11.h"
#include "third_party/pybind11/include/pybind11/functional.h"
#include "third_party/dlpack/include/dlpack/dlpack.h"
#include "binding_layers.hpp"
#include "binding_util.hpp"
#include "binding_tables.hpp"
#include "binding_serialization.hpp"
#include "include/memblock.hpp"
#include "cuda_ops/cuda_common.h"
#ifdef NVE_WITH_TORCH_BINDINGS
#include "python/pynve/torch_bindings/nve_collection.hpp"
#include "python/pynve/torch_bindings/nve_collection_config.hpp"
#include "python/pynve/torch_bindings/nve_registry.hpp"
#endif
#include "third_party/pybind11/include/pybind11/stl.h"
#include "include/distributed.hpp"
#include <cstring>

namespace py = pybind11;
using IndexT = int64_t;

namespace nve {

    void insert_keys_from_numpy_file(std::shared_ptr<ParameterServerTable> table,
                                     py::object keys_stream,
                                     py::object values_stream,
                                     uint64_t batch_size) {
        std::shared_ptr<StreamWrapperBase> keys_sw    = std::make_shared<PyStreamWrapper>(keys_stream);
        std::shared_ptr<StreamWrapperBase> values_sw  = std::make_shared<PyStreamWrapper>(values_stream);
        auto keys_reader   = std::make_shared<NumpyTensorFileFormat>(keys_sw);
        auto values_reader = std::make_shared<NumpyTensorFileFormat>(values_sw);
        NVE_CHECK_(keys_reader->get_shape().size() == 1, "Invalid keys shape");
        NVE_CHECK_(keys_reader->get_shape()[0] == values_reader->get_shape()[0], "Values/Keys shape mismatch");
        NVE_CHECK_(values_reader->get_row_size_in_bytes() == table->get_row_size_in_bytes(), "Values row size mismatch");
        NVE_CHECK_(keys_reader->get_row_size_in_bytes() == sizeof(ParameterServerTable::KeyType), "Key size mismatch");
        table->insert_keys_from_tensor_file(keys_reader, values_reader, batch_size);
    }

    void insert_keys_from_binary_file(std::shared_ptr<ParameterServerTable> table,
                                      py::object keys_stream,
                                      py::object values_stream,
                                      uint64_t batch_size) {
        std::shared_ptr<StreamWrapperBase> keys_sw   = std::make_shared<PyStreamWrapper>(keys_stream);
        std::shared_ptr<StreamWrapperBase> values_sw = std::make_shared<PyStreamWrapper>(values_stream);
        auto keys_reader   = std::make_shared<BinaryTensorFileFormat>(keys_sw, sizeof(ParameterServerTable::KeyType));
        auto values_reader = std::make_shared<BinaryTensorFileFormat>(values_sw, table->get_row_size_in_bytes());
        table->insert_keys_from_tensor_file(keys_reader, values_reader, batch_size);
    }

    // DLPack view of a memblock-backed layer's table (LinearUVM, GPU or Host layer).
    template <typename LayerT>
    py::capsule get_dl_tensor(std::shared_ptr<LayerT> layer)
    {
        DLManagedTensor* p = layer->create_dlpack_tensor();
        return py::capsule(p, "dltensor", [](PyObject* capsule) {
            const char* name = PyCapsule_GetName(capsule);
            if (!name || std::strcmp(name, "dltensor") != 0) {
                return;
            }
            auto* managed = static_cast<DLManagedTensor *>(
                PyCapsule_GetPointer(capsule, "dltensor")
            );
            if (!managed) return;
            if (managed->deleter) {
                managed->deleter(managed);
            }
        });
    }

    // Two-argument form kept for existing callers; dtype must be the layer's own.
    template <typename LayerT>
    py::capsule get_dl_tensor_typed(std::shared_ptr<LayerT> layer, nve::DataType_t dtype)
    {
        NVE_CHECK_ARG_(dtype == layer->get_data_type(), "get_dl_tensor: dtype ", dtype,
                       " doesn't match layer data type ", layer->get_data_type());
        return get_dl_tensor(std::move(layer));
    }

    void write_tensor_to_stream(std::shared_ptr<LinearUVMEmbedding<IndexT>> layer, py::object stream, uint64_t name)
    {
        nve::PyStreamWrapper sw(stream);
        layer->write_tensor_to_stream(sw, name);
    }

    void load_tensor_from_stream(std::shared_ptr<LinearUVMEmbedding<IndexT>> layer, py::object stream, uint64_t name)
    {
        nve::PyStreamWrapper sw(stream);
        layer->load_tensor_from_stream(sw, name);
    }

    void write_tensor_to_stream(std::shared_ptr<GPUEmbedding<IndexT>> layer, py::object stream, uint64_t name)
    {
        nve::PyStreamWrapper sw(stream);
        layer->write_tensor_to_stream(sw, name);
    }

    void load_tensor_from_stream(std::shared_ptr<GPUEmbedding<IndexT>> layer, py::object stream, uint64_t name)
    {
        nve::PyStreamWrapper sw(stream);
        layer->load_tensor_from_stream(sw, name);
    }

    void write_tensor_to_stream(std::shared_ptr<HostEmbedding<IndexT>> layer, py::object stream, uint64_t name)
    {
        nve::PyStreamWrapper sw(stream);
        layer->write_tensor_to_stream(sw, name);
    }

    void load_tensor_from_stream(std::shared_ptr<HostEmbedding<IndexT>> layer, py::object stream, uint64_t name)
    {
        nve::PyStreamWrapper sw(stream);
        layer->load_tensor_from_stream(sw, name);
    }

    class PyDistributedEnv : public DistributedEnv, public py::trampoline_self_life_support {
    public:
        /* Inherit the constructors */
        using DistributedEnv::DistributedEnv;

        /* Trampoline (need one for each virtual function) */
        size_t rank() const override { PYBIND11_OVERRIDE_PURE(size_t, DistributedEnv, rank); }
        size_t world_size() const override { PYBIND11_OVERRIDE_PURE(size_t, DistributedEnv, world_size); }
        size_t device_count() const override { PYBIND11_OVERRIDE_PURE(size_t, DistributedEnv, device_count); }
        int local_device() const override { PYBIND11_OVERRIDE_PURE(int, DistributedEnv, local_device); }
        bool single_host() const override { PYBIND11_OVERRIDE_PURE(bool, DistributedEnv, single_host); }
        void barrier() override { PYBIND11_OVERRIDE_PURE(void, DistributedEnv, barrier); }
        // The Python overrides receive bounded writable memoryviews backed by
        // Python-owned staging buffers. Retaining a view after the callback is
        // therefore safe; changes are copied back before the C++ buffer expires.
        void broadcast(uintptr_t buffer, size_t size, int root) override {
            py::gil_scoped_acquire gil;
            StagedWritableMemoryView staged(reinterpret_cast<void*>(buffer), size);
            PYBIND11_OVERRIDE_PURE(void, DistributedEnv, broadcast, staged.view(), size, root);
        }
        void all_gather(uintptr_t send_buffer, uintptr_t recv_buffer, size_t size) override {
            py::gil_scoped_acquire gil;
            StagedWritableMemoryView send(reinterpret_cast<void*>(send_buffer), size);
            StagedWritableMemoryView recv(
                reinterpret_cast<void*>(recv_buffer), size * world_size());
            PYBIND11_OVERRIDE_PURE(
                void, DistributedEnv, all_gather, send.view(), recv.view(), size);
        }
    };

PYBIND11_MODULE(nve, m) {
    py::class_<NVEmbedBinding<IndexT>, std::shared_ptr<NVEmbedBinding<IndexT>>> (m, "NVEmbedBinding")
        .def("get_embedding_dim", &NVEmbedBinding<IndexT>::get_embedding_dim)
        .def("get_data_type", &NVEmbedBinding<IndexT>::get_data_type)
        .def("get_output_data_type", &NVEmbedBinding<IndexT>::get_output_data_type)
        // No py::init: only the derived layers create the embedding layer every method uses.
        .def("lookup", &NVEmbedBinding<IndexT>::lookup, py::call_guard<py::gil_scoped_release>())
        .def("lookup_with_pooling", &NVEmbedBinding<IndexT>::lookup_with_pooling, py::call_guard<py::gil_scoped_release>())
        .def("accumulate", &NVEmbedBinding<IndexT>::accumulate, py::call_guard<py::gil_scoped_release>())
        .def("concat_backprop", &NVEmbedBinding<IndexT>::concat_backprop, py::call_guard<py::gil_scoped_release>())
        .def("pooling_backprop", &NVEmbedBinding<IndexT>::pooling_backprop, py::call_guard<py::gil_scoped_release>())
        .def("update", &NVEmbedBinding<IndexT>::update, py::call_guard<py::gil_scoped_release>())
        .def("insert", &NVEmbedBinding<IndexT>::insert, py::call_guard<py::gil_scoped_release>())
        .def("clear", &NVEmbedBinding<IndexT>::clear, py::call_guard<py::gil_scoped_release>())
        .def("erase", &NVEmbedBinding<IndexT>::erase, py::call_guard<py::gil_scoped_release>());

    py::class_<HierarchicalEmbedding<IndexT>, NVEmbedBinding<IndexT>, std::shared_ptr<HierarchicalEmbedding<IndexT>>> (m, "HierarchicalEmbedding")
        .def(py::init<size_t, nve::DataType_t, uint64_t, uint64_t, table_ptr_t, uint64_t, bool, int, EmbedLayerConfig>())
        .def("set_ps_table", &HierarchicalEmbedding<IndexT>::set_ps_table);

    py::class_<LinearUVMEmbedding<IndexT>, NVEmbedBinding<IndexT>, std::shared_ptr<LinearUVMEmbedding<IndexT>>> (m, "LinearUVMEmbedding")
        .def(py::init<size_t, size_t, nve::DataType_t, std::shared_ptr<MemBlock>, size_t, bool, int, EmbedLayerConfig>())
        .def("load_tensor_from_stream", &LinearUVMEmbedding<IndexT>::load_tensor_from_stream)
        .def("write_tensor_to_stream", &LinearUVMEmbedding<IndexT>::write_tensor_to_stream);

    py::class_<GPUEmbedding<IndexT>, NVEmbedBinding<IndexT>, std::shared_ptr<GPUEmbedding<IndexT>>> (m, "GPUEmbedding")
        .def(py::init<size_t, size_t, nve::DataType_t, std::shared_ptr<MemBlock>, int, EmbedLayerConfig>());

    py::class_<HostEmbedding<IndexT>, NVEmbedBinding<IndexT>, std::shared_ptr<HostEmbedding<IndexT>>> (m, "HostEmbedding")
        .def(py::init<size_t, size_t, nve::DataType_t, std::shared_ptr<MemBlock>, int, EmbedLayerConfig>())
        .def(py::init<size_t, nve::DataType_t, table_ptr_t, int, EmbedLayerConfig>())
        .def("load_tensor_from_stream", &HostEmbedding<IndexT>::load_tensor_from_stream)
        .def("write_tensor_to_stream", &HostEmbedding<IndexT>::write_tensor_to_stream);

    py::class_<EmbedLayerConfig>(m, "EmbedLayerConfig")
        .def(py::init<>())
        .def_readwrite("logging_interval", &EmbedLayerConfig::logging_interval)
        .def_readwrite("kernel_mode", &EmbedLayerConfig::kernel_mode)
        .def_readwrite("kernel_mode_value_1", &EmbedLayerConfig::kernel_mode_value_1)
        .def_readwrite("kernel_mode_value_2", &EmbedLayerConfig::kernel_mode_value_2)
        .def_readwrite("max_modify_size", &EmbedLayerConfig::max_modify_size)
        .def_readwrite("default_row_index", &EmbedLayerConfig::default_row_index)
        .def_readwrite("default_embedding", &EmbedLayerConfig::default_embedding)
        .def_readwrite("disable_threadpool", &EmbedLayerConfig::disable_threadpool)
        .def_readwrite("bounds_check_mode", &EmbedLayerConfig::bounds_check_mode)
        .def("to_json", [](const EmbedLayerConfig& c) {
            return nlohmann::json(c).dump();
        }, "Serialize the config to a JSON string.");

    m.def("_apply_layer_config_overrides", [](const std::string& layers_json,
                                              const std::string& defaults_json,
                                              const std::string& per_layer_json) {
        LayerConfigOverrides overrides;
        overrides.defaults = nlohmann::json::parse(defaults_json);
        const auto per_layer = nlohmann::json::parse(per_layer_json);
        NVE_CHECK_(per_layer.is_object(), "overrides.per_layer must be an object");
        overrides.per_layer = per_layer.get<decltype(overrides.per_layer)>();
        return apply_layer_config_overrides(nlohmann::json::parse(layers_json), overrides).dump();
    });

    py::class_<nve::Table, std::shared_ptr<nve::Table>>(m, "Table");

    py::class_<TensorFileFormat>(m, "TensorFileFormat")
        .def(py::init<>())
        .def("write_table_file_header",
             [](TensorFileFormat& self, py::object stream) {
                 PyStreamWrapper sw(stream);
                 self.write_table_file_header(sw);
             });

    py::enum_<PoolingType_t>(m, "PoolingType_t")
        .value("Concatenate", PoolingType_t::Concatenate)
        .value("Sum", PoolingType_t::Sum)
        .value("Mean", PoolingType_t::Mean)
        .value("WeightedSum", PoolingType_t::WeightedSum)
        .value("WeightedMean", PoolingType_t::WeightedMean)
        .export_values();

    py::enum_<DataType_t>(m, "DataType_t")
        .value("Unknown", DataType_t::Unknown)
        .value("Float32", DataType_t::Float32)
        .value("BFloat", DataType_t::BFloat)
        .value("Float16", DataType_t::Float16)
        .value("E4M3", DataType_t::E4M3)
        .value("E5M2", DataType_t::E5M2)
        .value("Float64", DataType_t::Float64)
        .value("QInt8RowwiseF32", DataType_t::QInt8RowwiseF32)
        .value("QInt8RowwiseF16", DataType_t::QInt8RowwiseF16)
        .value("QUint8RowwiseF32", DataType_t::QUint8RowwiseF32)
        .value("QUint8RowwiseF16", DataType_t::QUint8RowwiseF16)
        .value("QInt4Group32F16", DataType_t::QInt4Group32F16)
        .value("QInt4Group32F32", DataType_t::QInt4Group32F32)
        .value("QInt4Group16F16", DataType_t::QInt4Group16F16)
        .value("QInt4Group16F32", DataType_t::QInt4Group16F32)
        .export_values();

    m.def("is_quant_rowwise", &nve::is_quant_rowwise, py::arg("dtype"));
    m.def("quant_rowwise_output_dtype", &nve::quant_rowwise_output_dtype, py::arg("dtype"));
    m.def("quant_rowwise_meta_count", &nve::quant_rowwise_meta_count, py::arg("dtype"),
          "Trailing per-row parameters: 1 (scale) for QInt8, 2 (scale, offset) for QUint8.");
    m.def("is_quant_int4_group", &nve::is_quant_int4_group, py::arg("dtype"));
    m.def("quant_int4_group_size", &nve::quant_int4_group_size, py::arg("dtype"),
          "Values that share one scale in a group-wise 4-bit row.");
    m.def("is_quantized", &nve::is_quantized, py::arg("dtype"));
    m.def("quantized_output_dtype", &nve::quantized_output_dtype, py::arg("dtype"));
    m.def("row_size_in_bytes", &nve::row_size_in_bytes, py::arg("dtype"), py::arg("num_elements"),
          "Stored bytes for one row of num_elements values, including rowwise-quant metadata.");
    m.def("row_num_elements", &nve::row_num_elements, py::arg("dtype"), py::arg("row_bytes"),
          "Logical value elements in one complete stored row, excluding quantization metadata.");
    m.def("dtype_to_string", [](DataType_t dtype) { return std::string(to_string(dtype)); },
          py::arg("dtype"), "Canonical NVE name of a dtype, e.g. 'float32' or 'qint8_rowwise_f32'.");
    m.def("dtype_from_string", [](const std::string& name) { return nlohmann::json(name).get<DataType_t>(); },
          py::arg("name"), "Inverse of dtype_to_string.");

    py::enum_<MemBlockType>(m, "MemBlockType")
        .value("Linear", MemBlockType::LINEAR)
        .value("NVL", MemBlockType::NVL)
        .value("MPI", MemBlockType::MPI)
        .value("Managed", MemBlockType::MANAGED)
        .value("User", MemBlockType::USER)
        .value("Host", MemBlockType::HOST)
        .export_values();

    py::class_<MemBlock, std::shared_ptr<MemBlock>>(m, "MemBlock")
        .def("get_handle", &MemBlock::get_handle)
        .def("get_type", &MemBlock::get_type)
        .def("get_size_in_bytes", &MemBlock::get_size_in_bytes)
        .def("copy_from", [](MemBlock& self, py::buffer src) {
            py::buffer_info info = src.request();
            py::ssize_t expected_stride = info.itemsize;
            for (py::ssize_t i = info.ndim - 1; i >= 0; --i) {
                if (info.shape[i] > 1 && info.strides[i] != expected_stride) {
                    NVE_THROW_ARG_("copy_from: source buffer must be C-contiguous");
                }
                expected_stride *= info.shape[i];
            }
            size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
            size_t capacity = self.get_size_in_bytes();
            if (nbytes > capacity)
                throw std::out_of_range(
                    "copy_from: source is " + std::to_string(nbytes) +
                    " bytes but memblock holds " + std::to_string(capacity) + " bytes");
            if (driver_available()) {
                // Under UVA, cudaMemcpyDefault handles host, managed and
                // device-resident memblocks alike.
                NVE_CHECK_(cudaMemcpy(self.get_ptr(), info.ptr, nbytes, cudaMemcpyDefault));
            } else if (nbytes != 0) {
                // HostMemBlock and host UserMemBlock remain usable on systems
                // without a CUDA driver, where even host-to-host cudaMemcpy
                // fails before performing the copy.
                std::memcpy(self.get_ptr(), info.ptr, nbytes);
            }
        }, py::arg("src"),
        "Copy a buffer-protocol object (numpy array, bytes, ...) into the memblock, bounds-checked.");

    // device_ids: devices the block was allocated on or bound to; empty means host-only.
    // Only the memblock types that export can rebuild (Linear, NVL, Managed, Host) have it.
    py::class_<LinearMemBlock, MemBlock, std::shared_ptr<LinearMemBlock>>(m, "LinearMemBlock")
        .def(py::init<size_t, size_t, nve::DataType_t, int>(),
             py::arg("row_size"), py::arg("num_embeddings"), py::arg("dtype"),
             py::arg("device_id") = -1)
        .def_property_readonly("device_ids", &LinearMemBlock::get_device_ids);

    py::class_<NVLMemBlock, MemBlock, std::shared_ptr<NVLMemBlock>>(m, "NVLMemBlock")
        .def(py::init<size_t, size_t, nve::DataType_t, std::vector<int>>())
        .def_property_readonly("device_ids", &NVLMemBlock::get_device_ids);

    py::class_<MPIMemBlock, MemBlock, std::shared_ptr<MPIMemBlock>>(m, "MPIMemBlock")
        .def(py::init<size_t, size_t, nve::DataType_t, std::vector<size_t>, std::vector<int>>(),
            py::arg("row_size"),
            py::arg("num_embeddings"),
            py::arg("dtype"),
            py::arg("ranks") = std::vector<size_t>{},
            py::arg("devices") = std::vector<int>{}
        );

    py::class_<DistMemBlock, MemBlock, std::shared_ptr<DistMemBlock>>(m, "DistMemBlock")
        .def(py::init<std::shared_ptr<DistributedEnv>, size_t, size_t, nve::DataType_t>());

    py::class_<DistHostMemBlock, MemBlock, std::shared_ptr<DistHostMemBlock>>(m, "DistHostMemBlock")
        .def(py::init<std::shared_ptr<DistributedEnv>, size_t, size_t, nve::DataType_t>());

    py::class_<UserMemBlock, MemBlock, std::shared_ptr<UserMemBlock>>(m, "UserMemBlock")
        .def(py::init<uint64_t, size_t>(), py::arg("ptr"), py::arg("size"));

    py::class_<ManagedMemBlock, MemBlock, std::shared_ptr<ManagedMemBlock>>(m, "ManagedMemBlock")
        .def(py::init<size_t, size_t, nve::DataType_t, std::vector<int>>())
        .def_property_readonly("device_ids", &ManagedMemBlock::get_device_ids);

    py::class_<HostMemBlock, MemBlock, std::shared_ptr<HostMemBlock>>(m, "HostMemBlock")
        .def(py::init<size_t, size_t, nve::DataType_t>(),
             py::arg("row_size"), py::arg("num_embeddings"), py::arg("dtype"))
        .def_property_readonly("device_ids", &HostMemBlock::get_device_ids);

    m.def("pointer_location", [](uint64_t ptr) -> std::pair<std::string, int> {
            // Without a driver nothing can be device or managed memory; don't query.
            if (!driver_available()) return {"unknown", -1};
            const auto [type, device] = nve::pointer_memory_location(reinterpret_cast<const void*>(ptr));
            switch (type) {
                case cudaMemoryTypeDevice:  return {"device", device};
                case cudaMemoryTypeHost:    return {"host", -1};
                case cudaMemoryTypeManaged: return {"managed", -1};
                default:                    return {"unknown", -1};
            }
          }, py::arg("ptr"),
          "Where ptr lives: ('device', gpu), ('host', -1) for pinned host memory, "
          "('managed', -1), or ('unknown', -1) for pageable memory, a failed query or no CUDA driver.");

    m.def("resolve_memblock_devices",
          &nve::resolve_memblock_devices,
          py::arg("type"), py::arg("def_index"), py::arg("override") = std::vector<int>{},
          "Return gpu_ids for reconstructing a memblock at load time. "
          "NVL spans [def_index, cudaGetDeviceCount()-1]; others return [def_index]. "
          "override, if non-empty, is returned as-is.");

    py::enum_<ParameterServerTable::PSType_t>(m, "PSType_t")
        .value("NVHashMap", ParameterServerTable::PSType_t::NVHashMap)
        .value("Abseil", ParameterServerTable::PSType_t::Abseil)
        .value("ParallelHash", ParameterServerTable::PSType_t::ParallelHash)
        .value("Redis", ParameterServerTable::PSType_t::Redis)
        .export_values();

    py::class_<ParameterServerTable, nve::Table, std::shared_ptr<ParameterServerTable> /* <- holder type */>(m, "ParameterServerTable")
        .def(py::init<uint64_t, uint64_t, nve::DataType_t, uint64_t, ParameterServerTable::PSType_t, std::string>(),
            py::arg("num_rows"),
            py::arg("row_elements"),
            py::arg("data_type"),
            py::arg("initial_size") = 0,
            py::arg("ps_type") = ParameterServerTable::PSType_t::NVHashMap,
            py::arg("extra_params") = std::string())
        // Plugin-based ctor. manual dict <-> json conversion, via string.
        .def(py::init([](uint64_t row_elements,
                         nve::DataType_t data_type,
                         std::string plugin_name,
                         const std::string& factory_config_json,
                         const std::string& table_config_json,
                         uint64_t num_rows,
                         table_id_t table_id) {
                const auto empty_obj = nlohmann::json(nlohmann::json::value_t::object);
                auto factory_cfg = factory_config_json.empty()
                    ? empty_obj : nlohmann::json::parse(factory_config_json);
                auto table_cfg = table_config_json.empty()
                    ? empty_obj : nlohmann::json::parse(table_config_json);
                return std::make_shared<ParameterServerTable>(
                    row_elements, data_type, std::move(plugin_name),
                    std::move(factory_cfg), std::move(table_cfg),
                    num_rows, table_id);
            }),
            py::arg("row_elements"),
            py::arg("data_type"),
            py::arg("plugin_name"),
            py::arg("factory_config_json") = std::string("{}"),
            py::arg("table_config_json") = std::string("{}"),
            py::arg("num_rows") = 0,
            py::arg("table_id") = nve::DEFAULT_PLUGIN_TABLE_ID)
        .def("insert_keys", &ParameterServerTable::insert_keys)
        .def("erase_keys", &ParameterServerTable::erase_keys)
        .def("clear_keys", &ParameterServerTable::clear_keys)
        .def("num_keys", &ParameterServerTable::num_keys)
        .def("export_keys", &ParameterServerTable::export_keys)
        .def("insert_keys_from_filepath", &ParameterServerTable::insert_keys_from_filepath)
        .def("export_config_json",
            [](const ParameterServerTable& self) -> std::string {
                return self.export_config().dump();
            },
            "Return the PS configuration as a JSON string. "
            "Python wrappers should json.loads() this to get a dict.");

    py::class_<DistributedEnv, PyDistributedEnv /* <--- trampoline */, py::smart_holder>(m, "DistributedEnv")
        .def(py::init<>())
        .def("rank", &DistributedEnv::rank)
        .def("world_size", &DistributedEnv::world_size)
        .def("device_count", &DistributedEnv::device_count)
        .def("local_device", &DistributedEnv::local_device)
        .def("single_host", &DistributedEnv::single_host)
        .def("barrier", &DistributedEnv::barrier)
        .def("broadcast", &DistributedEnv::broadcast)
        .def("all_gather", &DistributedEnv::all_gather);

    m.def("get_dl_tensor", &get_dl_tensor<LinearUVMEmbedding<IndexT>>);
    m.def("get_dl_tensor", &get_dl_tensor<GPUEmbedding<IndexT>>);
    m.def("get_dl_tensor", &get_dl_tensor<HostEmbedding<IndexT>>);
    m.def("get_dl_tensor", &get_dl_tensor_typed<LinearUVMEmbedding<IndexT>>);
    m.def("get_dl_tensor", &get_dl_tensor_typed<GPUEmbedding<IndexT>>);
    m.def("get_dl_tensor", &get_dl_tensor_typed<HostEmbedding<IndexT>>);
    m.def("write_tensor_to_stream",
          static_cast<void(*)(std::shared_ptr<LinearUVMEmbedding<IndexT>>, py::object, uint64_t)>(&write_tensor_to_stream));
    m.def("write_tensor_to_stream",
          static_cast<void(*)(std::shared_ptr<GPUEmbedding<IndexT>>, py::object, uint64_t)>(&write_tensor_to_stream));
    m.def("load_tensor_from_stream",
          static_cast<void(*)(std::shared_ptr<LinearUVMEmbedding<IndexT>>, py::object, uint64_t)>(&load_tensor_from_stream));
    m.def("load_tensor_from_stream",
          static_cast<void(*)(std::shared_ptr<GPUEmbedding<IndexT>>, py::object, uint64_t)>(&load_tensor_from_stream));
    m.def("write_tensor_to_stream",
          static_cast<void(*)(std::shared_ptr<HostEmbedding<IndexT>>, py::object, uint64_t)>(&write_tensor_to_stream));
    m.def("load_tensor_from_stream",
          static_cast<void(*)(std::shared_ptr<HostEmbedding<IndexT>>, py::object, uint64_t)>(&load_tensor_from_stream));
    m.def("insert_keys_from_numpy_file", &insert_keys_from_numpy_file);
    m.def("insert_keys_from_binary_file", &insert_keys_from_binary_file);

#ifdef NVE_WITH_TORCH_BINDINGS
    // Layers are keyed in the registry by the data_ptr() of their per-layer
    // marker tensor (passed from Python as an int). This is globally unique
    // across host + all CUDA devices under UVA, so multiple models / loader
    // instances coexist in one process without layer-id collisions.
    m.def("register_for_torch",
        [](int64_t marker_ptr, std::shared_ptr<NVEmbedBinding<int64_t>> sptr) {
            NVELayerRegistry::instance().register_binding(
                reinterpret_cast<const void*>(marker_ptr), std::move(sptr));
        }, py::arg("marker_ptr"), py::arg("binding"));
    m.def("unregister_from_torch",
        [](int64_t marker_ptr) {
            NVELayerRegistry::instance().unregister_binding(
                reinterpret_cast<const void*>(marker_ptr));
        }, py::arg("marker_ptr"));
    // Collections run their tables' lookups concurrently behind nve_ops::collection_lookup*.
    // feature_tables[f] is the index (into `tables`) of the table that looks up feature f.
    // config_json is the collection config dict as JSON (see CollectionConfig).
    m.def("register_collection_for_torch",
        [](int64_t marker_ptr, std::vector<std::shared_ptr<NVEmbedBinding<int64_t>>> tables,
           std::vector<int64_t> feature_tables, const std::string& config_json) {
            auto collection = std::make_shared<NVEmbeddingCollectionBinding>(
                std::move(tables), std::move(feature_tables),
                collection_config_from_json(nlohmann::json::parse(config_json)));
            NVELayerRegistry::instance().register_collection(
                reinterpret_cast<const void*>(marker_ptr), std::move(collection));
        }, py::arg("marker_ptr"), py::arg("tables"), py::arg("feature_tables"),
        py::arg("config_json") = "{}");
    // Releases the GIL: teardown joins the collection's workers, which may be inside a table.
    m.def("unregister_collection_from_torch",
        [](int64_t marker_ptr) {
            NVELayerRegistry::instance().unregister_collection(
                reinterpret_cast<const void*>(marker_ptr));
        }, py::arg("marker_ptr"), py::call_guard<py::gil_scoped_release>());
#endif
}

}  // namespace nve
