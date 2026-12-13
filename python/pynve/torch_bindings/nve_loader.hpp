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

// C++ loader for NVE exported models.
//
// Reads metadata.json + .nve weight files from an export directory, creates
// the embedding layers, loads weights, and registers them in the
// NVELayerRegistry so torch custom ops can find them by marker tensor.

#include <string>
#include <string_view>
#include <vector>
#include <map>
#include <set>
#include <memory>
#include <algorithm>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include "python/pynve/bindings/binding_layers.hpp"
#include "python/pynve/torch_bindings/nve_collection.hpp"
#include "python/pynve/torch_bindings/nve_collection_config.hpp"
#include "python/pynve/torch_bindings/nve_registry.hpp"
#include "include/bit_ops.hpp"
#include "include/execution_context.hpp"
#include "include/memblock.hpp"
#include "include/serialization.hpp"
#include "include/table_utils.hpp"

namespace nve {

struct LoadedLayer {
    int64_t layer_id;
    std::string module_path;
    std::shared_ptr<NVEmbedBinding<int64_t>> binding;
    // Per-layer identity marker. The LayerDirectory owns it; the AOTI container
    // holds only a non-owning (user_managed) handle, and the NVELayerRegistry is
    // keyed by its data_ptr(). Must outlive the loader.
    at::Tensor marker;
    // False for a collection's table whose marker is not a constant of the AOTI package (the
    // graph calls the collection's op, not the table's); it is still registered.
    bool marker_bound = true;
};

// A collection (metadata v3) over already-loaded table layers; its marker works like a layer's.
struct LoadedCollection {
    int64_t collection_id;
    std::string module_path;
    std::shared_ptr<NVEmbeddingCollectionBinding> binding;
    at::Tensor marker;
};

// Fully-qualified name of a layer's marker buffer in the exported graph.
inline std::string marker_fqn(const std::string& module_path) {
    return module_path.empty() ? std::string("marker_tensor")
                               : module_path + ".marker_tensor";
}

// Accepts NVE dtype names ("float32", "float16", "qint8_rowwise_f32", ...) and the
// torch spellings "torch.float32"/"torch.float16" (v1).
inline DataType_t parse_dtype(const std::string& s) {
    constexpr std::string_view torch_prefix = "torch.";
    std::string_view name = s;
    if (name.substr(0, torch_prefix.size()) == torch_prefix) name.remove_prefix(torch_prefix.size());
    // Names come from the DataType_t JSON table; NVEmbedBinding rejects unsupported types.
    try {
        return nlohmann::json(std::string(name)).get<DataType_t>();
    } catch (const std::exception&) {
        NVE_THROW_("nve_loader: unsupported dtype: ", s);
    }
}

// Build the per-layer EmbedLayerConfig from a metadata layer entry. Uses the
// from_json defined alongside the struct (single source of truth). A missing
// "config" block (legacy v1 exports) yields the struct defaults.
inline EmbedLayerConfig parse_embed_config(const nlohmann::json& entry) {
    auto it = entry.find("config");
    if (it == entry.end()) return EmbedLayerConfig{};
    return it->get<EmbedLayerConfig>();
}

// Build a MemBlock from an exported metadata.json memblock_type tag.
// device_resident=true makes Linear/User allocate on device_index instead
// of host (the only mode that can satisfy a NoCache layer).
inline std::shared_ptr<MemBlock> create_memblock(
    const std::string& memblock_type,
    size_t embedding_size, size_t num_embeddings,
    DataType_t dtype, int device_index,
    bool device_resident = false)
{
    if (memblock_type.find("Managed") != std::string::npos) {
        return std::make_shared<ManagedMemBlock>(
            embedding_size, num_embeddings, dtype,
            std::vector<int>{device_index});
    }
    if (memblock_type.find("Host") != std::string::npos) {
        // Owning host block backed by plain malloc — no CUDA, driverless-safe.
        return std::make_shared<HostMemBlock>(embedding_size, num_embeddings, dtype);
    }
    if (memblock_type.find("Linear") != std::string::npos) {
        const int linear_device_id = device_resident ? device_index : -1;
        return std::make_shared<LinearMemBlock>(
            embedding_size, num_embeddings, dtype, linear_device_id);
    }
    if (memblock_type.find("User") != std::string::npos) {
        // "User" is an export-only marker for a caller-provided buffer. Only
        // the device-resident path can fabricate replacement storage; 
        NVE_CHECK_(device_resident,
                   "nve_loader: 'User' memblock_type can only be loaded for "
                   "device-resident layers (e.g. NoCache); got host-backed "
                   "request for memblock_type=" + memblock_type);
        return std::make_shared<LinearMemBlock>(
            embedding_size, num_embeddings, dtype, /*device_id=*/device_index);
    }
    if (memblock_type.find("NVL") != std::string::npos) {
        return std::make_shared<NVLMemBlock>(
            embedding_size, num_embeddings, dtype,
            std::vector<int>{device_index});
    }
    NVE_CHECK_(false, "nve_loader: unsupported memblock_type: " + memblock_type);
    return nullptr;
}

// Whether a "Linear" memblock resource is rebuilt on a GPU rather than on the host.
// A topology override wins (it names GPUs). Else "device_ids" decides: only whether it is
// empty matters, the GPU is always chosen at load time, never from the saved ids. Exports
// without the field (26.07-26.11) keep the caller's layer-type guess.
inline bool linear_memblock_on_device(const nlohmann::json& mb_cfg, bool has_override,
                                      bool layer_guess) {
    if (has_override) return true;
    auto ids_it = mb_cfg.find("device_ids");
    if (ids_it != mb_cfg.end()) return !ids_it->empty();
    return layer_guess;
}

// Highest version this loader reads (earlier version still load).
static constexpr int METADATA_SCHEMA_VERSION = 3;

// Resource id as used in metadata.json (e.g. "mb-<id>", "ps-<id>").
using resource_id_type = std::string;

// Load-time device topology: maps a resource id to the concrete devices it
// should occupy. For an NVL memblock this is the full span of GPUs; 
using TopologyMap = std::map<resource_id_type, std::vector<int>>;

// Registry of already-constructed storage objects, shared across LayerDirectory
// instances to preserve shared storage across models.
//
// Keyed by the resource id string from metadata.json (e.g. "mb-<id>",
// "ps-<id>").  LayerDirectory mutates the registry in-place on miss and reuses
// existing objects on hit.  The remap table redirects a key found in the file
// to a different key in the registry — useful when two exports from different
// processes should share the same storage.
//
// ResourceDirectory is NOT thread-safe; do not share across concurrent
// LayerDirectory constructions.
class ResourceDirectory {
public:
    // Apply remap and look up a memblock. Returns nullptr on miss.
    std::shared_ptr<MemBlock> find_memblock(const std::string& key) const {
        auto it = memblocks_.find(remap(key));
        return it != memblocks_.end() ? it->second : nullptr;
    }

    // Apply remap and look up a PS table. Returns nullptr on miss.
    table_ptr_t find_ps(const std::string& key) const {
        auto it = ps_tables_.find(remap(key));
        return it != ps_tables_.end() ? it->second : nullptr;
    }

    void insert_memblock(const std::string& key, std::shared_ptr<MemBlock> mb) {
        memblocks_[remap(key)] = std::move(mb);
    }

    void insert_ps(const std::string& key, table_ptr_t ps) {
        ps_tables_[remap(key)] = std::move(ps);
    }

    void add_remap(const std::string& from, const std::string& to) {
        remap_[from] = to;
    }

    std::string remap(const std::string& key) const {
        auto it = remap_.find(key);
        return it != remap_.end() ? it->second : key;
    }

private:
    std::unordered_map<std::string, std::shared_ptr<MemBlock>> memblocks_;
    std::unordered_map<std::string, table_ptr_t>              ps_tables_;
    std::unordered_map<std::string, std::string>               remap_;
};

// RAII loader for NVE exported (AOTInductor) models.
//
// The constructor reads metadata.json, creates embedding layers, loads weights
// from weights/<storage_ref>.nve (v1: weights/<module_path>.nve), allocates a
// per-layer marker tensor, points the AOTI container's marker constant at it
// (user_managed, both buffers), and registers each layer in the
// NVELayerRegistry keyed by the marker's data_ptr.
//
// The destructor unregisters all layers from the registry. The LayerDirectory
// owns the marker tensors and MUST outlive the loader (the container holds only
// non-owning handles).
//
// Usage:
//   torch::inductor::AOTIModelPackageLoader loader(save_path + "/model.pt2");
//   auto resources = std::make_shared<nve::ResourceDirectory>();
//   nve::LayerDirectory dir(save_path, loader, device_index, resources);
//   auto outputs = loader.run({keys});
//   // destructor unregisters when dir goes out of scope
class LayerDirectory {
public:
    LayerDirectory(const std::string& save_path,
                   torch::inductor::AOTIModelPackageLoader& loader,
                   int device_index,
                   std::shared_ptr<ResourceDirectory> resource_dir,
                   const LayerConfigOverrides& overrides = {},
                   const TopologyMap& topology = {})
        : save_path_(save_path), resource_dir_(std::move(resource_dir))
    {
        std::ifstream meta_file(save_path + "/metadata.json");
        NVE_CHECK_(meta_file.is_open(),
                  "nve_loader: cannot open " + save_path + "/metadata.json");
        auto raw = nlohmann::json::parse(meta_file);

        // The marker scheme requires each layer's marker to be a runtime-updatable
        // constant. load_constants silently ignores unknown names, so if a marker
        // was baked inline (e.g. exported without runtime constant folding) the
        // user_managed write below would no-op and only surface as a confusing
        // "no binding registered" error at run time. Validate per-layer below
        // against this set.
        const auto fqn_vec = loader.get_constant_fqns();
        const std::set<std::string> pkg_fqns(fqn_vec.begin(), fqn_vec.end());

        // Detect schema version: array = v1 legacy; object = v2.
        if (raw.is_array()) {
            raw = apply_layer_config_overrides(raw, overrides);
            load_layers_v1(raw, loader, pkg_fqns, device_index);
        } else {
            const int version = raw.value("version", 1);
            NVE_CHECK_(version <= METADATA_SCHEMA_VERSION,
                       "nve_loader: metadata.json was exported with schema version " +
                       std::to_string(version) + " but this NVE runtime only supports "
                       "up to version " + std::to_string(METADATA_SCHEMA_VERSION) +
                       ". Upgrade the NVE runtime.");
            raw["layers"] = apply_layer_config_overrides(raw.at("layers"), overrides);
            const nlohmann::json collections = raw.value("collections", nlohmann::json::array());
            collection_tables_ = collection_table_paths(collections);
            load_layers_v2(raw, loader, pkg_fqns, device_index, topology);
            load_collections(collections, loader, pkg_fqns, device_index);
        }
    }

    ~LayerDirectory() {
        // Collections hold their tables' bindings, so unregister them first.
        for (const LoadedCollection& lc : collections_) {
            NVELayerRegistry::instance().unregister_collection(lc.marker.data_ptr());
        }
        for (const std::pair<const int64_t, LoadedLayer>& entry : layers_) {
            NVELayerRegistry::instance().unregister_binding(entry.second.marker.data_ptr());
        }
    }

    // Re-point every layer's marker constant at its marker tensor. Call after a
    // host-side swap_constant_buffer that was preceded by an inactive-buffer
    // rebuild (e.g. dense-weight hot-swap), which re-copies the marker as a
    // fresh non-user-managed tensor and breaks dispatch. No re-registration is
    // needed (the marker tensor / its data_ptr is unchanged).
    void rebind_markers(torch::inductor::AOTIModelPackageLoader& loader) {
        for (std::pair<const int64_t, LoadedLayer>& entry : layers_) {
            if (entry.second.marker_bound) {
                write_marker(loader, marker_fqn(entry.second.module_path), entry.second.marker);
            }
        }
        for (LoadedCollection& lc : collections_) {
            write_marker(loader, marker_fqn(lc.module_path), lc.marker);
        }
    }

    // Non-copyable, movable
    LayerDirectory(const LayerDirectory&) = delete;
    LayerDirectory& operator=(const LayerDirectory&) = delete;
    LayerDirectory(LayerDirectory&&) = default;
    LayerDirectory& operator=(LayerDirectory&&) = default;

    const LoadedLayer& get_layer(int64_t layer_id) const {
        auto it = layers_.find(layer_id);
        NVE_CHECK_(it != layers_.end(),
                  "nve_loader: no layer with id=" + std::to_string(layer_id));
        return it->second;
    }

    size_t size() const { return layers_.size(); }

    // Collections in metadata order (schema v3; empty for older exports).
    const std::vector<LoadedCollection>& collections() const { return collections_; }

private:
    // Point the container's marker constant at `marker` (no copy) in BOTH
    // buffers, so the dispatch ptr survives a bare swap_constant_buffer.
    static void write_marker(torch::inductor::AOTIModelPackageLoader& loader,
                             const std::string& fqn, at::Tensor marker) {
        std::unordered_map<std::string, at::Tensor> mm{{fqn, marker}};
        loader.load_constants(mm, /*use_inactive=*/false,
                              /*check_full_update=*/false, /*user_managed=*/true);
        loader.load_constants(mm, /*use_inactive=*/true,
                              /*check_full_update=*/false, /*user_managed=*/true);
    }

    void register_layer(std::shared_ptr<NVEmbedBinding<int64_t>> layer,
                         int64_t layer_id, std::string module_path,
                         torch::inductor::AOTIModelPackageLoader& loader,
                         const std::set<std::string>& pkg_fqns,
                         int device_index) {
        const std::string fqn = marker_fqn(module_path);
        // A collection's table may be absent: the graph calls the collection's op instead.
        const bool bind = pkg_fqns.count(fqn) > 0;
        if (!bind) {
            check_marker_constant(pkg_fqns, fqn, collection_tables_.count(module_path) > 0);
        }
        at::Tensor marker = make_marker(layer_id, device_index);
        if (bind) {
            write_marker(loader, fqn, marker);
        }
        NVELayerRegistry::instance().register_binding(marker.data_ptr(), layer);
        layers_[layer_id] = {layer_id, std::move(module_path), std::move(layer), marker, bind};
    }

    // Throws unless `fqn` is an updatable constant of the package (or `optional`).
    static void check_marker_constant(const std::set<std::string>& pkg_fqns,
                                      const std::string& fqn, bool optional) {
        NVE_CHECK_(optional || pkg_fqns.count(fqn) > 0,
                   "nve_loader: marker constant '" + fqn + "' is not an "
                   "updatable constant in the AOTI package. It was likely "
                   "baked inline; re-export with export_aot (it sets "
                   "aot_inductor.use_runtime_constant_folding=True).");
    }

    static at::Tensor make_marker(int64_t id, int device_index) {
        at::TensorOptions opts = at::TensorOptions().dtype(at::kLong);
        opts = (device_index >= 0) ? opts.device(at::kCUDA, device_index)
                                   : opts.device(at::kCPU);
        return at::tensor(std::vector<int64_t>{id}, opts);
    }

    static std::set<std::string> collection_table_paths(const nlohmann::json& collections) {
        std::set<std::string> paths;
        for (const nlohmann::json& collection : collections) {
            for (const nlohmann::json& table : collection.at("tables")) {
                paths.insert(table.at("module_path").get<std::string>());
            }
        }
        return paths;
    }

    // Builds each collection's binding over its (already loaded) table layers and registers it
    // under a fresh marker bound to the collection's marker constant.
    void load_collections(const nlohmann::json& collections,
                          torch::inductor::AOTIModelPackageLoader& loader,
                          const std::set<std::string>& pkg_fqns,
                          int device_index) {
        if (collections.empty()) {
            return;
        }
        std::map<std::string, std::shared_ptr<NVEmbedBinding<int64_t>>> by_path;
        for (const std::pair<const int64_t, LoadedLayer>& entry : layers_) {
            by_path[entry.second.module_path] = entry.second.binding;
        }
        for (const nlohmann::json& entry : collections) {
            const int64_t collection_id = entry.at("id").get<int64_t>();
            std::string module_path = entry.at("module_path").get<std::string>();
            std::vector<std::shared_ptr<NVEmbedBinding<int64_t>>> tables;
            std::vector<int64_t> feature_tables;
            for (const nlohmann::json& table : entry.at("tables")) {
                const std::string table_path = table.at("module_path").get<std::string>();
                std::map<std::string, std::shared_ptr<NVEmbedBinding<int64_t>>>::const_iterator it =
                    by_path.find(table_path);
                NVE_CHECK_(it != by_path.end(), "nve_loader: collection '", module_path,
                           "' names table layer '", table_path,
                           "', which is not in the exported layers");
                const size_t num_features = table.at("feature_names").size();
                feature_tables.insert(feature_tables.end(), num_features,
                                      static_cast<int64_t>(tables.size()));
                tables.push_back(it->second);
            }
            std::shared_ptr<NVEmbeddingCollectionBinding> binding =
                std::make_shared<NVEmbeddingCollectionBinding>(
                    std::move(tables), std::move(feature_tables),
                    collection_config_from_json(entry.value("config", nlohmann::json())));

            const std::string fqn = marker_fqn(module_path);
            check_marker_constant(pkg_fqns, fqn, /*optional=*/false);
            at::Tensor marker = make_marker(collection_id, device_index);
            write_marker(loader, fqn, marker);
            NVELayerRegistry::instance().register_collection(marker.data_ptr(), binding);
            collections_.push_back({collection_id, std::move(module_path), std::move(binding),
                                    marker});
        }
    }

    // True when storage_ref names a PS resource (already built or described in metadata).
    // resource_dir_ lookups remap internally, so they take the original key; eff is for metadata.
    bool is_ps_ref(const std::string& key, const nlohmann::json& ps_resources) const {
        if (key.empty()) return false;
        const std::string eff = resource_dir_->remap(key);
        return resource_dir_->find_ps(key) != nullptr || ps_resources.contains(eff);
    }

    // Build a PS from the resources section, consulting/updating resource_dir_.
    table_ptr_t get_or_build_ps(
            const std::string& key,
            const nlohmann::json& ps_resources,
            const std::string& layer_name,
            DataType_t nve_dtype,
            const std::string& dtype_str) {
        const std::string eff = resource_dir_->remap(key);
        auto existing = resource_dir_->find_ps(key);
        if (existing) return existing;

        auto ps_it = ps_resources.find(eff);
        NVE_CHECK_(ps_it != ps_resources.end(),
                   "nve_loader: storage_ref '" + eff +
                   "' not found in resources.remote_ps");
        const nlohmann::json& ps_cfg = *ps_it;
        table_ptr_t remote = build_ps(ps_cfg, ps_cfg, layer_name, nve_dtype, dtype_str);

        resource_dir_->insert_ps(key, remote);
        return remote;
    }

    // Create a PS table from its config and insert the keys/values files named by
    // the "remote_ps_data" entry of `data_owner` (if any).
    table_ptr_t build_ps(
            const nlohmann::json& ps_cfg,
            const nlohmann::json& data_owner,
            const std::string& layer_name,
            DataType_t nve_dtype,
            const std::string& dtype_str) const {
        NVE_CHECK_(ps_cfg.value("remote_ps_type", "") == "plugin",
                   "nve_loader: only remote_ps_type=='plugin' is supported");

        // Exports made before table_id was recorded use the default id.
        table_ptr_t remote = create_table_from_plugin(
            ps_cfg.at("plugin_name").get<std::string>(),
            ps_cfg.value("factory_config", nlohmann::json::object()),
            ps_cfg.value("table_config",   nlohmann::json::object()),
            ps_cfg.value("table_id",       DEFAULT_PLUGIN_TABLE_ID));

        const DataType_t ps_dtype = remote->get_value_type();
        NVE_CHECK_(ps_dtype == nve_dtype,
                   "nve_loader: layer '" + layer_name +
                   "' has data_type=" + dtype_str +
                   " but remote PS data_type=" + to_string(ps_dtype) +
                   " — they must match");

        auto data_it = data_owner.find("remote_ps_data");
        if (data_it != data_owner.end() && data_it->is_object()) {
            const auto row_bytes = static_cast<uint64_t>(row_size_in_bytes(
                ps_dtype, ps_cfg.at("row_elements").get<int64_t>()));
            auto ctx = remote->create_execution_context(0, 0, nullptr, nullptr);
            insert_keys_from_filepath(
                remote, ctx,
                data_it->at("keys").get<std::string>(),
                data_it->at("values").get<std::string>(),
                row_bytes, /*batch_size=*/1ull << 20, ps_dtype);
            ctx->wait();
        }
        return remote;
    }

    // Build a memblock from the resources section, consulting/updating resource_dir_.
    // Returns {memblock, needs_weight_load}. needs_weight_load is false on a
    // registry hit — weights are already present in the shared memblock.
    std::pair<std::shared_ptr<MemBlock>, bool> get_or_build_memblock(
            const std::string& key,
            const nlohmann::json& mb_resources,
            size_t emb_size, size_t num_emb,
            DataType_t nve_dtype, int device_index,
            bool device_resident,
            const TopologyMap& topology) {
        const std::string eff = resource_dir_->remap(key);
        auto existing = resource_dir_->find_memblock(key);
        if (existing) return {existing, false};

        auto mb_it = mb_resources.find(eff);
        NVE_CHECK_(mb_it != mb_resources.end(),
                   "nve_loader: storage_ref '" + eff +
                   "' not found in resources.memblocks");
        const nlohmann::json& mb_cfg = *mb_it;

        // Geometry assertion
        NVE_CHECK_(mb_cfg.at("row_elements").get<size_t>() == emb_size,
                   "nve_loader: resource '" + eff + "' row_elements mismatch");
        NVE_CHECK_(mb_cfg.at("num_rows").get<size_t>() == num_emb,
                   "nve_loader: resource '" + eff + "' num_rows mismatch");

        // Topology override for this resource, if the caller supplied one.
        std::vector<int> override;
        auto topo_it = topology.find(eff);
        if (topo_it != topology.end()) override = topo_it->second;

        const std::string mb_type = mb_cfg.value("type", "MemBlockType.Managed");
        std::shared_ptr<MemBlock> mb;
        if (mb_type.find("NVL") != std::string::npos) {
            // Not in topology → span all devices [0, deviceCount-1].
            auto gpu_ids = resolve_memblock_devices(MemBlockType::NVL, /*def_index=*/0, override);
            mb = std::make_shared<NVLMemBlock>(emb_size, num_emb, nve_dtype, gpu_ids);
        } else {
            // Not in topology → the supplied device_index.
            int dev = override.empty() ? device_index : override.front();
            const bool resident = mb_type.find("Linear") != std::string::npos
                ? linear_memblock_on_device(mb_cfg, !override.empty(), device_resident)
                : device_resident;
            mb = create_memblock(mb_type, emb_size, num_emb, nve_dtype,
                                 dev, resident);
        }

        resource_dir_->insert_memblock(key, mb);
        return {mb, true};
    }

    void load_layers_v1(const nlohmann::json& metadata,
                         torch::inductor::AOTIModelPackageLoader& loader,
                         const std::set<std::string>& pkg_fqns,
                         int device_index) {
        std::set<std::string> weights_loaded;
        for (const auto& entry : metadata) {
            int64_t layer_id        = entry["id"];
            std::string module_path = entry["module_path"];
            size_t num_emb          = entry["num_embeddings"];
            size_t emb_size         = entry["embedding_size"];
            std::string dtype_str   = entry["dtype"];
            std::string layer_type  = entry["layer_type"];
            size_t gpu_cache        = entry["gpu_cache_size"].get<size_t>();
            bool training           = entry["optimize_for_training"];
            DataType_t nve_dtype    = parse_dtype(dtype_str);
            EmbedLayerConfig cfg    = parse_embed_config(entry);

            std::shared_ptr<NVEmbedBinding<int64_t>> layer;

            if (layer_type == "LinearUVM" || layer_type == "GPULayer" ||
                layer_type == "HostLayer") {
                std::string mb_type = entry.value("memblock_type", "MemBlockType.Managed");
                const bool device_resident = (layer_type == "GPULayer");
                if (layer_type == "HostLayer") mb_type = "MemBlockType.Host";
                auto mem_block = create_memblock(
                    mb_type, emb_size, num_emb, nve_dtype, device_index, device_resident);

                std::string weight_name = module_path;
                std::replace(weight_name.begin(), weight_name.end(), '.', '_');
                std::string weight_path = save_path_ + "/weights/" + weight_name + ".nve";
                InputFileStreamWrapper weight_stream(weight_path);

                if (layer_type == "LinearUVM") {
                    auto l = std::make_shared<LinearUVMEmbedding<int64_t>>(
                        emb_size, num_emb, nve_dtype, mem_block,
                        gpu_cache, training, device_index, cfg);
                    l->load_tensor_from_stream(weight_stream, layer_id);
                    layer = l;
                } else if (layer_type == "GPULayer") {
                    auto l = std::make_shared<GPUEmbedding<int64_t>>(
                        emb_size, num_emb, nve_dtype, mem_block, device_index, cfg);
                    l->load_tensor_from_stream(weight_stream, layer_id);
                    layer = l;
                } else {
                    auto l = std::make_shared<HostEmbedding<int64_t>>(
                        emb_size, num_emb, nve_dtype, mem_block, device_index, cfg);
                    l->load_tensor_from_stream(weight_stream, layer_id);
                    layer = l;
                }
            } else if (layer_type == "Hierarchical") {
                auto ps_it = entry.find("remote_ps_config");
                NVE_CHECK_(ps_it != entry.end(),
                           "nve_loader: Hierarchical layer is missing 'remote_ps_config'");
                const nlohmann::json& ps_cfg = *ps_it;
                // v1 keeps remote_ps_data on the layer entry.
                table_ptr_t remote = build_ps(ps_cfg, entry, module_path, nve_dtype, dtype_str);

                size_t host_cache     = entry.value("host_cache_size", size_t{0});
                uint64_t ps_num_rows  = ps_cfg.value("num_rows", uint64_t{0});
                layer = std::make_shared<HierarchicalEmbedding<int64_t>>(
                    emb_size, nve_dtype, gpu_cache, host_cache,
                    remote, ps_num_rows,
                    /*use_private_stream=*/training, device_index, cfg);
            } else {
                NVE_CHECK_(false, "nve_loader: unsupported layer_type: " + layer_type);
            }

            register_layer(std::move(layer), layer_id, std::move(module_path),
                            loader, pkg_fqns, device_index);
        }
    }

    void load_layers_v2(const nlohmann::json& doc,
                         torch::inductor::AOTIModelPackageLoader& loader,
                         const std::set<std::string>& pkg_fqns,
                         int device_index,
                         const TopologyMap& topology) {
        const auto& resources    = doc.value("resources", nlohmann::json::object());
        const auto& ps_resources = resources.value("remote_ps", nlohmann::json::object());
        const auto& mb_resources = resources.value("memblocks", nlohmann::json::object());

        std::set<std::string> weights_loaded;

        for (const auto& entry : doc["layers"]) {
            int64_t layer_id        = entry["id"];
            std::string module_path = entry["module_path"];
            size_t num_emb          = entry["num_embeddings"];
            size_t emb_size         = entry["embedding_size"];
            std::string dtype_str   = entry["dtype"];
            std::string layer_type  = entry["layer_type"];
            size_t gpu_cache        = entry["gpu_cache_size"].get<size_t>();
            size_t host_cache       = entry.value("host_cache_size", size_t{0});
            bool training           = entry["optimize_for_training"];
            DataType_t nve_dtype    = parse_dtype(dtype_str);
            std::string storage_ref = entry.value("storage_ref", std::string{});
            EmbedLayerConfig cfg    = parse_embed_config(entry);

            std::shared_ptr<NVEmbedBinding<int64_t>> layer;

            if (layer_type == "HostLayer" && is_ps_ref(storage_ref, ps_resources)) {
                // Table-backed HostLayer: data is restored by the PS, there is no weight file.
                table_ptr_t table = get_or_build_ps(
                    storage_ref, ps_resources, module_path, nve_dtype, dtype_str);
                layer = std::make_shared<HostEmbedding<int64_t>>(
                    emb_size, nve_dtype, table, device_index, cfg);
            } else if (layer_type == "LinearUVM" || layer_type == "GPULayer" ||
                layer_type == "HostLayer") {
                const bool device_resident = (layer_type == "GPULayer");

                std::shared_ptr<MemBlock> mem_block;
                bool needs_weight_load;
                if (!storage_ref.empty()) {
                    std::tie(mem_block, needs_weight_load) =
                        get_or_build_memblock(storage_ref, mb_resources,
                                               emb_size, num_emb, nve_dtype,
                                               device_index, device_resident, topology);
                } else {
                    std::string mb_type = (layer_type == "HostLayer")
                        ? "MemBlockType.Host" : "MemBlockType.Managed";
                    mem_block = create_memblock(mb_type, emb_size, num_emb, nve_dtype,
                                               device_index, device_resident);
                    needs_weight_load = true;
                }

                // HostLayer reads rows on the CPU: a device block (e.g. a "Linear" put on
                // a GPU by a topology override) would segfault on the first read.
                if (layer_type == "HostLayer") {
                    auto linear = std::dynamic_pointer_cast<LinearMemBlock>(mem_block);
                    NVE_CHECK_(!linear || linear->get_device_ids().empty(),
                               "nve_loader: HostLayer '" + module_path + "' needs host-accessible "
                               "storage, but resource '" + storage_ref + "' is a device LinearMemBlock");
                }

                // Weight file is always named after the original (pre-remap) storage_ref.
                std::string weight_key = storage_ref.empty()
                    ? [&]{ auto s = module_path;
                           std::replace(s.begin(), s.end(), '.', '_');
                           return s; }()
                    : std::move(storage_ref);

                if (layer_type == "LinearUVM") {
                    auto l = std::make_shared<LinearUVMEmbedding<int64_t>>(
                        emb_size, num_emb, nve_dtype, mem_block,
                        gpu_cache, training, device_index, cfg);
                    if (needs_weight_load && !weights_loaded.count(weight_key)) {
                        InputFileStreamWrapper ws(save_path_ + "/weights/" + weight_key + ".nve");
                        l->load_tensor_from_stream(ws, layer_id);
                        weights_loaded.insert(std::move(weight_key));
                    }
                    layer = l;
                } else if (layer_type == "GPULayer") {
                    auto l = std::make_shared<GPUEmbedding<int64_t>>(
                        emb_size, num_emb, nve_dtype, mem_block, device_index, cfg);
                    if (needs_weight_load && !weights_loaded.count(weight_key)) {
                        InputFileStreamWrapper ws(save_path_ + "/weights/" + weight_key + ".nve");
                        l->load_tensor_from_stream(ws, layer_id);
                        weights_loaded.insert(std::move(weight_key));
                    }
                    layer = l;
                } else {
                    auto l = std::make_shared<HostEmbedding<int64_t>>(
                        emb_size, num_emb, nve_dtype, mem_block, device_index, cfg);
                    if (needs_weight_load && !weights_loaded.count(weight_key)) {
                        InputFileStreamWrapper ws(save_path_ + "/weights/" + weight_key + ".nve");
                        l->load_tensor_from_stream(ws, layer_id);
                        weights_loaded.insert(std::move(weight_key));
                    }
                    layer = l;
                }
            } else if (layer_type == "Hierarchical") {
                NVE_CHECK_(!storage_ref.empty(),
                           "nve_loader: Hierarchical layer '" + module_path +
                           "' is missing storage_ref");
                table_ptr_t remote = get_or_build_ps(
                    storage_ref, ps_resources, module_path, nve_dtype, dtype_str);
                uint64_t ps_num_rows = 0;
                {
                    const std::string eff = resource_dir_->remap(storage_ref);
                    auto ps_it = ps_resources.find(eff);
                    if (ps_it != ps_resources.end())
                        ps_num_rows = ps_it->value("num_rows", uint64_t{0});
                }
                layer = std::make_shared<HierarchicalEmbedding<int64_t>>(
                    emb_size, nve_dtype, gpu_cache, host_cache,
                    remote, ps_num_rows,
                    /*use_private_stream=*/training, device_index, cfg);
            } else {
                NVE_CHECK_(false, "nve_loader: unsupported layer_type: " + layer_type);
            }

            register_layer(std::move(layer), layer_id, std::move(module_path),
                            loader, pkg_fqns, device_index);
        }
    }

    std::string save_path_;
    std::shared_ptr<ResourceDirectory> resource_dir_;
    std::map<int64_t, LoadedLayer> layers_;
    std::vector<LoadedCollection> collections_;
    // Module paths of the layers that are tables of a collection.
    std::set<std::string> collection_tables_;
};

}  // namespace nve
