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

#include <string>

#include <nlohmann/json.hpp>

#include "include/common.hpp"
#include "python/pynve/torch_bindings/nve_collection.hpp"

namespace nve {

// Parses a collection config object (Python config dict / exported metadata). Missing fields keep
// their defaults; unknown fields and wrong types are rejected.
inline CollectionConfig collection_config_from_json(const nlohmann::json& json) {
    CollectionConfig config;
    if (json.is_null()) {
        return config;
    }
    NVE_CHECK_ARG_(json.is_object(), "Collection config must be an object, got ", json.dump());
    for (const auto& [key, value] : json.items()) {
        if (key == "serialize") {
            NVE_CHECK_ARG_(value.is_boolean(), "Collection config serialize must be a boolean");
            config.serialize = value.get<bool>();
        } else {
            NVE_THROW_ARG_("Unsupported collection config field '", key,
                           "' (supported: serialize)");
        }
    }
    return config;
}

inline nlohmann::json collection_config_to_json(const CollectionConfig& config) {
    return {{"serialize", config.serialize}};
}

}  // namespace nve
