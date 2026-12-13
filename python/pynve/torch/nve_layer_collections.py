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

"""TorchRec-style collections of NVE tables whose lookups run concurrently.

A collection owns one NVEmbedding / NVEmbeddingBag per table and looks all of them up in a single
custom op (nve_ops::collection_lookup_pooled / collection_lookup). Behind the op every table runs
on its own worker thread and, on CUDA, its own stream; the op joins them before returning. Under
torch.export / AOTInductor the whole collection is one graph node, so the tables still overlap.

Inputs are flat and feature-major, the layout of a TorchRec KeyedJaggedTensor:
  values   int64 [N]          keys of feature 0, then feature 1, ...
  offsets  int64 [F * B + 1]  CSR bag offsets; feature f owns offsets[f*B : f*B + B + 1]
Features are ordered table-major (tables in config order, each table's feature_names in order);
see `feature_names`.
"""

import builtins
import json
from dataclasses import dataclass, field
from typing import Optional, Union

import torch

import pynve.nve as nve
import pynve.torch.nve_dtypes as nve_dtypes
import pynve.torch.nve_ops as nve_ops
import pynve.torch.nve_ps as nve_ps
from pynve.torch import HAS_TORCH_OPS
from pynve.torch.nve_layers import (LayerType, NVEmbedding, NVEmbeddingBag, _check_index_tensor,
                                    _check_weights_tensor, _BindingModule, _resolve_device)


@dataclass
class NVEmbeddingConfig:
    """One table of an NVEmbeddingCollection (~ torchrec.EmbeddingConfig).

    The storage fields mirror NVEmbedding's constructor arguments (same names and units).
    feature_names defaults to [name].
    """
    name: str
    num_embeddings: int
    embedding_dim: int
    feature_names: list[str] = field(default_factory=list)
    data_type: nve_dtypes.StorageType = torch.float32
    layer_type: LayerType = LayerType.LinearUVM
    gpu_cache_size: int = 0                 # bytes, as NVEmbedding
    host_cache_size: int = 0
    storage: Optional[Union[nve.MemBlock, nve.Table, nve_ps.NVEParameterServer]] = None
    weight_init: Optional[torch.Tensor] = None
    config: Optional[dict] = None           # NVEmbedding config dict


@dataclass
class NVEmbeddingBagConfig(NVEmbeddingConfig):
    """One table of an NVEmbeddingBagCollection (~ torchrec.EmbeddingBagConfig).

    bounds_check_mode is NVEmbeddingBag's: how the table treats malformed bag offsets of its
    features ('none' | 'warning' | 'fatal').
    """
    pooling: str = "sum"                    # 'sum' | 'mean'
    bounds_check_mode: str = "none"


def _check_device(t: torch.Tensor, name: str, device: torch.device):
    if t.device != device:
        raise ValueError(f"{name} must be on the collection's device {device}, got {t.device}")


class _NVCollectionBase(_BindingModule):
    def __init__(self, tables: list, *, bags: bool, device: Optional[torch.device],
                 optimize_for_training: bool, id: Optional[int] = None,
                 config: Optional[dict] = None):
        super().__init__()
        if optimize_for_training:
            raise ValueError("NVE collections are inference-only; pass optimize_for_training=False")
        if not tables:
            raise ValueError("A collection needs at least one table")
        device = _resolve_device(device)

        names = [t.name for t in tables]
        if len(set(names)) != len(names):
            raise ValueError(f"Table names must be unique, got {names}")

        built = []
        for cfg in tables:
            kwargs = dict(gpu_cache_size=cfg.gpu_cache_size, host_cache_size=cfg.host_cache_size,
                          storage=cfg.storage, weight_init=cfg.weight_init,
                          optimize_for_training=False, device=device, config=cfg.config)
            if bags:
                if cfg.pooling not in nve_ops.POOLING_MODES:
                    raise ValueError(f"Table {cfg.name!r}: pooling must be one of "
                                     f"{nve_ops.POOLING_MODES}, got {cfg.pooling!r}")
                layer = NVEmbeddingBag(cfg.num_embeddings, cfg.embedding_dim, cfg.data_type,
                                       cfg.layer_type, cfg.pooling,
                                       bounds_check_mode=cfg.bounds_check_mode, **kwargs)
            else:
                layer = NVEmbedding(cfg.num_embeddings, cfg.embedding_dim, cfg.data_type,
                                    cfg.layer_type, **kwargs)
            built.append((cfg.name, layer, list(cfg.feature_names) or [cfg.name]))
        self._wire(built, device, id, config)

    @classmethod
    def _from_layers(cls, tables: list, *, device: Optional[torch.device],
                     id: Optional[int] = None, config: Optional[dict] = None, **kwargs):
        """Collection over existing layers: tables is [(name, layer, feature_names)].

        Used by the export loaders, which rebuild the tables as ordinary layers first.
        kwargs are the subclass's own settings (e.g. is_weighted).
        """
        self = cls.__new__(cls)
        torch.nn.Module.__init__(self)
        self._wire(list(tables), _resolve_device(device), id, config)
        self._init_settings(**kwargs)
        return self

    def _init_settings(self):
        pass

    def _wire(self, tables: list, device: torch.device, id: Optional[int],
              config: Optional[dict]):
        """Adopts [(name, layer, feature_names)] as the tables and registers the C++ binding."""
        if config is not None and not isinstance(config, dict):
            raise TypeError(f"config must be a dict or None, got {type(config).__name__}")
        # Collection config (see the subclasses' config arg); validated by the C++ binding.
        self.config = dict(config or {})
        self.device = device
        self.embeddings = torch.nn.ModuleDict()
        self.feature_names: list[str] = []
        self._table_names: list[str] = []
        self._table_features: dict[str, list[str]] = {}
        feature_tables: list[int] = []
        owner: dict[str, str] = {}
        for index, (name, layer, features) in enumerate(tables):
            if name in self._table_features:
                raise ValueError(f"Table names must be unique, got {name!r} twice")
            for feature in features:
                if feature in owner:
                    raise ValueError(
                        f"Feature {feature!r} is in tables {owner[feature]!r} and {name!r}; "
                        "a feature may belong to one table only")
                owner[feature] = name
            if layer.device != device:
                raise ValueError(f"Table {name!r} is on {layer.device}, the collection on {device}")
            if layer.optimize_for_training:
                raise ValueError(f"Table {name!r} is built for training; collections are "
                                 "inference-only")
            self.embeddings[name] = layer
            self._table_names.append(name)
            self._table_features[name] = list(features)
            self.feature_names += features
            feature_tables += [index] * len(features)

        layers = list(self.embeddings.values())
        out_types = {layer.data_type for layer in layers}
        if len(out_types) != 1:
            raise ValueError(f"All tables must share one output dtype, got {sorted(map(str, out_types))}")
        self.data_type = layers[0].data_type
        self.dtype_tag = layers[0].dtype_tag

        self._feature_tables = feature_tables
        self.embedding_names = list(self.feature_names)
        self.length_per_key = [layers[t].embedding_size for t in feature_tables]
        self.offset_per_key = [0]
        for dim in self.length_per_key:
            self.offset_per_key.append(self.offset_per_key[-1] + dim)

        # Like NVEmbeddingBase.id: identifies the collection in exported metadata and is the
        # marker's value (distinct markers keep AOTInductor from merging them).
        self.id = id if id is not None else builtins.id(self)
        # Registry key of the C++ collection binding (see NVEmbeddingBase.marker_tensor).
        self.register_buffer(
            "marker_tensor",
            torch.tensor([self.id], dtype=torch.int64, device=device),
            persistent=False)
        if HAS_TORCH_OPS:
            nve.register_collection_for_torch(
                self.marker_tensor.data_ptr(), [layer.emb_layer for layer in layers],
                feature_tables, json.dumps(self.config))

    def __del__(self):
        if HAS_TORCH_OPS and hasattr(self, "marker_tensor"):
            nve.unregister_collection_from_torch(self.marker_tensor.data_ptr())

    def to(self, *args, **kwargs):
        # The tables pin their storage and the marker's data_ptr() is the live registry key, so
        # nothing moves; mirrors NVEmbeddingBase.to.
        for layer in self.embeddings.values():
            layer.to(*args, **kwargs)
        return self

    def _check_inputs(self, values: torch.Tensor, offsets: torch.Tensor):
        if not HAS_TORCH_OPS:
            raise RuntimeError("NVE collections need the nve_ops torch library (libnve-torch-ops)")
        for t, name in ((values, "values"), (offsets, "offsets")):
            _check_index_tensor(t, name)
            _check_device(t, name, self.device)
        # offsets.size(0) == F * B + 1 is checked by the op at run time. A torch._check here would
        # become an export guard that forces the derived dim `F * batch + 1` on offsets, which
        # AOTInductor inverts in floating point (off by one for some sizes).


class NVEmbeddingBagCollection(_NVCollectionBase):
    """Pooled lookup of several NVE tables in one op (~ torchrec.EmbeddingBagCollection).

    forward returns [B, sum(length_per_key)]: feature f's pooled embeddings in columns
    offset_per_key[f] : offset_per_key[f + 1] (the column order of a TorchRec KeyedTensor).

    Args:
        tables: one NVEmbeddingBagConfig per table.
        is_weighted: forward requires per_sample_weights iff True (weighted sum / mean).
        device: the collection's device ('cuda[:i]' or 'cpu'); every table lives there.
        optimize_for_training: must be False; collections are inference-only.
        id: identifier in exported metadata (like NVEmbedding's id); defaults to a unique value.
        config: how the tables run (exported with the collection):
            serialize: run the tables one after another on the caller thread instead of on NVE's
                thread pool. Default False.
    """

    def __init__(self, tables: list[NVEmbeddingBagConfig], *, is_weighted: bool = False,
                 device: Optional[torch.device] = None, optimize_for_training: bool = False,
                 id: Optional[int] = None, config: Optional[dict] = None):
        super().__init__(tables, bags=True, device=device,
                         optimize_for_training=optimize_for_training, id=id, config=config)
        self._init_settings(is_weighted=is_weighted)

    def _init_settings(self, is_weighted: bool = False):
        for name, layer in self.embeddings.items():
            if not isinstance(layer, NVEmbeddingBag) or layer.mode not in nve_ops.POOLING_MODES:
                raise ValueError(f"Table {name!r} must be an NVEmbeddingBag with pooling in "
                                 f"{nve_ops.POOLING_MODES}")
        self.is_weighted = is_weighted
        # Default pooling per table: the table layer's mode.
        self._table_pooling = {name: layer.mode for name, layer in self.embeddings.items()}
        self.total_dim = self.offset_per_key[-1]

    def _pooling_types(self, pooling: Optional[Union[str, dict[str, str]]]) -> list[int]:
        modes = dict(self._table_pooling)
        if isinstance(pooling, str):
            modes = {name: pooling for name in modes}
        elif isinstance(pooling, dict):
            unknown = set(pooling) - set(modes)
            if unknown:
                raise ValueError(f"pooling override names unknown tables {sorted(unknown)}; "
                                 f"tables are {self._table_names}")
            modes.update(pooling)
        elif pooling is not None:
            raise TypeError(f"pooling must be a str, a dict of table name to str, or None, "
                            f"got {type(pooling).__name__}")
        for name, mode in modes.items():
            if mode not in nve_ops.POOLING_MODES:
                raise ValueError(f"Table {name!r}: pooling must be one of "
                                 f"{nve_ops.POOLING_MODES}, got {mode!r}")
        table_types = [int(nve_ops.pooling_type_from_mode(modes[name], self.is_weighted))
                       for name in self._table_names]
        return [table_types[t] for t in self._feature_tables]

    def forward(self, values: torch.Tensor, offsets: torch.Tensor,
                per_sample_weights: Optional[torch.Tensor] = None,
                pooling: Optional[Union[str, dict[str, str]]] = None) -> torch.Tensor:
        """Looks up and pools every feature.

        Args:
            values: int64 [N] keys, feature-major.
            offsets: int64 [F * B + 1] CSR bag offsets, feature-major.
            per_sample_weights: float32/float16 [N]; required iff is_weighted.
            pooling: overrides the tables' pooling for this call: one mode for all tables, or
                {table_name: mode} for some of them.

        Returns:
            [B, total_dim] tensor of the tables' output dtype.
        """
        self._check_inputs(values, offsets)
        if self.is_weighted != (per_sample_weights is not None):
            raise ValueError("per_sample_weights is required iff the collection is_weighted "
                             f"(is_weighted={self.is_weighted})")
        if per_sample_weights is not None:
            _check_weights_tensor(per_sample_weights)
            _check_device(per_sample_weights, "per_sample_weights", self.device)
            torch._check(per_sample_weights.size(0) == values.size(0),
                         lambda: "per_sample_weights must have one element per key")
        return torch.ops.nve_ops.collection_lookup_pooled(
            self.marker_tensor, values, offsets, per_sample_weights,
            self._pooling_types(pooling), self.total_dim, self.dtype_tag)


class NVEmbeddingCollection(_NVCollectionBase):
    """Unpooled lookup of several NVE tables in one op (~ torchrec.EmbeddingCollection).

    forward returns one [N_f, length_per_key[f]] tensor per feature (feature_names order), where
    N_f is the number of keys of feature f.

    Args:
        tables: one NVEmbeddingConfig per table.
        device: the collection's device ('cuda[:i]' or 'cpu'); every table lives there.
        optimize_for_training: must be False; collections are inference-only.
        id: identifier in exported metadata (like NVEmbedding's id); defaults to a unique value.
        config: how the tables run (exported with the collection):
            serialize: run the tables one after another on the caller thread instead of on NVE's
                thread pool. Default False.
    """

    def __init__(self, tables: list[NVEmbeddingConfig], *, device: Optional[torch.device] = None,
                 optimize_for_training: bool = False, id: Optional[int] = None,
                 config: Optional[dict] = None):
        super().__init__(tables, bags=False, device=device,
                         optimize_for_training=optimize_for_training, id=id, config=config)

    def forward(self, values: torch.Tensor, offsets: torch.Tensor) -> list[torch.Tensor]:
        """Looks up every feature's keys.

        Args:
            values: int64 [N] keys, feature-major.
            offsets: int64 [F * B + 1] CSR offsets, feature-major (only the feature boundaries
                offsets[f * B] are used).
        """
        self._check_inputs(values, offsets)
        return torch.ops.nve_ops.collection_lookup(
            self.marker_tensor, values, offsets, self.length_per_key, self.dtype_tag)
