# Python API

The NV Embedding Cache SDK provides PyTorch-like wrappers for easy integration with Python code.
The wrappers NVEmbedding and NVEmbeddingBag aim to mimic the PyTorch modules [torch.nn.Embedding](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html) and [torch.nn.EmbeddingBag](https://pytorch.org/docs/stable/generated/torch.nn.EmbeddingBag.html) respectively.

Note: `NVEmbeddingBag` offsets always follow torch's `include_last_offset=True` convention — `num_bags + 1` entries, starting at 0 and ending with a trailing sentinel equal to `len(input)`. torch-default offsets (no sentinel) are rejected.

## Installation 

```console
     pip install .
```

## Quick Start
First, import the nve_layers and nve modules

```python
    import torch
    import pynve.nve as nve
    import pynve.torch.nve_layers as nve_layers
```

Create an Embedding with 10 million vectors stored the on CPU and 1 MB of cache on GPU 
```python
    weight_init = torch.randn(10*1024*1024, 1, dtype=torch.float32)
    embedding = nve_layers.NVEmbedding(num_embeddings=10*1024*1024, 
                                        embedding_size=1, 
                                        data_type=torch.float32, 
                                        layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=1024*1024,
                                        weight_init=weight_init)
```

Perform a lookup
```python
    keys = torch.Tensor([1,2,1000]).to(torch.int64).to(device='cuda')
    emb = embedding(keys)
```
See [../samples/pytorch/simple_sample/](../samples/pytorch/simple_sample/) for full code.

## Overview
The nve_layers module creates a [torch.nn.module](https://pytorch.org/docs/stable/generated/torch.nn.Module.html) like interface that wraps around the python bindings to the NV Embedding Cache SDK C++ API.
The two operations [NVEmbedding](../python/pynve/torch/nve_layers.py) and [NVEmbeddingBag](../python/pynve/torch/nve_layers.py) are controlled by the `LayerType` enum:

| LayerType | Storage | GPU cache | Use case |
|-----------|---------|-----------|----------|
| `GPULayer` | GPU memory | — | All data fits on GPU |
| `LinearUVM` | UVM / host memory | yes | Large tables, GPU cache required |
| `Hierarchical` | Remote parameter server (+ optional host cache) | yes | Distributed / very large tables; user supplies a PS |
| `HostLayer` | CPU host memory | — | CPU-only inference; no GPU required |

nve_ops module provides functional like interface and autograd functionality for training. It isn't generally advised to use this interface directly

nve_tensors module provides wrappers to Torch tensors whose storage is backed by a cache hierarchy.

## Layer Configuration

`NVEmbedding` and `NVEmbeddingBag` accept an optional `config` dictionary for lower-level layer and GPU-table tuning:

```python
embedding = nve_layers.NVEmbedding(
    num_embeddings,
    embedding_size,
    torch.float32,
    nve_layers.LayerType.LinearUVM,
    gpu_cache_size=gpu_cache_size,
    config={
        "logging_interval": 1000,
        "kernel_mode": 0,
        "kernel_mode_value_1": 0,
        "kernel_mode_value_2": 0,
        "max_modify_size": 1 << 20,
    },
)
```

`max_modify_size` limits the number of insert/update/accumulate entries handled in one modify operation. Leaving it unset uses the table default.

`default_embedding` (a 1-D tensor of `embedding_size` elements in the layer's dtype; for a quantized layer, one raw stored row of `row_bytes` uint8/int8 values) sets the vector returned for keys missing from the table on HostLayer/Hierarchical. It defaults to zeros (note torch.nn.Embedding raises for out-of-range keys instead); pass an empty list (`[]`) to disable the miss fill entirely, leaving missed rows undefined. Other layer types reject a non-empty value.

`disable_threadpool` (HostLayer only, default `False`) runs each lookup on the calling thread instead of handing it to the shared NVE thread pool.

### Offset checking

`NVEmbeddingBag(..., bounds_check_mode=...)` (stored as `config["bounds_check_mode"]`) sets what a
pooled forward does about a malformed bag `b`, one without `0 <= offsets[b] <= offsets[b + 1] <= len(input)`:

| Mode | Behavior |
|------|----------|
| `"none"` (default) | No check. LinearUVM, Hierarchical, HostLayer and rowwise-quantized GPULayer pooling clamp a bad bag (below). **Float16/float32 GPULayer pooling does not clamp: malformed offsets are undefined behavior and can make it read out of bounds.** Use `"warning"` or `"fatal"` if the offsets aren't trusted. |
| `"warning"` | Check every bag, log the first malformed lookup (once per layer), and pool with the offsets clamped. |
| `"fatal"` | Check every bag and raise `RuntimeError`, naming the first bad bag. |

Clamping pools bag `b` over `[s, e)` with `s = clamp(offsets[b], 0, N)` and
`e = clamp(offsets[b + 1], s, N)`, where `N = clamp(offsets[-1], 0, len(input))` is the trailing
sentinel bounded by the input:

| Malformed bag | Pools |
|---------------|-------|
| Decreasing (`offsets[b + 1] < offsets[b]`) | Nothing: zeros for sum and mean, like an empty bag in `torch.nn.EmbeddingBag` |
| Overlong (`offsets[b + 1] > N`) | The keys up to `N`; mean divides by that count |
| Negative start | The keys from 0, so it can overlap earlier bags |
| Start past `N` | Nothing: zeros |

HostLayer pooling also requires `offsets[0] == 0` and `offsets[-1] == len(input)`, and raises otherwise in every mode.

Backward has no clamped recovery: it requires every bag to be well-formed and the offsets to cover the
input exactly (`offsets[0] == 0`, `offsets[-1] == len(input)`). Under `"warning"` and `"fatal"`, backward checks this and raises `RuntimeError`. Under `"none"` it doesn't check, and malformed offsets are undefined behavior in backward.

On CUDA a check costs a small kernel, an 8-byte copy and a stream synchronization per forward;
on CPU a loop over the offsets. `"none"` runs nothing. The mode is saved with exports and can be
changed at load time (see [Load-time layer overrides](#load-time-layer-overrides)).

The check runs in the Python binding, before the lookup reaches the C++ embedding layer. The C++
layers (and the C API) don't check offsets; they clamp them as in `"none"`, with the same float
GPULayer exception. C++ callers that want a check can run `nve::OffsetChecker`
(`include/offset_checker.hpp`) on the offsets and pass the ones it returns to `lookup`.

## Quantized Storage (Inference)

`data_type` accepts either `torch.float32` / `torch.float16` or a quantized `nve.DataType_t` storage type. Each stored row holds `embedding_size` codes followed by per-row or per-group parameters in the precision named by the suffix:

| `data_type` | Stored row | `row_bytes` | `forward()` dtype | Decoded value |
|---|---|---|---|---|
| `QInt8RowwiseF32` | int8 codes, fp32 scale | D + 4 | `torch.float32` | `q * scale` |
| `QInt8RowwiseF16` | int8 codes, fp16 scale | D + 2 | `torch.float16` | `q * scale` |
| `QUint8RowwiseF32` | uint8 codes, fp32 scale, fp32 offset | D + 8 | `torch.float32` | `q * scale + offset` |
| `QUint8RowwiseF16` | uint8 codes, fp16 scale, fp16 offset | D + 4 | `torch.float16` | `q * scale + offset` |
| `QInt4Group32F16` | 4-bit codes, fp16 scale per 32 values | 18 * D / 32 | `torch.float16` | `(q - 7) * scale` |
| `QInt4Group32F32` | 4-bit codes, fp32 scale per 32 values | 20 * D / 32 | `torch.float32` | `(q - 7) * scale` |
| `QInt4Group16F16` | 4-bit codes, fp16 scale per 16 values | 10 * D / 16 | `torch.float16` | `(q - 7) * scale` |
| `QInt4Group16F32` | 4-bit codes, fp32 scale per 16 values | 12 * D / 16 | `torch.float32` | `(q - 7) * scale` |

`QUint8RowwiseF32` / `QUint8RowwiseF16` match FBGEMM's fused 8-bit rowwise layouts (`FloatToFused8BitRowwiseQuantized`, `FloatToFusedNBitRowwiseQuantizedSBHalf(bit_rate=8)`), so such tables can be passed directly.

```python
import pynve.nve as nve
from pynve.torch.nve_dtypes import quantize_rowwise

qtype = nve.DataType_t.QUint8RowwiseF16
rows = quantize_rowwise(float_weights, qtype)       # uint8 [num_embeddings, row_bytes]
bag = nve_layers.NVEmbeddingBag(num_embeddings, embedding_size, qtype,
                                nve_layers.LayerType.LinearUVM, "sum",
                                gpu_cache_size=gpu_cache_size,
                                weight_init=rows, optimize_for_training=False)
out = bag(keys, offsets)                            # torch.float16 [num_bags, embedding_size]
bag.update(keys, quantize_rowwise(new_values, qtype))
```

* The rowwise types work with all layer types. The `QInt4Group*` types work only for `NVEmbedding` lookups on GPULayer and LinearUVM, need an `embedding_size` that is a multiple of the group size, and are packed with `nve_dtypes.quantize_int4_group`. Lookups and every pooling mode return decoded rows in the type's float precision; storage, caches and the parameter server keep the compact rows.
* GPULayer, LinearUVM and Hierarchical (through its GPU cache) need an even `embedding_size`; HostLayer accepts any width.
* `weight_init`, `update`, `insert`, `config["default_embedding"]`, `NVEParameterServer.insert` and `SimpleInitializer(init_tensor=...)` take raw stored rows: a contiguous uint8/int8 tensor whose last dimension is `layer.row_bytes`. Float tensors are rejected rather than quantized implicitly. `quantize_rowwise` is a convenience; rows from any producer that follows the layout above are accepted. `NVEParameterServer.load_from_file` reads uint8 `.npy` files of raw rows.
* Export metadata records the storage type by name (e.g. `"quint8_rowwise_f16"`); float layers keep writing `"float32"` / `"float16"`.

## Using a Parameter Server
To use the parameter server API, users are expected to implement the Table Interface defined in [table.hpp](../include/table.hpp) and provide a Python binding to it. See the [custom remote plugin](../samples/common/custom_remote_plugin/src/custom_remote_table.cpp) and [custom remote PS export sample](../samples/pytorch/export_sample/custom_remote_ps_export.py) for examples.

Once a python binding to an implementation of nve::Table is available, creating an "Embedding Layer" with parameter server is simple.
```python
    embedding = nve_layers.NVEmbedding(num_embeddings=10*1024*1024, 
                                        embedding_size=1, 
                                        data_type=torch.float32, 
                                        layer_type=nve_layers.LayerType.Hierarchical, gpu_cache_size=1024*1024,
                                        storage=binding_to_remote_ps)
```

Alternatively, `NVEParameterServer` (in [nve_ps.py](../python/pynve/torch/nve_ps.py)) can construct the parameter server from any table plugin shared object. The plugin is selected by `plugin_name` (the `.so` name or path), `factory_config` contains **plugin-specific factory options only**, and `table_config` configures the produced table. See [plugins.md](plugins.md) for the plugin system documentation.

```python
    from pynve.torch.nve_ps import NVEParameterServer

    ps = NVEParameterServer(num_embeddings=10*1024*1024,
                            embedding_size=128,
                            data_type=torch.float32,
                            plugin_name="libnve-plugin-redis.so",
                            factory_config={"address": "localhost:7000"},
                            table_config={"num_partitions": 16})
```
## Host Layer (CPU Inference)

`LayerType.HostLayer` stores all embedding vectors in CPU host memory with no GPU cache. It is
intended for inference pipelines that cannot or do not want to use a GPU.

```python
embedding = nve_layers.NVEmbedding(
    num_embeddings=10*1024*1024,
    embedding_size=128,
    data_type=torch.float32,
    layer_type=nve_layers.LayerType.HostLayer,
    optimize_for_training=False,   # required — HostLayer is inference-only
    device=torch.device("cpu"),    # optional; defaults to the current CUDA device
)
```

When `device='cpu'` is passed, keys and outputs are CPU tensors. When a CUDA device is used
(the default), keys must be on that device and the output is returned there; the lookup itself
runs on the host and the result is copied back.

To use C++-managed host memory instead of auto-allocating a pinned PyTorch tensor, pass a
`HostMemBlock` as the `storage` argument:

```python
import pynve.nve as nve

memblock = nve.HostMemBlock(
    row_size=128,           # embedding_size
    num_embeddings=10*1024*1024,
    dtype=nve.DataType_t.Float32,
)
embedding = nve_layers.NVEmbedding(
    num_embeddings=10*1024*1024,
    embedding_size=128,
    data_type=torch.float32,
    layer_type=nve_layers.LayerType.HostLayer,
    optimize_for_training=False,
    storage=memblock,
)
```

**Constraints:**
- `optimize_for_training=False` is required; HostLayer does not support gradient computation.
- Both `NVEmbedding` and `NVEmbeddingBag` support `HostLayer`; pooled lookups (`sum`/`mean`, optionally weighted via `per_sample_weights`) run on CPU threads.
- If providing a custom `storage` memblock, it must be host-accessible: `HostMemBlock`, `ManagedMemBlock`, or a `UserMemBlock` wrapping a pinned tensor. `NVL`, `MPI` and device `LinearMemBlock`s are rejected.
- Keys outside the table return the `default_embedding` config value — zeros unless configured (torch.nn.Embedding raises instead).

## Embedding Collections

`NVEmbeddingBagCollection` and `NVEmbeddingCollection` (in
[pynve.torch.nve_layer_collections](../python/pynve/torch/nve_layer_collections.py)) group several NVE tables
and look them up **concurrently in a single op**, modeled on TorchRec's `EmbeddingBagCollection`
and `EmbeddingCollection`. Under eager mode, `torch.export` or AOTInductor, each table runs on
its own private CUDA stream (forked from and joined back to the caller's stream), so independent
tables overlap instead of serializing as separate per-layer ops would. Tables that wait on the host
(LinearUVM, Hierarchical, HostLayer, or any table with offset checking) run on NVE's default
thread pool, the same pool the tables use for their own host work; GPULayer tables only enqueue
device work and are launched from the calling thread.

Each table is described by a config whose storage fields mirror the `NVEmbedding` constructor
(`data_type`, `layer_type`, `gpu_cache_size`, `host_cache_size`, `storage`, `weight_init`,
`config`):

```python
from pynve.torch.nve_layer_collections import (NVEmbeddingBagCollection, NVEmbeddingBagConfig,
                                        NVEmbeddingCollection, NVEmbeddingConfig)
from pynve.torch.nve_layers import LayerType

ebc = NVEmbeddingBagCollection(
    tables=[
        NVEmbeddingBagConfig(name="user", num_embeddings=10_000_000, embedding_dim=64,
                             feature_names=["user_id", "friend_ids"],
                             layer_type=LayerType.LinearUVM, gpu_cache_size=256 << 20,
                             pooling="sum"),
        NVEmbeddingBagConfig(name="item", num_embeddings=100_000, embedding_dim=32,
                             layer_type=LayerType.GPULayer, pooling="mean"),
    ],
    device="cuda:0",
)
```

| Config field | Meaning |
| --- | --- |
| `name` | Table name; unique within the collection |
| `num_embeddings`, `embedding_dim` | Table shape |
| `feature_names` | Features looked up in this table (default `[name]`); a feature belongs to one table only |
| `pooling` (bag configs only) | Default pooling, `"sum"` or `"mean"` |
| `bounds_check_mode` (bag configs only) | The table's offset check, as `NVEmbeddingBag`'s (default `"none"`) |
| others | As the matching `NVEmbedding` argument |

Collection arguments: `tables`, `device` (`"cuda[:i]"` or `"cpu"`; every table lives there),
`is_weighted` (bag collection only), `optimize_for_training` (must be
`False`), `id`, and `config`, a dict of how the tables run (exported with the collection):

| Collection config | Meaning |
| --- | --- |
| `serialize` | `True` runs the tables one after another on the calling thread instead of on NVE's thread pool; device work still overlaps on the private streams. Default `False` |

All tables must share one output dtype. Tables are available as `collection.embeddings[name]`.

### Inputs

Inputs are flat and **feature-major**, the layout of a TorchRec `KeyedJaggedTensor`'s
`values()` / `offsets()`. Features are ordered as `collection.feature_names` (tables in
declaration order, then each table's `feature_names`). With `F` features and batch size `B`:

- `values`: int64 `[N]`, all keys of feature 0, then feature 1, ...
- `offsets`: int64 `[F * B + 1]` CSR offsets into `values`, also feature-major, with the trailing
  sentinel `N`. Bag `b` of feature `f` is `values[offsets[f*B + b] : offsets[f*B + b + 1]]`.

Both must be contiguous and on the collection's device.

### NVEmbeddingBagCollection

```python
out = ebc(values, offsets)                                   # [B, ebc.total_dim]
out = ebc(values, offsets, pooling="mean")                   # override every table for this call
out = ebc(values, offsets, pooling={"item": "sum"})          # override some tables
out = wbc(values, offsets, per_sample_weights=weights)       # is_weighted=True collections
```

The output is one `[B, total_dim]` tensor; feature `f` occupies columns
`offset_per_key[f] : offset_per_key[f + 1]`, which is the column layout of a TorchRec
`KeyedTensor` (`length_per_key` holds each feature's width). `per_sample_weights` (float32 or
float16, one per key) is required if and only if the collection was built with `is_weighted=True`.

#### Offset checking

The feature boundaries (`offsets[f*B]`) are always checked. Each table then checks the bags of
its features with its own `bounds_check_mode` (set per table in `NVEmbeddingBagConfig`, see
[Offset checking](#offset-checking)), against the feature's keys. An error names the feature and
the bag within it, e.g. `feature 0: malformed offsets: bag 1 spans ...`.

### NVEmbeddingCollection

```python
ec = NVEmbeddingCollection(tables=[NVEmbeddingConfig(name="t0", num_embeddings=1000,
                                                     embedding_dim=16)], device="cuda")
outs = ec(values, offsets)    # list, one [N_f, length_per_key[f]] tensor per feature
```

Only the feature boundaries `offsets[f * B]` are used; each feature's keys are looked up
unpooled.

### Notes

- Collections are **inference-only**.
- A failure in one table does not abort the others: every table finishes, then the op raises.
  If several tables fail, each error is logged and the raised error lists them all.
- `.to()` does not move a collection, as with `NVEmbedding`.
- When exporting with dynamic shapes, give `offsets` its **own** `Dim` rather than one derived
  from `values` or the batch size (e.g. `F * batch + 1`): AOTInductor inverts derived dims in
  floating point and can get the batch size wrong by one. The op checks
  `offsets.size(0) == F * B + 1` at run time.

  ```python
  dynamic_shapes = {
      "values": {0: torch.export.Dim("num_values", min=2, max=1 << 20)},
      "offsets": {0: torch.export.Dim("num_offsets", min=2 * F + 1, max=1 << 20)},
  }
  export_aot(model, (values, offsets), "save_dir/", dynamic_shapes=dynamic_shapes)
  ```

## Multi Device
NV Embedding Cache takes PyTorch's approach to multi-device usage. Users should specify the device where the layer resides. Users should ensure all input tensors are on the same device as the layer (or accessible from the layer's device) when calling forward.
There is no need to set the device context as the underlying implementation handles this automatically.

## Inference Sample

A sample that shows usage of inferencing with NVEmbedding
usage:
```inference_sample.py --batch-size 1024 --hotness 32 --num-iterations 1000 --cache-size 1024 --data-type float32```

this will run an inference for a 1000 iterations each of 1024 bags of 32 keys using linearUVM with a cache of size 1024 bytes.
See [inference_sample.py](../samples/pytorch/inference_sample/inference_sample.py)

## Loading Checkpoint
Loading a dcp checkpoint is straightforward. When calling dcp.load, the user is required to supply a map from a saved tensor name to NVEmbedding.weight.
Special consideration is required when loading into a multi-process environment with "Distributed Memblock"; since all processes share the same NVEmbedding.weight underlying physical memory, only one rank should load the tensor (usually rank 0).
See [load_sample.py](../samples/pytorch/load_checkpoint_sample/load_sample.py)

## Note on PyTorch Versions

PyTorch integration uses the LibTorch Stable ABI, which is only available since PyTorch 2.10.
`pip install .` uses build isolation and typically installs the latest stable PyTorch from PyPI to build against.
If the locally installed PyTorch version is older than 2.10, you may encounter an import error when importing `pynve.nve`, as it links against `libnve-torch-ops.so` by default.

To work around this, install without torch bindings:
```bash
PYNVE_DISABLE_TORCH_BINDINGS=1 pip install .
```

This uses the legacy Python API path. Embedding lookups and training work normally, but exporting via `torch.export` or AOTInductor will not be available.

## Torch Binding and AOT Export

The torch binding exposes NVEmbedding / NVEmbeddingBag as registered PyTorch custom ops
(`torch.ops.nve_ops.embedding_lookup` and `embedding_lookup_with_pooling`; collections use
`collection_lookup` and `collection_lookup_pooled`). This lets a model
containing NVE layers be captured with [`torch.export`](https://pytorch.org/docs/stable/export.html)
and compiled with [AOTInductor](https://pytorch.org/docs/stable/torch.compiler_aot_inductor.html)
for use in a C++ (or Python) inference pipeline.

The custom ops are *stateless* — the embedding storage and cache live in the C++ binding layer,
which the ops locate through an out-of-band registry. Each NVE layer carries a small per-layer
**marker tensor** (a non-persistent buffer threaded into every op call), and the registry is keyed
by that tensor's `data_ptr()`. Because pointers are unique across the host and all CUDA devices,
multiple exported models — or several instances of the same model — can coexist in one process
without colliding.

### Export

```python
from pynve.torch.nve_export import export, export_aot

# torch.export only (Python replay / debugging)
export(model, (example_keys,), "save_dir/")

# AOTInductor-compiled package (for C++ or Python AOT inference)
export_aot(model, (example_keys,), "save_dir/")
```

Both write `model.pt2`, `metadata.json`, and one weight file per memblock-backed storage resource under `save_dir/weights/`.

### Load (Python)

```python
from pynve.torch.nve_export import load, load_aot

# Non-AOT (torch.export) — returns a ready-to-call module
module, layers = load("save_dir/")
out = module(keys)

# AOTInductor package
loader, layers = load_aot("save_dir/")
out = loader.run([keys])[0]
```

> **Keep `layers` alive for the duration of all inference**

### Inference in C++

Construct the `AOTIModelPackageLoader`, then hand it to `nve::LayerDirectory`, which recreates the
layers and wires their markers into the package. See
[samples/cpp_inference/](../samples/cpp_inference/) for the full program.

```cpp
auto loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
    save_path + "/model.pt2");
auto resources = std::make_shared<nve::ResourceDirectory>();
nve::LayerDirectory dir(save_path, *loader, device_index, resources);
auto outputs = loader->run({keys});
loader.reset();  // before dir releases its marker tensors
```

`LayerDirectory` also rebuilds any embedding collections from `metadata.json` and binds their
markers; `dir.collections()` lists them. A collection model takes `(values, offsets)` as inputs
rather than keys: `loader->run({values, offsets})` (see `nve_inference --collection`).

### Load-time layer overrides

Pass `LayerConfigOverrides` to tune layers without changing the export. Patches support
`gpu_cache_size`, `host_cache_size`, `optimize_for_training`, and individual fields inside
`config` (`logging_interval`, `kernel_mode`, `kernel_mode_value_1`, `kernel_mode_value_2`,
`max_modify_size`, `default_row_index`, `default_embedding`, `disable_threadpool`, and
`bounds_check_mode`).

Precedence is **exported settings → defaults → per-layer patch**. Per-layer keys must match
the exported `module_path` exactly; `""` addresses a root embedding. Unspecified fields are
preserved, nested `config` fields merge individually, and arrays replace whole values.
Explicit `0`, `false`, and empty arrays are preserved; normal layer validation still applies.
Unknown paths, unsupported knobs, wrong types, and null values are rejected before resources
are created. Shape, dtype, layer identity/type, and storage references cannot be overridden.
Legacy exports are also supported.

Each patch is validated against its target layer type. Defaults must be supported by
every exported layer; use per-layer patches for knobs that apply only to some layers.
Unsupported knobs are rejected even when their value is `0`, `false`, or an empty array.

| Override | Supported layer types |
| --- | --- |
| `gpu_cache_size` | LinearUVM, Hierarchical |
| `host_cache_size` | Hierarchical |
| `optimize_for_training`, `config.logging_interval` | All (HostLayer remains inference-only) |
| `config.bounds_check_mode` | All |
| `config.kernel_mode`, `config.kernel_mode_value_1`, `config.kernel_mode_value_2` | LinearUVM |
| `config.max_modify_size` | LinearUVM, Hierarchical |
| `config.default_row_index` | LinearUVM, GPULayer |
| `config.default_embedding` | HostLayer, Hierarchical |
| `config.disable_threadpool` | HostLayer |

```python
from pynve.torch.nve_export import LayerConfigOverrides, load

overrides = LayerConfigOverrides(
    defaults={"config": {"logging_interval": 1000}},
    per_layer={
        "user_embedding": {"gpu_cache_size": 256 << 20,
                           "config": {"max_modify_size": 4096}},
        "item_embedding": {"gpu_cache_size": 1 << 30,
                           "host_cache_size": 8 << 30,
                           "config": {"logging_interval": -1}},
    },
)
module, layers = load("save_dir/", overrides=overrides)
# load_aot and load_nve_layers accept the same overrides argument.
```

```cpp
nve::LayerConfigOverrides overrides;
overrides.defaults = {{"config", {{"logging_interval", 1000}}}};
overrides.per_layer = {
    {"user_embedding", {{"gpu_cache_size", 256ULL << 20},
                        {"config", {{"max_modify_size", 4096}}}}},
    {"item_embedding", {{"gpu_cache_size", 1ULL << 30},
                        {"host_cache_size", 8ULL << 30},
                        {"config", {{"logging_interval", -1}}}}}
};
nve::LayerDirectory dir(save_path, *loader, device_index, resources, overrides);
```

This replaces `gpu_cache_size_override`. To migrate a global cache override, put
`gpu_cache_size` in `overrides.defaults` (Python) or `LayerConfigOverrides::defaults` (C++)
if all exported layers support it; otherwise set it only on the applicable per-layer patches.
Choose knobs appropriate to each layer type: GPU cache sizes apply to LinearUVM/Hierarchical,
and host cache sizes apply to Hierarchical.
For HostLayer, `{"config": {"disable_threadpool": true}}` runs lookups on the caller thread;
set it in a per-layer patch to choose which host layers bypass the thread pool.

### Shared storage & resources

Several layers can share one backing store (an `NVLMemBlock`/`MemBlock` or a remote PS) —
each layer is just a cache interface onto it. To preserve this across export/load, `metadata.json`
normalizes storage into a top-level `resources` section; layers reference it by key
rather than inlining a copy:

```json
{
  "version": 3,
  "resources": {
    "remote_ps": { "ps-<id>": { "...export_config()..." } },
    "memblocks": { "mb-<id>": { "type": "NVL", "row_elements": 128, "num_rows": 1000000, "dtype": "float32" } }
  },
  "layers": [
    { "id": 0, "module_path": "emb_a", "layer_type": "Hierarchical", "storage_ref": "ps-<id>", "config": { ... }, ... },
    { "id": 1, "module_path": "emb_b", "layer_type": "Hierarchical", "storage_ref": "ps-<id>", "config": { ... }, ... }
  ],
  "collections": [
    { "id": 2, "module_path": "sparse.ebc", "is_bag": true, "is_weighted": false,
      "tables": [ { "name": "user", "module_path": "sparse.ebc.embeddings.user", "feature_names": ["user_id"] } ] }
  ]
}
```

Resource keys are the `id()` of the shared Python object, so two layers (or two models exported
from the same process) that share a store get the same key. No device indices are serialized —
topology is resolved at load. To share across models, pass one `registry` dict:

```python
registry = {}
layers_a = load_nve_layers("model_a/", registry=registry)
layers_b = load_nve_layers("model_b/", registry=registry)   # reuses model_a's storage on key match
# resource_remap={"mb-A": "mb-B"} aliases a file key to an existing registry entry
```

In C++, share by passing one `nve::ResourceDirectory` to multiple `LayerDirectory` instances.

### Load-time device topology (C++)

The `LayerDirectory` constructor takes an optional `nve::TopologyMap`
(`std::map<resource_id, std::vector<int>>`) mapping a resource key to its devices. For an NVL block
this is the GPU span; for any other block it's a single-element device list. Resources absent from
the map default to: **NVL** → all devices, **Host** → CPU, **everything else** → the load
`device_index`.

```cpp
nve::TopologyMap topo{{"mb-<id>", {0, 1, 2, 3}}};   // pin this NVL block to GPUs 0–3
nve::LayerDirectory dir(save_path, *loader, device_index, resources, /*overrides=*/{}, topo);
```

### Notes

1. **Runtime constant folding is required for the AOTI path.** `export_aot` sets
   `aot_inductor.use_runtime_constant_folding=True` for you. If you compile a package by hand with
   `torch._inductor.aoti_compile_and_package`, you must set it as well — otherwise the marker
   constants are folded inline and `get_constant_fqns()` returns empty. In that case the markers
   cannot be wired in: `load_aot` raises `RuntimeError` ("AOTI package exposes no updatable
   constants"), and the `nve::LayerDirectory` constructor fails the same check (`NVE_CHECK_`).
2. **Re-apply markers after a constant-buffer swap.** If NVE layers are embedded in a larger model
   that hot-swaps weights via `swap_constant_buffer` (preceded by an inactive-buffer rebuild), the
   marker constant is overwritten; call `rebind_markers(loader, layers)` (Python) or
   `dir.rebind_markers(loader)` (C++) afterward. Standalone NVE deployment never needs this.
