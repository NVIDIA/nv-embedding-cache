#!/usr/bin/python
#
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

import sys
import os
import argparse
# Workaround to import the python sample
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f"{dir_path}/../../samples/pytorch")
import pytorch_samples_common as common
import pynve.torch.nve_layers as nve_layers
import pynve.nve as nve
import pynve.torch.nve_ps as nve_ps
import nvtx
import pytest
import threading
import gc
import torch
from conftest import requires_nvhm, make_layer, make_nvhm_ps

def build_key(batch, hotness, alpha, N):
    ret = common.PowerLaw(1, N, alpha, hotness*batch)
    return ret

def loop(layer, key_set, offsets, results, target, *, inference_only: bool = False, use_multi_stream: bool = False):
    #note currently works with optimizers who have no state you can configure parameters per layer
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    loss = torch.nn.MSELoss()
    for keys in key_set:
        if use_multi_stream:
            stream = torch.cuda.Stream()
            torch.cuda.set_stream(stream)

        if offsets != None:
            output = layer(keys, offsets)
        else:
            output = layer(keys)
        if not inference_only:
            l1 = loss(output, target)
            l1.backward()
            optimizer.step()
            optimizer.zero_grad()
        if results != None:
            results.append(output)

def functional(quiet : bool, data_type : torch.dtype, device : torch.device = torch.device("cuda")):
    num_embeddings = 10000
    embed_size = 2
    cache_size = 128*1024*1024
    # create a regular embedding layer for reference
    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, dtype=data_type, sparse=True, device=device)

    # create the NVHM PS seeded from the reference weights
    nvhm_ps = make_nvhm_ps(emb_layer.weight)

    # create nv emb layer wrapping the nvHashMap as PS
    nv_nvhm_ps_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.Hierarchical, gpu_cache_size=cache_size, storage=nvhm_ps, device=device)

    # create a uvm backed nv emb layer
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, storage=None, weight_init=emb_layer.weight, device=device)

    # create nv emb gpu layer
    nv_gpu_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.GPULayer, storage=None, weight_init=emb_layer.weight, device=device)

    # from here the interface should be same for all layers as demonstrated by the loop function

    num_steps = 5
    nvhm_ps_res = []
    torch_res = []
    uvm_res = []
    gpu_res = []
    
    keys = torch.tensor([5, 4, 3, 100, 1024, 6], dtype=torch.int64, device=device)
    target = torch.randn(torch.numel(keys), embed_size, dtype=data_type, device=device)
    loop(emb_layer, [keys], None, torch_res, target)
    loop(nv_nvhm_ps_emb_layer, [keys], None, nvhm_ps_res, target)
    loop(nv_uvm_emb_layer, [keys], None, uvm_res, target)
    loop(nv_gpu_emb_layer, [keys], None, gpu_res, target)


    with nvtx.annotate("torch emb", color="green"):
        loop(emb_layer, [keys]*num_steps, None, torch_res, target)
    with nvtx.annotate("nvhm ps emb", color="green"):
        loop(nv_nvhm_ps_emb_layer, [keys]*num_steps, None, nvhm_ps_res, target)
    with nvtx.annotate("uvm emb", color="green"):
        loop(nv_uvm_emb_layer, [keys]*num_steps, None, uvm_res, target)
    with nvtx.annotate("gpu emb", color="green"):
        loop(nv_gpu_emb_layer, [keys]*num_steps, None, gpu_res, target)
    if not quiet:
        for nvhm_ps_output, uvm_output, torch_output, gpu_output in zip(nvhm_ps_res, uvm_res, torch_res, gpu_res):
            print(f"torch_output={torch_output}")
            print(f"nvhm_ps_output={nvhm_ps_output}")
            print(f"uvm_output={uvm_output}")
            print(f"gpu_output={gpu_output}")
            print("==========================================")
    return nvhm_ps_res, uvm_res, torch_res, gpu_res

def functional_bag(quiet : bool, data_type : torch.dtype, device : torch.device = torch.device("cuda")):
    num_embeddings = 10000
    embed_size = 2
    cache_size = 128*1024*1024
    # create a regular embedding layer for reference
    emb_layer = torch.nn.EmbeddingBag(num_embeddings, embed_size, sparse=True, mode='sum', dtype=data_type, include_last_offset=True, device=device)

    # TRTREC-47 pooling is not enabled yet for PS
    # See functional() for how to test with PS based on NVHM
    
    # create a uvm backed nv emb layer
    nv_uvm_emb_layer = nve_layers.NVEmbeddingBag(num_embeddings, embed_size, data_type, nve_layers.LayerType.LinearUVM, mode='sum', gpu_cache_size=cache_size, storage=None, weight_init=emb_layer.weight, device=device)

    # create nv emb layer wrapping the PS
    nv_gpu_emb_layer = nve_layers.NVEmbeddingBag(num_embeddings, embed_size, data_type, nve_layers.LayerType.GPULayer, mode='sum', storage=None, weight_init=emb_layer.weight, device=device)

    # from here the interface should be same for all layers as demonstrated by the loop function
    num_steps = 5
    # TRTREC-47 pooling is not enabled yet for PS
    ps_res = []
    torch_res = []
    uvm_res = []
    gpu_res = []
    num_keys = 6
    target = torch.randn(2, embed_size, dtype=data_type, device=device)
    keys = torch.tensor([5, 4, 3, 100, 1024, 6], dtype=torch.int64, device=device)
    offsets = torch.tensor([0,3,6], dtype=torch.int64, device=device)
    loop(nv_uvm_emb_layer, [keys], offsets, uvm_res, target)
    loop(emb_layer, [keys], offsets, torch_res, target)
    loop(nv_gpu_emb_layer, [keys], offsets, gpu_res, target)
    # TRTREC-47 pooling is not enabled yet for PS
    #loop(nv_ps_emb_layer, [keys], offsets, ps_res, target)

    with nvtx.annotate("torch emb", color="green"):
        loop(emb_layer, [keys]*num_steps, offsets, torch_res, target)
    # TRTREC-47 pooling is not enabled yet for PS
    #with nvtx.annotate("ps emb", color="green"):    
    #    loop(nv_ps_emb_layer, [keys]*num_steps, offsets, ps_res, target)
    with nvtx.annotate("uvm emb", color="green"):
        loop(nv_uvm_emb_layer, [keys]*num_steps, offsets, uvm_res, target)
    with nvtx.annotate("gpu emb", color="green"):
        loop(nv_gpu_emb_layer, [keys]*num_steps, offsets, gpu_res, target)
    if not quiet:
        # TRTREC-47 pooling is not enabled yet for PS
        #for ps_output, uvm_output, torch_output, gpu_output in zip(ps_res, uvm_res, torch_res, gpu_res):
        for uvm_output, torch_output, gpu_output in zip(uvm_res, torch_res, gpu_res):
            print(f"torch_output={torch_output}")
            # TRTREC-47 pooling is not enabled yet for PS
            #print(f"ps_output={ps_output}")
            print(f"uvm_output={uvm_output}")
            print(f"gpu_output={gpu_output}")
            print("==========================================")
    return ps_res, uvm_res, torch_res, gpu_res

def benchmark(data_type):    
    num_embeddings = 1000000
    embed_size = 2
    cache_size = 128*1024*1024
    
    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, dtype=data_type)
    
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, storage=None, weight_init=emb_layer.weight)

    num_steps = 25
    batch = 1024
    hotness = 32
    num_keys = batch*hotness
    target = torch.randn(num_keys, embed_size).cuda()
    print("starting to generate keys")
    key_set = [build_key(batch, hotness, 1.05, num_embeddings) for i in range(num_steps)]
    print("Done generating keys")
    uvm_res = []

    #warmup
    loop(nv_uvm_emb_layer, [key_set[0]], None, uvm_res, target)

    with nvtx.annotate("uvm emb", color="green"):
        loop(nv_uvm_emb_layer, key_set, None, uvm_res, target)


def main(args):    
    class RunMode:
        FunctionalBag="FunctionalBag"
        Functional="Functional"
        Benchmark="Benchmark"

    class DataType:
        float32="float32"
        float16="float16"

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default=RunMode.Functional, choices=[RunMode.Functional, RunMode.FunctionalBag, RunMode.Benchmark],help=f"Mode of script can be either [Default={RunMode.Functional}/{RunMode.FunctionalBag}/{RunMode.Benchmark}] ")
    parser.add_argument("--data_type", default=DataType.float32, choices=[DataType.float32, DataType.float16],help=f"Table data type can be either [Default={DataType.float32}/{DataType.float16}] ")

    # TODO: change type to the one specified from command line
    args = parser.parse_args(args)
    torch_data_type = common.data_type_to_torch_dtype(args.data_type)
    if args.mode == RunMode.Functional:
        functional(False, torch_data_type)
    elif args.mode == RunMode.Benchmark:
        benchmark(torch_data_type)
    elif args.mode == RunMode.FunctionalBag:
        functional_bag(False, torch_data_type)

############################################### TESTS ###############################################

def test_pytorch_init_linear():
    num_embeddings = 100000
    embed_size = 2
    cache_size = 128*1024*1024
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=torch.zeros(num_embeddings, embed_size, dtype=torch.float32), optimize_for_training=False)

def test_pytorch_init_gpu():
    num_embeddings = 100000
    embed_size = 2
    gpu_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.GPULayer,  weight_init=torch.zeros(num_embeddings, embed_size, dtype=torch.float32), optimize_for_training=False)

@requires_nvhm
def test_pytorch_init_hierarchical_nvhm():
    num_embeddings = 100000
    embed_size = 2
    cache_size = 128*1024*1024

    # create the NVHM PS
    nvhm_ps = nve_ps.NVEParameterServer(
            0, # Setting num_embeddings as 0 to disable eviction policy
            embed_size,
            torch.float32,
        )
    hierarchical_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.Hierarchical, gpu_cache_size=cache_size, host_cache_size=cache_size, storage=nvhm_ps, optimize_for_training=False)

@requires_nvhm
def test_set_ps_table_without_remote_raises():
    """set_ps_table on a layer created without a remote table raises instead of crashing."""
    embed_size = 16
    layer = nve.HierarchicalEmbedding(embed_size, nve.DataType_t.Float32, 1 << 20, 0, None, 0, False, 0,
                                      nve.EmbedLayerConfig())
    ps = nve_ps.NVEParameterServer(64, embed_size, torch.float32)
    with pytest.raises(RuntimeError, match="remote"):
        layer.set_ps_table(ps.parameter_server)

def test_base_binding_is_not_constructible():
    with pytest.raises(TypeError):
        nve.NVEmbedBinding(0, 16, nve.DataType_t.Float32, nve.EmbedLayerConfig())

def test_pytorch_init_hierarchical_redis():
    num_embeddings = 100000
    embed_size = 2
    cache_size = 128*1024*1024

    # create the MW PS
    mw_ps = nve_ps.NVEParameterServer(
            num_embeddings,
            embed_size,
            torch.float32,
            ps_type = nve.Redis,
            extra_params = {"plugin": {"address": "localhost:7001"}}
        )
    hierarchical_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.Hierarchical, gpu_cache_size=cache_size, host_cache_size=cache_size, storage=mw_ps, optimize_for_training=False)

def test_pytorch_init_memblock():
    num_embeddings = 100000
    embed_size = 2
    cache_size = 128*1024*1024
    memblock = nve.NVLMemBlock(num_embeddings, embed_size, common.torch_data_type_to_nve_data_type(torch.float32), [0])
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, storage=memblock, gpu_cache_size=cache_size, weight_init=torch.zeros(num_embeddings, embed_size, dtype=torch.float32), optimize_for_training=False)

@requires_nvhm
def test_pytorch_concat():
    nvhm_ps_list, uvm_list, torch_list, gpu_list = functional(True, torch.float16)
    for nvhm_ps_output, uvm_output, torch_output, gpu_output in zip(nvhm_ps_list, uvm_list, torch_list, gpu_list):
        assert all(torch.isclose(nvhm_ps_output, torch_output).tolist())
        assert all(torch.isclose(uvm_output, torch_output).tolist())
        assert all(torch.isclose(gpu_output, torch_output).tolist())

def test_pytorch_init_host():
    num_embeddings = 100000
    embed_size = 4
    # Host-resident buffer that the LinearHostTable will gather from.
    host_weight = torch.zeros(num_embeddings, embed_size, dtype=torch.float32).contiguous().pin_memory()
    memblock = nve.UserMemBlock(host_weight.data_ptr(), host_weight.nbytes)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                                   layer_type=nve_layers.LayerType.HostLayer,
                                   storage=memblock,
                                   optimize_for_training=False)
    # Keep host_weight alive on the layer instance so the memblock stays valid.
    layer._host_weight = host_weight

def test_pytorch_host_gather():
    num_embeddings = 1024
    embed_size = 8
    # row i = [i, i, ...] so the gather result is verifiable
    host_weight = (torch.arange(num_embeddings, dtype=torch.float32)
                   .unsqueeze(1).expand(num_embeddings, embed_size)
                   .contiguous().pin_memory())
    memblock = nve.UserMemBlock(host_weight.data_ptr(), host_weight.nbytes)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                                   layer_type=nve_layers.LayerType.HostLayer,
                                   storage=memblock,
                                   optimize_for_training=False)
    layer._host_weight = host_weight
    keys = torch.tensor([0, 5, 17, 256, 1023], dtype=torch.int64, device="cuda")
    out = layer(keys)
    expected = host_weight[keys.cpu()].to(device="cuda")
    assert torch.equal(out, expected)

def test_pytorch_host_update():
    num_embeddings = 256
    embed_size = 4
    host_weight = torch.zeros(num_embeddings, embed_size, dtype=torch.float32).contiguous().pin_memory()
    memblock = nve.UserMemBlock(host_weight.data_ptr(), host_weight.nbytes)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                                   layer_type=nve_layers.LayerType.HostLayer,
                                   storage=memblock,
                                   optimize_for_training=False)
    layer._host_weight = host_weight
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device="cuda")
    updates = torch.arange(1.0, 1.0 + 5 * embed_size, dtype=torch.float32, device="cuda").reshape(5, embed_size)
    layer.update(keys, updates)
    torch.cuda.current_stream().synchronize()
    out = layer(keys)
    assert torch.equal(out, updates)

def test_pytorch_host_weight_init():
    num_embeddings = 512
    embed_size = 4
    weight_init = (torch.arange(num_embeddings, dtype=torch.float32)
                   .unsqueeze(1).expand(num_embeddings, embed_size).contiguous())
    # Buffer starts zeroed; NVEmbedding should copy weight_init into it.
    host_weight = torch.zeros(num_embeddings, embed_size, dtype=torch.float32).contiguous().pin_memory()
    memblock = nve.UserMemBlock(host_weight.data_ptr(), host_weight.nbytes)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                                   layer_type=nve_layers.LayerType.HostLayer,
                                   storage=memblock,
                                   weight_init=weight_init,
                                   optimize_for_training=False)
    layer._host_weight = host_weight
    keys = torch.tensor([0, 7, 42, 511], dtype=torch.int64, device="cuda")
    out = layer(keys)
    expected = weight_init[keys.cpu()].to(device="cuda")
    assert torch.equal(out, expected)
    # And the underlying host buffer was actually populated.
    assert torch.equal(host_weight, weight_init)

def test_pytorch_host_auto_storage():
    # storage=None should auto-allocate a host-resident buffer.
    num_embeddings = 256
    embed_size = 4
    weight_init = torch.randn(num_embeddings, embed_size, dtype=torch.float32)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                                   layer_type=nve_layers.LayerType.HostLayer,
                                   weight_init=weight_init,
                                   optimize_for_training=False)
    keys = torch.tensor([0, 13, 200, 255], dtype=torch.int64, device="cuda")
    out = layer(keys)
    expected = weight_init[keys.cpu()].to(device="cuda")
    assert torch.equal(out, expected)

def test_pytorch_host_rejects_gpu_memblock():
    import pytest
    num_embeddings = 64
    embed_size = 2
    # NVL memblock is GPU-only — should be rejected.
    nvl_block = nve.NVLMemBlock(embed_size, num_embeddings, nve.DataType_t.Float32, [0])
    with pytest.raises(ValueError, match="host-accessible"):
        nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                               layer_type=nve_layers.LayerType.HostLayer,
                               storage=nvl_block,
                               optimize_for_training=False)

def test_pytorch_linear_gather_flows():
    num_embeddings = 10000000
    embed_size = 2
    data_type = torch.float32
    cache_size = 128*1024*1024
    config = {"kernel_mode": 3}
    alpha = 1.05
    num_keys = 100000

    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, dtype=data_type, device=torch.device("cuda"))
    nve_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=emb_layer.weight , optimize_for_training=False, config=config)

    for i in range(100):
        print(f"test {i}")
        keys = common.gen_key(num_keys, 1, alpha, num_embeddings, torch.device("cuda"))
        out = nve_emb_layer(keys)
        out_ref = emb_layer(keys)
        assert torch.equal(out, out_ref)

def test_pytorch_managed_memblock():
    num_embeddings = 100000
    embed_size = 2
    cache_size = 128*1024
    memblock = nve.ManagedMemBlock(num_embeddings, embed_size, common.torch_data_type_to_nve_data_type(torch.float32), [0])
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, storage=memblock, gpu_cache_size=cache_size, weight_init=torch.zeros(num_embeddings, embed_size, dtype=torch.float32), optimize_for_training=False)
    keys = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64, device=torch.device("cuda"))
    out = nv_uvm_emb_layer(keys)
    assert torch.equal(out, torch.zeros(10, 2, device=torch.device("cuda")))

def test_pytorch_linear_uvm_weight_outlives_layer():
    # The DLPack weight must keep the layer's default ManagedMemBlock alive.
    num_embeddings = 1000
    embed_size = 8
    weight_init = torch.arange(num_embeddings * embed_size, dtype=torch.float32).reshape(num_embeddings, embed_size)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=128*1024, weight_init=weight_init, optimize_for_training=False)
    sd = layer.state_dict()
    del layer
    gc.collect()
    torch.cuda.synchronize()
    assert torch.equal(sd["weight"].cpu(), weight_init)

def test_get_dl_tensor_legacy_dtype_arg():
    # The (layer, dtype) form must keep working and reject a dtype other than the layer's.
    layer = nve_layers.NVEmbedding(100, 8, torch.float32, layer_type=nve_layers.LayerType.LinearUVM,
                                   gpu_cache_size=128*1024, optimize_for_training=False)
    t = torch.utils.dlpack.from_dlpack(nve.get_dl_tensor(layer.emb_layer, layer.storage_data_type))
    assert t.data_ptr() == layer.weight.data_ptr()
    with pytest.raises(Exception, match="doesn't match layer data type"):
        nve.get_dl_tensor(layer.emb_layer, nve.DataType_t.Float16)

@pytest.mark.parametrize("layer_type, mb_type", [
    (nve_layers.LayerType.GPULayer, nve.MemBlockType.Linear),
    (nve_layers.LayerType.HostLayer, nve.MemBlockType.Host),
])
def test_pytorch_default_memblock_weight_outlives_layer(layer_type, mb_type):
    # Default storage is an owned, exportable memblock; the DLPack weight aliases it and keeps it alive.
    num_embeddings = 1000
    embed_size = 8
    weight_init = torch.arange(num_embeddings * embed_size, dtype=torch.float32).reshape(num_embeddings, embed_size)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=layer_type, weight_init=weight_init, optimize_for_training=False)
    assert layer.memblock_type == mb_type
    assert layer.weight.data_ptr() == layer.storage.get_handle()
    keys = torch.tensor([0, 7, 999], dtype=torch.int64, device=torch.device("cuda"))
    assert torch.equal(layer(keys).cpu(), weight_init[keys.cpu()])
    sd = layer.state_dict()
    del layer
    gc.collect()
    torch.cuda.synchronize()
    assert torch.equal(sd["weight"].cpu(), weight_init)

@requires_nvhm
def test_pytorch_load_from_binary_file():
    import numpy as np

    num_embeddings = 10000000
    embed_size = 2
    cache_size = 1024*1024
    data_type = torch.float32
    device = torch.device("cuda")

    nvhm_ps = nve_ps.NVEParameterServer(
            0, # Setting num_embeddings as 0 to disable eviction policy
            embed_size,
            data_type,
            None
        )

    keys_path = "/tmp/keys.dyn"
    values_path = "/tmp/values.dyn"
    
    keys_array = np.array([10, 5, 700, 1050], dtype=np.int64)
    values_array = np.array([[10.0, 10.5], [5.0, 5.5], [700.0, 700.5], [1050.0, 1050.5]], dtype=np.float32)

    
    with open(keys_path, "wb") as f:
        f.write(keys_array.tobytes())
            
    with open(values_path, "wb") as f:
        f.write(values_array.tobytes())

    nvhm_ps.load_from_file(keys_path, values_path)

    nv_nvhm_ps_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.Hierarchical, gpu_cache_size=cache_size, storage=nvhm_ps, device=device)

    out = nv_nvhm_ps_emb_layer(torch.tensor([10, 5, 700, 1050], dtype=torch.int64, device=device))
    assert torch.equal(out, torch.tensor([[10.0, 10.5], [5.0, 5.5], [700.0, 700.5], [1050.0, 1050.5]], dtype=torch.float32, device=device))

def test_pytorch_multi_layer():
    num_embeddings = 1000
    embed_size = 4
    cache_size = 128*1024
    ref_embedding_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, dtype=torch.float32, device=torch.device("cuda"))
    ref_embedding_layer_2 = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, dtype=torch.float32, device=torch.device("cuda"))
    nve_emb_layer_1 = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=ref_embedding_layer.weight, optimize_for_training=False)
    nve_emb_layer_2 = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=ref_embedding_layer_2.weight, optimize_for_training=False)
    keys = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64, device=torch.device("cuda"))
    out_1 = nve_emb_layer_1(keys)
    out_2 = nve_emb_layer_2(keys)
    out_ref_1 = ref_embedding_layer(keys)
    out_ref_2 = ref_embedding_layer_2(keys)
    assert torch.equal(out_1, out_ref_1)
    assert torch.equal(out_2, out_ref_2)

@requires_nvhm
@pytest.mark.parametrize("data_type", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_pytorch_load_from_numpy_file(data_type):
    import numpy as np

    cache_size = 1024*1024
    embed_size = 2
    num_embeddings = 100000
    device = torch.device("cuda")

    nvhm_ps = nve_ps.NVEParameterServer(
            0, # Setting num_embeddings as 0 to disable eviction policy
            embed_size,
            data_type,
            None
        )

    keys_path = "/tmp/keys.npy"
    values_path = "/tmp/values.npy"
    
    keys_array = np.array([10, 5, 700, 1050], dtype=np.int64)
    np_dtype = np.float32 if data_type == torch.float32 else np.float16
    values_array = np.array([[10.0, 10.5], [5.0, 5.5], [700.0, 700.5], [1050.0, 1050.5]], dtype=np_dtype)

    with open(keys_path, "wb") as f:
        np.save(f, keys_array)
        
    with open(values_path, "wb") as f:
        np.save(f, values_array)

    nvhm_ps.load_from_file(keys_path, values_path)

    nv_nvhm_ps_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.Hierarchical, gpu_cache_size=cache_size, storage=nvhm_ps, device=device)

    out = nv_nvhm_ps_emb_layer(torch.tensor([10, 5, 700, 1050], dtype=torch.int64, device=device))
    assert torch.equal(out, torch.from_numpy(values_array).to(device))

def test_pytorch_update():
    weight_init = torch.zeros(10000, 2, dtype=torch.float32)
    layer = nve_layers.NVEmbedding(10000, 2, torch.float32, nve_layers.LayerType.LinearUVM, gpu_cache_size=1*1024, weight_init=weight_init, optimize_for_training=False)
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device='cuda')
    updates = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32, device='cuda')

    layer.update(keys, updates)
    out = layer(keys)
    assert torch.equal(out, updates.reshape(5, 2).to(device='cuda'))

def test_pytorch_modify_rejects_bad_keys():
    # update/insert/erase hand keys.data_ptr() to an int64-keyed binding, like forward().
    weight_init = torch.zeros(100, 2, dtype=torch.float32)
    layer = nve_layers.NVEmbedding(100, 2, torch.float32, nve_layers.LayerType.LinearUVM, gpu_cache_size=1*1024, weight_init=weight_init, optimize_for_training=False)
    ids = torch.tensor([[1, 50], [2, 60]], dtype=torch.int64, device='cuda')
    vals = torch.ones(2, 2, dtype=torch.float32, device='cuda')
    for bad_keys, err in ((ids[:, 0], ValueError), (ids[:, 0].contiguous().to(torch.int32), TypeError)):
        with pytest.raises(err):
            layer.update(bad_keys, vals)
        with pytest.raises(err):
            layer.insert(bad_keys, vals, table_id=0)
        with pytest.raises(err):
            layer.erase(bad_keys, table_id=0)
    # Nothing was written through the rejected calls.
    assert torch.equal(layer(torch.tensor([1, 2, 50], dtype=torch.int64, device='cuda')), torch.zeros(3, 2, device='cuda'))

@requires_nvhm
def test_pytorch_erase():
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device='cuda')
    values0 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32, device='cuda')
    values1 = torch.tensor([11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0], dtype=torch.float32, device='cuda')

    num_embeddings = 2**20
    embed_size = 2
    data_type = torch.float32
    cache_size = 2**16
    # create the NVHM PS
    nvhm_ps_init = nve_ps.SimpleInitializer(num_embeddings, embed_size, data_type, torch.zeros(num_embeddings, embed_size, dtype=torch.float32))
    nvhm_ps = nve_ps.NVEParameterServer(
            num_embeddings,
            embed_size,
            data_type,
            nvhm_ps_init
        )

    # create nv emb layer wrapping the nvHashMap as PS
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.Hierarchical, gpu_cache_size=cache_size, storage=nvhm_ps, device=torch.device('cuda'))

    # Inserting different values on tables
    # This is an intentional inconsistency for testing purposes.
    layer.insert(keys, values0, table_id=0)
    layer.insert(keys, values1, table_id=1)

    # After this insert we expect to get values0 (all hits in table 0)
    out = layer(keys)
    assert torch.equal(out, values0.reshape(5, 2).to(device='cuda'))

    # Now erase from table 0
    layer.erase(keys, table_id=0)

    # After erase, looking up the keys should return the values from table 1 (after cache misses in the table 0)
    out_after_erase = layer(keys)
    assert torch.equal(out_after_erase, values1.reshape(5, 2).to(device='cuda'))

@requires_nvhm
def test_pytorch_update_accumulate_table_id():
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device='cuda')
    values0 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32, device='cuda')
    values1 = torch.tensor([11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0], dtype=torch.float32, device='cuda')
    values2 = torch.tensor([21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0], dtype=torch.float32, device='cuda')
    deltas = torch.full((10,), 0.5, dtype=torch.float32, device='cuda')

    num_embeddings = 2**20
    embed_size = 2
    data_type = torch.float32
    nvhm_ps_init = nve_ps.SimpleInitializer(num_embeddings, embed_size, data_type, torch.zeros(num_embeddings, embed_size, dtype=torch.float32))
    nvhm_ps = nve_ps.NVEParameterServer(num_embeddings, embed_size, data_type, nvhm_ps_init)
    layer = nve_layers.NVEmbedding(num_embeddings, embed_size, data_type, nve_layers.LayerType.Hierarchical, gpu_cache_size=2**16, storage=nvhm_ps, device=torch.device('cuda'))

    layer.insert(keys, values0, table_id=0)
    layer.insert(keys, values1, table_id=1)

    # Update only table 1, lookups still hit table 0
    layer.update(keys, values2, table_id=1)
    assert torch.equal(layer(keys), values0.reshape(5, 2))

    # Accumulate only into table 0
    stream = nve_layers._current_stream_handle(layer.device)
    layer.emb_layer.accumulate(torch.numel(keys), keys.data_ptr(), deltas.data_ptr(), 0, stream)
    assert torch.equal(layer(keys), (values0 + deltas).reshape(5, 2))

    # Table 1 holds the updated values without the accumulated deltas
    layer.erase(keys, table_id=0)
    assert torch.equal(layer(keys), values2.reshape(5, 2))

@requires_nvhm
def test_pytorch_ps_keys():
    """NVEParameterServer.num_keys()/keys() report the stored keys after insert and erase."""
    embed_size = 2
    ps = nve_ps.NVEParameterServer(0, embed_size, torch.float32, None)
    assert ps.num_keys() == 0
    assert ps.keys().numel() == 0

    keys = torch.tensor([7, 3, 11, 5], dtype=torch.int64)
    values = torch.arange(keys.numel() * embed_size, dtype=torch.float32).reshape(keys.numel(), embed_size)
    ps.insert(keys, values)
    assert ps.num_keys() == keys.numel()
    stored = ps.keys()
    assert stored.dtype == torch.int64
    assert torch.equal(torch.sort(stored).values, torch.sort(keys).values)

    # export_keys() clips to the buffer capacity and reports how many keys it wrote.
    small = torch.full((2,), -1, dtype=torch.int64)
    assert ps.parameter_server.export_keys(2, small.data_ptr()) == 2
    assert all(int(k) in keys.tolist() for k in small)

    # Device buffers are rejected instead of being written from the CPU.
    gpu_buf = torch.empty(keys.numel(), dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="host accessible"):
        ps.parameter_server.export_keys(gpu_buf.numel(), gpu_buf.data_ptr())

    ps.erase(keys[:2])
    assert torch.equal(torch.sort(ps.keys()).values, torch.sort(keys[2:]).values)

    # keys() must come back on the host even when torch defaults to CUDA allocations.
    torch.set_default_device('cuda')
    try:
        stored = ps.keys()
    finally:
        torch.set_default_device(None)
    assert stored.device.type == 'cpu'
    assert torch.equal(torch.sort(stored).values, torch.sort(keys[2:]).values)

    ps.clear()
    assert ps.num_keys() == 0

def test_pytorch_pooling():
    #right now we are testing unweighted sum. If other pooling types are tested,
    #the tolerance might be too low
    tolerance = 1e-10
    
    ps_list, uvm_list, torch_list, gpu_list = functional_bag(True, torch.float32)
    # ps_list is empty until pooling is enabled for hierarchical, ignore it
    # once enabled, ps_output should be compared to the ref too
    for uvm_output, torch_output, gpu_output in zip(uvm_list, torch_list, gpu_list):
        assert all(torch.isclose(gpu_output, torch_output, rtol=tolerance).tolist())
        assert all(torch.isclose(uvm_output, torch_output, rtol=tolerance).tolist())
        assert all(torch.isclose(uvm_output, gpu_output, rtol=tolerance).tolist())

    ps_list, uvm_list, torch_list, gpu_list = functional_bag(True, torch.float16)
    # ps_list is empty until pooling is enabled for hierarchical, ignore it
    # once enabled, ps_output should be compared to the ref too
    for uvm_output, torch_output, gpu_output in zip(uvm_list, torch_list, gpu_list):
        assert all(torch.isclose(gpu_output, torch_output, rtol=tolerance).tolist())
        assert all(torch.isclose(uvm_output, torch_output, rtol=tolerance).tolist())
        assert all(torch.isclose(uvm_output, gpu_output, rtol=tolerance).tolist())

def test_pytorch_multi_stream():
    num_embeddings = 10000
    embed_size = 2
    cache_size = 128*1024*1024
    # create a regular embedding layer for reference
    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True)

    # create a uvm backed nv emb layer
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=emb_layer.weight, optimize_for_training=False)
    # from here the interface should be same for all layers as demonstrated by the loop function

    emb_layer.to(device="cuda")
    torch_res = []
    uvm_res = []
    num_keys = 6
    target = torch.randn(num_keys, embed_size).cuda()
    keys_1 = torch.tensor([5, 4, 3, 100, 1024, 6], dtype=torch.int64).cuda()
    keys_2 = torch.tensor([345, 7, 19, 45, 2837, 34], dtype=torch.int64).cuda()
    keys_3 = torch.tensor([134, 295, 20, 1, 76, 207], dtype=torch.int64).cuda()
    loop(emb_layer, [keys_1, keys_2, keys_3], None, torch_res, target, inference_only=True, use_multi_stream=True)
    loop(nv_uvm_emb_layer, [keys_1, keys_2, keys_3], None, uvm_res, target, inference_only=True, use_multi_stream=True)
    for nv_output, torch_output in zip(uvm_res, torch_res):
        assert torch.equal(nv_output, torch_output)

def test_pytorch_update_non_default_device():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device = torch.device("cuda:1")
    weight_init = torch.zeros(7, 2, dtype=torch.float32, device=device)
    layer = nve_layers.NVEmbedding(7, 2, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=1*1024, weight_init=weight_init, optimize_for_training=False, device=device)
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device=device)
    updates = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32, device=device)
    layer.update(keys, updates)
    out = layer(keys)
    assert torch.equal(out, updates.reshape(5, 2))

def test_pytorch_training_loop_non_default_device():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device = torch.device("cuda:1")
    nvhm_ps_list, uvm_list, torch_list, gpu_list = functional(True, torch.float32, device)
    for nvhm_ps_output, uvm_output, torch_output, gpu_output in zip(nvhm_ps_list, uvm_list, torch_list, gpu_list):
        assert all(torch.isclose(nvhm_ps_output, torch_output).tolist())
        assert all(torch.isclose(uvm_output, torch_output).tolist())
        assert all(torch.isclose(gpu_output, torch_output).tolist())
    
def test_pytorch_training_pooling_non_default_device():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device = torch.device("cuda:1")
    ps_list, uvm_list, torch_list, gpu_list = functional_bag(True, torch.float32, device)
    for ps_output, uvm_output, torch_output, gpu_output in zip(ps_list, uvm_list, torch_list, gpu_list):
        #do not test hierarchical output, not implemented yet
        assert torch.equal(ps_output, torch_output)
        assert torch.equal(uvm_output, torch_output)
        assert torch.equal(gpu_output, torch_output)

def test_pytorch_non_default_device():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device = torch.device("cuda:1")
    layer = nve_layers.NVEmbedding(10000, 2, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=1*1024, weight_init=torch.zeros(10000, 2, dtype=torch.float32), optimize_for_training=False, device=device)
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device=device)
    out = layer(keys)
    assert torch.equal(out, torch.zeros(5, 2, device=device))

def test_pytorch_pooling_non_default_device():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device = torch.device("cuda:1")
    layer = nve_layers.NVEmbeddingBag(10000, 2, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, mode='sum', gpu_cache_size=1*1024, weight_init=torch.zeros(10000, 2, dtype=torch.float32), optimize_for_training=False, device=device)
    keys = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device=device)
    offsets = torch.tensor([0, 3, 5], dtype=torch.int64, device=device)
    out = layer(keys, offsets)
    assert torch.equal(out, torch.zeros(2, 2, device=device))

def test_pytorch_multi_gpu():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device_1 = torch.device("cuda:0")
    device_2 = torch.device("cuda:1")
    num_embeddings = 100000
    embed_size = 2
    cache_size = 1024*1024
    # create a regular embedding layer for reference, we place it on cpu to avoid device mismatch
    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, device='cpu')
    nv_uvm_emb_layer_device_1 = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=emb_layer.weight, optimize_for_training=False, device=device_1)
    nv_uvm_emb_layer_device_2 = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=emb_layer.weight, optimize_for_training=False, device=device_2)

    def thread_func(layer, num_iterations, num_keys, results):
        torch.cuda.set_device(layer.device)
        for i in range(num_iterations):
            keys = torch.randint(0, num_embeddings, (num_keys,), device=layer.device, dtype=torch.int64)
            nve_out = layer(keys)
            emb_out = emb_layer(keys.to(device=emb_layer.weight.device)).to(device=layer.device)
            r = torch.equal(nve_out, emb_out)
            results.append(r)
        torch.cuda.current_stream().synchronize()

    num_iterations = 10
    num_keys = 100
    results_1 = []
    results_2 = []
    thread_1 = threading.Thread(target=thread_func, args=(nv_uvm_emb_layer_device_1, num_iterations, num_keys, results_1))
    thread_2 = threading.Thread(target=thread_func, args=(nv_uvm_emb_layer_device_2, num_iterations, num_keys, results_2))
    thread_1.start()
    thread_2.start()
    thread_1.join()
    thread_2.join()
    assert all(results_1)
    assert all(results_2)
    
def test_pytorch_inference_sample():
    sys.path.append(f"{dir_path}/../../samples/pytorch/inference_sample")
    import inference_sample
    inference_sample.main([])

def test_pytorch_simple_sample_linear():
    sys.path.append(f"{dir_path}/../../samples/pytorch/simple_sample")
    import simple_linear_embedding
    simple_linear_embedding.main()

def test_pytorch_simple_sample_quantized_rowwise():
    sys.path.append(f"{dir_path}/../../samples/pytorch/simple_sample")
    import simple_quantized_embedding
    simple_quantized_embedding.main()

def load_sample_parse_args(args: list[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--torchrec_checkpoint", action="store_true")
    parser.add_argument("--checkpoint_dir", type=str)
    return parser.parse_args(args)

def test_pytorch_load_checkpoint_sample_torchrec():
    sys.path.append(f"{dir_path}/../../samples/pytorch/load_checkpoint_sample")
    import load_sample
    import argparse

    args = load_sample_parse_args(["--torchrec_checkpoint", "--checkpoint_dir", "/tmp/checkpoint"])
    load_sample.save_model(0, 1, args)
    load_sample.load_model(0, 1, args)

def test_pytorch_load_checkpoint_sample_torch():
    sys.path.append(f"{dir_path}/../../samples/pytorch/load_checkpoint_sample")
    import load_sample
    import argparse
    args = load_sample_parse_args(["--checkpoint_dir", "/tmp/checkpoint"])
    load_sample.save_model(0, 1, args)
    load_sample.load_model(0, 1, args)

@requires_nvhm
def test_pytorch_simple_sample_hierarchical():
    sys.path.append(f"{dir_path}/../../samples/pytorch/simple_sample")
    import simple_hierarchical_embedding
    simple_hierarchical_embedding.main()

def test_pytorch_multi_thread():
    num_embeddings = 100000
    embed_size = 2
    cache_size = 1024*1024
    # create a regular embedding layer for reference, we place it on cpu to avoid device mismatch
    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, device="cuda")
    nv_uvm_emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, gpu_cache_size=cache_size, weight_init=emb_layer.weight, optimize_for_training=False, device=torch.device("cuda"))
    num_iterations = 3
    num_keys = 5
    num_threads = 2

    def thread_func(layer, keys, target_, results, device = torch.device("cuda")):
        target = target_.clone().to(device=device)
        loop(layer, keys, None, results, target, inference_only=True, use_multi_stream=True)

    
    threads = []
    thread_results = []
    thread_keys_set = []
    thread_reference_results = []
    target = torch.randn(num_keys, embed_size, device=torch.device("cuda"))
    for i in range(num_threads):
        keys_set = []
        results = []
        for i in range(num_iterations):
            keys_set.append(torch.randint(0, num_embeddings, (num_keys,), device=torch.device("cuda"), dtype=torch.int64))
        threads.append(threading.Thread(target=thread_func, args=(nv_uvm_emb_layer, keys_set, target, results)))
        thread_results.append(results)
        thread_keys_set.append(keys_set)
    for i in range(num_threads):
        threads[i].start()
    for i in range(num_threads):
        threads[i].join()
    for i in range(num_threads):
        for j in range(num_iterations):
            emb_out = emb_layer(thread_keys_set[i][j].to(device=emb_layer.weight.device)).to(device=nv_uvm_emb_layer.device)
            assert torch.equal(thread_results[i][j], emb_out)

def test_pytorch_multi_gpu_memblock():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    device_1 = torch.device("cuda:0")
    device_2 = torch.device("cuda:1")
    num_embeddings = 10000000
    embed_size = 2
    cache_size = 1024*1024
    # create a regular embedding layer for reference, we place it on cpu to avoid device mismatch
    emb_layer = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, device='cpu')
    memblock = nve.NVLMemBlock(num_embeddings, embed_size, common.torch_data_type_to_nve_data_type(torch.float32), [0, 1])
    nv_uvm_emb_layer_device_1 = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, storage=memblock, gpu_cache_size=cache_size, weight_init=emb_layer.weight, optimize_for_training=False, device=device_1)
    nv_uvm_emb_layer_device_2 = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, storage=memblock, gpu_cache_size=cache_size, optimize_for_training=False, device=device_2)
    def thread_func(layer, num_iterations, num_keys, results):
        torch.cuda.set_device(layer.device)
        for i in range(num_iterations):
            keys = torch.randint(0, num_embeddings, (num_keys,), device=layer.device, dtype=torch.int64)
            nve_out = layer(keys)
            emb_out = emb_layer(keys.to(device=emb_layer.weight.device)).to(device=layer.device)
            print(nve_out)
            r = torch.equal(nve_out, emb_out)
            results.append(r)
        torch.cuda.current_stream().synchronize()

    num_iterations = 5
    num_keys = 20
    results_1 = []
    results_2 = []
    thread_1 = threading.Thread(target=thread_func, args=(nv_uvm_emb_layer_device_1, num_iterations, num_keys, results_1))
    thread_2 = threading.Thread(target=thread_func, args=(nv_uvm_emb_layer_device_2, num_iterations, num_keys, results_2))
    thread_1.start()
    thread_2.start()
    thread_1.join()
    thread_2.join()
    assert all(results_1)
    assert all(results_2)


@requires_nvhm
def test_pytorch_multi_thread_multi_device_training():
    if torch.cuda.device_count() < 2:
        print("Skipping multi-GPU test as only one GPU is available")
        return
    num_threads = torch.cuda.device_count()

    def thread_func(device):
        nvhm_ps_res, uvm_res, torch_res, gpu_res = functional(True, torch.float32, device)
        for nvhm_ps_output, uvm_output, torch_output, gpu_output in zip(nvhm_ps_res, uvm_res, torch_res, gpu_res):
            assert all(torch.isclose(nvhm_ps_output, torch_output).tolist())
            assert all(torch.isclose(uvm_output, torch_output).tolist())
            assert all(torch.isclose(gpu_output, torch_output).tolist())

    threads = []
    for i in range(num_threads):
        device = torch.device(f"cuda:{i}")
        threads.append(threading.Thread(target=thread_func, args=[device]))
    for i in range(num_threads):
        threads[i].start()
    for i in range(num_threads):
        threads[i].join()

# Simple test to check user block 
def test_pytorch_user_memblock():
    num_embeddings = 2**21
    embed_size = 2
    cache_size = 2**20
    linear_memblock = nve.LinearMemBlock(embed_size, num_embeddings, nve.DataType_t.Float32)
    user_memblock = nve.UserMemBlock(linear_memblock.get_handle(), linear_memblock.get_size_in_bytes())
    emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32, layer_type=nve_layers.LayerType.LinearUVM, storage=user_memblock, gpu_cache_size=cache_size, weight_init=torch.ones(num_embeddings, embed_size, dtype=torch.float32), optimize_for_training=False)
    num_keys = 100
    keys = torch.randint(1, num_embeddings, (num_keys,), device="cuda", dtype=torch.int64)
    res = emb_layer(keys)
    torch.cuda.current_stream().synchronize()
    assert (res == 1.0).all(), "Output should be all ones"


# A GPULayer over a user memblock must store weight_init in that memblock and not allocate a
# second, dense copy of the table.
def test_gpu_layer_storage_weight_init():
    num_embeddings = 2**18
    embed_size = 64  # 64 MiB table
    table_bytes = num_embeddings * embed_size * 4
    memblock = nve.LinearMemBlock(embed_size, num_embeddings, nve.DataType_t.Float32, 0)
    weight_init = torch.arange(num_embeddings, dtype=torch.float32).unsqueeze(1).expand(num_embeddings, embed_size)
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    emb_layer = nve_layers.NVEmbedding(num_embeddings, embed_size, torch.float32,
                                       layer_type=nve_layers.LayerType.GPULayer, storage=memblock,
                                       weight_init=weight_init, device=torch.device("cuda", 0))
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - allocated_before < table_bytes // 2, \
        "GPULayer allocated a dense table copy next to the given storage"
    keys = torch.tensor([0, 1, 1000, num_embeddings - 1], device="cuda", dtype=torch.int64)
    res = emb_layer(keys)
    torch.cuda.current_stream().synchronize()
    assert torch.equal(res, weight_init[keys.cpu()].cuda()), "weight_init was not copied into the storage"

# ---------------------------------------------------------------------------
# Miss handling through the layer config:
#  - `default_embedding` (Hierarchical): the row returned for keys absent from every tier.
#    Zeros unless configured, a custom row when given, and an empty list opts out.
#  - `default_row_index` (GPULayer / LinearUVM): the table row that keys outside
#    [0, num_embeddings) resolve to. Disabled (negative) unless configured.
# The HostLayer variants of `default_embedding` live in test_host_cpu.py.
# ---------------------------------------------------------------------------

MISS_NUM_EMBEDDINGS = 64
MISS_EMBED_SIZE = 4
MISS_CACHE_SIZE = 4 * 1024 * 1024
# Keys with no row in any table; also outside [0, MISS_NUM_EMBEDDINGS) for the linear layers.
MISS_KEYS = (MISS_NUM_EMBEDDINGS + 5, 10 * MISS_NUM_EMBEDDINGS)
LINEAR_LAYERS = [nve_layers.LayerType.GPULayer, nve_layers.LayerType.LinearUVM]


def _miss_keys(*vals):
    return torch.tensor(vals, dtype=torch.int64, device="cuda")


def _miss_weight(dtype=torch.float32):
    return torch.randn(MISS_NUM_EMBEDDINGS, MISS_EMBED_SIZE, dtype=dtype)


def _make_hierarchical(weight, *, host_cache_size=0, config=None, bag_mode=None):
    return make_layer(MISS_NUM_EMBEDDINGS, MISS_EMBED_SIZE, weight.dtype,
                      nve_layers.LayerType.Hierarchical, torch.device("cuda"),
                      storage=make_nvhm_ps(weight), gpu_cache_size=MISS_CACHE_SIZE,
                      host_cache_size=host_cache_size, bag_mode=bag_mode, config=config)


def _make_linear(layer_type, weight, *, config=None, bag_mode=None):
    gpu_cache_size = MISS_CACHE_SIZE if layer_type == nve_layers.LayerType.LinearUVM else 0
    return make_layer(MISS_NUM_EMBEDDINGS, MISS_EMBED_SIZE, weight.dtype, layer_type,
                      torch.device("cuda"), weight_init=weight, gpu_cache_size=gpu_cache_size,
                      bag_mode=bag_mode, config=config)


@requires_nvhm
@pytest.mark.parametrize("host_cache_size", [0, MISS_CACHE_SIZE], ids=["gpu+ps", "gpu+host+ps"])
def test_pytorch_hierarchical_misses_return_zeros_by_default(host_cache_size):
    # With no config at all a key absent from every tier reads back as the zero row.
    weight = _miss_weight()
    layer = _make_hierarchical(weight, host_cache_size=host_cache_size)
    assert layer.config.default_embedding == [0] * (MISS_EMBED_SIZE * 4)

    keys = _miss_keys(7, MISS_KEYS[0], 12, MISS_KEYS[1])
    zeros = torch.zeros(MISS_EMBED_SIZE)
    expected = torch.stack([weight[7], zeros, weight[12], zeros])
    # Two rounds: the first primes the GPU cache from the PS, the second must not have
    # promoted the default rows into any tier (misses stay misses).
    for _ in range(2):
        out = layer(keys)
        assert torch.equal(out.cpu(), expected)


@requires_nvhm
@pytest.mark.parametrize("host_cache_size", [0, MISS_CACHE_SIZE], ids=["gpu+ps", "gpu+host+ps"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_pytorch_hierarchical_custom_default_embedding(host_cache_size, dtype):
    # A user supplied row (in the layer dtype) is returned for full-tier misses.
    weight = _miss_weight(dtype)
    default = torch.full((MISS_EMBED_SIZE,), -7.0, dtype=dtype)
    layer = _make_hierarchical(weight, host_cache_size=host_cache_size,
                               config={"default_embedding": default})

    keys = _miss_keys(MISS_KEYS[0], 3, MISS_KEYS[1])
    expected = torch.stack([default, weight[3], default])
    for _ in range(2):
        out = layer(keys)
        assert torch.equal(out.cpu(), expected)


@requires_nvhm
def test_pytorch_hierarchical_default_embedding_opt_out():
    # An explicit empty default disables the miss fill; only hits are defined.
    weight = _miss_weight()
    layer = _make_hierarchical(weight, config={"default_embedding": []})
    assert len(layer.config.default_embedding) == 0

    out = layer(_miss_keys(7, MISS_KEYS[0]))
    assert torch.equal(out[0].cpu(), weight[7])


@requires_nvhm
def test_pytorch_hierarchical_bag_default_embedding_pooled():
    # Pooled lookups gather into a scratch buffer; the default row must land there too,
    # so a missed key contributes the default to its bag.
    weight = _miss_weight()
    default = torch.full((MISS_EMBED_SIZE,), 2.0, dtype=torch.float32)
    bag = _make_hierarchical(weight, bag_mode="sum", config={"default_embedding": default})

    keys = _miss_keys(0, MISS_KEYS[0], 5, 9)
    offsets = _miss_keys(0, 2, 4)
    out = bag(keys, offsets)
    expected = torch.stack([weight[0] + default, weight[5] + weight[9]])
    assert torch.allclose(out.cpu(), expected)


@requires_nvhm
def test_pytorch_hierarchical_bag_misses_drop_out_by_default():
    # Zero default: a missed key adds nothing to the bag sum.
    weight = _miss_weight()
    bag = _make_hierarchical(weight, bag_mode="sum")

    keys = _miss_keys(0, MISS_KEYS[0], 5, MISS_KEYS[1])
    offsets = _miss_keys(0, 2, 4)
    out = bag(keys, offsets)
    assert torch.allclose(out.cpu(), torch.stack([weight[0], weight[5]]))


@requires_nvhm
def test_pytorch_hierarchical_default_embedding_validation():
    weight = _miss_weight()
    with pytest.raises(ValueError, match="default_embedding"):
        _make_hierarchical(weight, config={"default_embedding": torch.zeros(MISS_EMBED_SIZE + 1)})
    # Same byte length as MISS_EMBED_SIZE x float32 but the wrong dtype.
    with pytest.raises(ValueError, match="does not match layer data_type"):
        _make_hierarchical(weight, config={"default_embedding": torch.zeros(MISS_EMBED_SIZE // 2, dtype=torch.float64)})


@requires_nvhm
def test_pytorch_hierarchical_lookup_does_not_insert_into_storage():
    # Lookups must not write cached rows, or a row for the invalid key, into the layer's storage.
    weight = torch.ones(MISS_NUM_EMBEDDINGS, MISS_EMBED_SIZE)
    ps = make_nvhm_ps(weight)

    def make():
        return make_layer(MISS_NUM_EMBEDDINGS, MISS_EMBED_SIZE, weight.dtype,
                          nve_layers.LayerType.Hierarchical, torch.device("cuda"),
                          storage=ps, gpu_cache_size=MISS_CACHE_SIZE)

    layer = make()
    cached = torch.arange(16, dtype=torch.int64, device="cuda")
    layer.insert(cached, weight[:16].cuda(), 0)  # rows 0..15 are now also in the GPU cache
    # The storage is updated without going through the layer, so the GPU cache is stale.
    ps.insert(cached.cpu(), torch.full((16, MISS_EMBED_SIZE), 2.0))

    # Keys missing from the storage used to make the layer insert the whole batch into it.
    keys = torch.cat([cached, cached + 10 * MISS_NUM_EMBEDDINGS])
    for _ in range(20):
        layer(keys)
    del layer  # waits for pending auto-inserts

    assert ps.num_keys() == MISS_NUM_EMBEDDINGS
    assert torch.all(make()(cached) == 2.0)


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
def test_pytorch_default_row_index_routes_out_of_range_keys(layer_type):
    # Keys outside [0, num_embeddings), including negatives, resolve to the configured row.
    weight = _miss_weight()
    layer = _make_linear(layer_type, weight, config={"default_row_index": 3})
    assert layer.config.default_row_index == 3

    keys = _miss_keys(7, MISS_KEYS[0], -3, MISS_KEYS[1])
    expected = torch.stack([weight[7], weight[3], weight[3], weight[3]])
    # Second round covers the UVM path once the GPU cache has been populated.
    for _ in range(2):
        out = layer(keys)
        assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
def test_pytorch_default_row_index_disabled_by_default(layer_type):
    # Negative (the default) skips the range check; in-range lookups are unaffected.
    weight = _miss_weight()
    layer = _make_linear(layer_type, weight)
    assert layer.config.default_row_index == -1

    out = layer(_miss_keys(7, 12))
    assert torch.equal(out.cpu(), weight[[7, 12]])


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
def test_pytorch_default_row_index_bag_pooled(layer_type):
    # The row substitution happens before pooling, so a missed key adds the default row.
    weight = _miss_weight()
    bag = _make_linear(layer_type, weight, bag_mode="sum", config={"default_row_index": 3})

    keys = _miss_keys(0, MISS_KEYS[0], 5, 9)
    offsets = _miss_keys(0, 2, 4)
    out = bag(keys, offsets)
    expected = torch.stack([weight[0] + weight[3], weight[5] + weight[9]])
    assert torch.allclose(out.cpu(), expected)


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
def test_pytorch_default_row_index_outside_table_rejected(layer_type):
    weight = _miss_weight()
    with pytest.raises(RuntimeError, match="Default row index"):
        _make_linear(layer_type, weight, config={"default_row_index": MISS_NUM_EMBEDDINGS})


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
def test_pytorch_bag_mean_backward(layer_type):
    # Unweighted mean pooling reaches the backward pass without per-sample weights.
    num_embeddings, embed_size = 100, 8
    ref = torch.nn.EmbeddingBag(num_embeddings, embed_size, mode="mean", sparse=True,
                                include_last_offset=True, device="cuda")
    gpu_cache_size = 1024 * 1024 if layer_type == nve_layers.LayerType.LinearUVM else 0
    bag = make_layer(num_embeddings, embed_size, torch.float32, layer_type, torch.device("cuda"),
                     weight_init=ref.weight, gpu_cache_size=gpu_cache_size, bag_mode="mean",
                     optimize_for_training=True)
    keys = torch.tensor([1, 2, 2, 3, 4, 5, 6], dtype=torch.int64, device="cuda")
    offsets = torch.tensor([0, 2, 7], dtype=torch.int64, device="cuda")
    grad = torch.randn(2, embed_size, device="cuda")

    ref(keys, offsets).backward(grad)
    bag(keys, offsets).backward(grad)
    torch.cuda.synchronize()
    assert torch.allclose(bag.weight.grad.to_dense(), ref.weight.grad.to_dense())


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
@pytest.mark.parametrize("bag_mode", [None, "sum"], ids=["embedding", "bag"])
@pytest.mark.parametrize("loss_kind", ["cat", "sum"])
def test_pytorch_backward_non_contiguous_grad(layer_type, bag_mode, loss_kind):
    # cat(dim=1) hands backward strided views; sum() hands it a stride-0 expanded grad.
    num_embeddings, embed_size = 100, 8
    if bag_mode is None:
        ref = torch.nn.Embedding(num_embeddings, embed_size, sparse=True, device="cuda")
    else:
        ref = torch.nn.EmbeddingBag(num_embeddings, embed_size, mode=bag_mode, sparse=True,
                                    include_last_offset=True, device="cuda")
    gpu_cache_size = 1024 * 1024 if layer_type == nve_layers.LayerType.LinearUVM else 0
    layer = make_layer(num_embeddings, embed_size, torch.float32, layer_type, torch.device("cuda"),
                       weight_init=ref.weight, gpu_cache_size=gpu_cache_size, bag_mode=bag_mode,
                       optimize_for_training=True)
    keys_a = torch.tensor([1, 2, 2, 3], dtype=torch.int64, device="cuda")
    keys_b = torch.tensor([4, 5, 6, 1], dtype=torch.int64, device="cuda")
    offsets = torch.tensor([0, 1, 4], dtype=torch.int64, device="cuda")

    def loss(module):
        args = () if bag_mode is None else (offsets,)
        out = torch.cat([module(keys_a, *args), module(keys_b, *args)], dim=1)
        if loss_kind == "sum":
            return out.sum()
        return (out * torch.arange(out.numel(), device="cuda").reshape(out.shape)).sum()

    loss(ref).backward()
    loss(layer).backward()
    torch.cuda.synchronize()
    assert torch.allclose(layer.weight.grad.to_dense(), ref.weight.grad.to_dense())


@pytest.mark.parametrize("layer_type", LINEAR_LAYERS, ids=["gpu", "uvm"])
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize("default_mode", ["sum", "mean", "concat"])
@pytest.mark.skipif(not nve_layers.HAS_TORCH_OPS, reason="torch custom ops not built")
def test_pytorch_bag_mode_override(layer_type, training, default_mode):
    weight = torch.arange(100 * 8, dtype=torch.float32, device="cuda").reshape(100, 8) / 128
    ref_weight = weight.clone().requires_grad_(training)
    bag = make_layer(100, 8, weight.dtype, layer_type, torch.device("cuda"),
                     weight_init=weight, gpu_cache_size=1024 * 1024,
                     bag_mode=default_mode, optimize_for_training=training)
    keys = torch.tensor([1, 2, 2, 3, 4, 5, 6], device="cuda")
    offsets = torch.tensor([0, 2, 2, 7], device="cuda")
    cached_weight = bag.weight

    # Keep all graphs alive across mode switches to verify backward saves each mode.
    outputs, expected_outputs = [], []
    for override in ["concat", "mean", "sum", "concat", None]:
        mode = default_mode if override is None else override
        if mode == "concat":
            out = bag(keys, mode_override=override)
            expected = torch.nn.functional.embedding(keys, ref_weight, sparse=True)
        else:
            out = bag(keys, offsets, mode_override=override)
            expected = torch.nn.functional.embedding_bag(
                keys, ref_weight, offsets, mode=mode, sparse=True, include_last_offset=True)
        torch.testing.assert_close(out, expected)
        assert bag.mode == default_mode
        assert bag.weight is cached_weight
        outputs.append(out)
        expected_outputs.append(expected)

    sample_weights = torch.arange(1, 8, dtype=weight.dtype, device="cuda") / 8
    for mode in ["sum", "mean"]:
        out = bag(keys, offsets, per_sample_weights=sample_weights, mode_override=mode)
        expected = torch.nn.functional.embedding_bag(
            keys, ref_weight, offsets, mode="sum", sparse=True,
            include_last_offset=True, per_sample_weights=sample_weights)
        if mode == "mean":
            # NVE weighted mean normalizes by each bag's sum of weights.
            weight_sums = torch.stack([sample_weights[:2].sum(),
                                       sample_weights[2:2].sum(), sample_weights[2:].sum()])
            expected = expected / weight_sums.clamp_min(1e-8).unsqueeze(1)
        torch.testing.assert_close(out, expected)
        outputs.append(out)
        expected_outputs.append(expected)
    if training:
        sum(output.square().sum() for output in outputs).backward()
        sum(output.square().sum() for output in expected_outputs).backward()
        torch.testing.assert_close(bag.weight.grad.to_dense(), ref_weight.grad.to_dense())


@pytest.mark.parametrize("legacy_ops", [False, True], ids=["torch_ops", "legacy"])
def test_pytorch_bag_backward_fp16_weights_fp32_table(legacy_ops, monkeypatch):
    # LinearUVM forward accepts fp16 per_sample_weights on an fp32 table; backward must too.
    # (GPULayer forward rejects the mismatch.)
    if legacy_ops:
        monkeypatch.setattr(nve_layers, "HAS_TORCH_OPS", False)
    elif not nve_layers.HAS_TORCH_OPS:
        pytest.skip("torch custom ops not built")
    ref = torch.nn.EmbeddingBag(100, 8, mode="sum", sparse=True, include_last_offset=True, device="cuda")
    bag = make_layer(100, 8, torch.float32, nve_layers.LayerType.LinearUVM, torch.device("cuda"),
                     weight_init=ref.weight, gpu_cache_size=1024 * 1024, bag_mode="sum",
                     optimize_for_training=True)
    keys = torch.tensor([1, 2, 2, 3, 4, 5, 6], device="cuda")
    offsets = torch.tensor([0, 2, 2, 7], device="cuda")
    sample_weights = torch.arange(1, 8, dtype=torch.float16, device="cuda") / 8  # exact in fp16

    out = bag(keys, offsets, per_sample_weights=sample_weights)
    expected = ref(keys, offsets, per_sample_weights=sample_weights.float())
    torch.testing.assert_close(out, expected)
    grad = torch.arange(out.numel(), dtype=torch.float32, device="cuda").reshape(out.shape)
    out.backward(grad)
    expected.backward(grad)
    torch.cuda.synchronize()
    torch.testing.assert_close(bag.weight.grad.to_dense(), ref.weight.grad.to_dense())


@pytest.mark.parametrize("default_mode", ["sum", "mean", "concat"])
def test_pytorch_bag_mode_override_validation(default_mode):
    bag = make_layer(100, 8, torch.float32, nve_layers.LayerType.GPULayer,
                     torch.device("cuda"), weight_init=torch.ones(100, 8), bag_mode=default_mode)
    keys = torch.tensor([1, 2], device="cuda")
    offsets = torch.tensor([0, 2], device="cuda")
    for mode in ["max", "", "SUM"]:
        with pytest.raises(ValueError, match="Unsupported pooling mode"):
            bag(keys, offsets, mode_override=mode)
    for mode in ["sum", "mean"]:
        with pytest.raises(ValueError, match="offsets are required"):
            bag(keys, mode_override=mode)
    weights = torch.ones(2, device="cuda")
    for args in [(offsets,), (None, weights), (offsets, weights)]:
        with pytest.raises(ValueError, match="not supported in 'concat' mode"):
            bag(keys, *args, mode_override="concat")
    assert bag.mode == default_mode


if __name__ == "__main__":
    #main(sys.argv[1:])
    test_pytorch_load_from_binary_file()
