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

import os
import gc
import socket
import subprocess
import argparse
import torch
import torch.distributed as dist
import pynve.nve as nve
from pynve.torch.nve_distributed import TorchDistEnv
import pytest
import platform


class RetainingTorchDistEnv(TorchDistEnv):
    """Keep callback buffers alive to verify that their storage is Python-owned."""

    def __init__(self):
        super().__init__()
        self.retained_buffers = []

    def broadcast(self, buffer, size, root=0):
        self.retained_buffers.append(buffer)
        super().broadcast(buffer, size, root)

    def all_gather(self, send_buffer, recv_buffer, size):
        self.retained_buffers.extend((send_buffer, recv_buffer))
        super().all_gather(send_buffer, recv_buffer, size)

def kernel_doesnt_supports_pidfd() -> bool:
    ver = platform.release()
    dot_pos = ver.find('.')
    major = int(ver[:dot_pos])
    ver = ver[dot_pos+1:]
    dot_pos = ver.find('.')
    minor = int(ver[:dot_pos])
    return [major, minor] < [5,6]

def parse_command_line():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="gloo", help="Torch.distributed backend", type=str)
    parser.add_argument("--data_type", default='float32' ,help="Data type (float32, float16)")
    parser.add_argument("--num_table_rows", "-nr", default=1024*1024 ,help="Number of rows in the embedding table", type=int)
    parser.add_argument("--embedding_dim", "-ed", default=128 ,help="Embedding dimension", type=int)
    parser.add_argument("-v", "--verbose", help="increase output verbosity", action="store_true")
    parser.add_argument("--fake_hosts", default=0, type=int,
                        help="Only check TorchDistEnv.single_host() with ranks spread over N fake hostnames")
    args = parser.parse_args()
    return args

@pytest.mark.skipif(kernel_doesnt_supports_pidfd(), reason="Test disabled for unsupported kernel version (pidfd)")
def test_dist_nccl():
    cmd = [
        'torchrun',
        f'--nproc_per_node={torch.cuda.device_count()}',
        os.path.abspath(__file__),
        '--backend=nccl']
    subprocess.check_call(cmd)

@pytest.mark.skipif(kernel_doesnt_supports_pidfd(), reason="Test disabled for unsupported kernel version (pidfd)")
def test_dist_gloo():
    cmd = [
        'torchrun',
        '--nproc_per_node=8',
        os.path.abspath(__file__),
        '--backend=gloo']
    subprocess.check_call(cmd)

@pytest.mark.parametrize("fake_hosts", [1, 2])
def test_dist_single_host_detection(fake_hosts):
    cmd = [
        'torchrun',
        '--nproc_per_node=2',
        os.path.abspath(__file__),
        '--backend=gloo',
        f'--fake_hosts={fake_hosts}']
    subprocess.check_call(cmd)

def check_single_host(fake_hosts):
    # Simulate a multi-node job on one machine: rank r reports hostname "host{r % fake_hosts}".
    rank = dist.get_rank()
    socket.gethostname = lambda: f"host{rank % fake_hosts}"
    env = TorchDistEnv()
    expected = fake_hosts == 1
    assert env.single_host() == expected, f"rank {rank}: single_host()={env.single_host()}, expected {expected}"
    env = None
    gc.collect()

def main():
    args = parse_command_line()
    if (args.verbose):
        print(args)

    dist.init_process_group(backend=args.backend)
    if args.fake_hosts > 0:
        check_single_host(args.fake_hosts)
        dist.destroy_process_group()
        return
    env = RetainingTorchDistEnv()
    match args.data_type:
        case "float32":
            dtype = nve.DataType_t.Float32
        case "float16":
            dtype = nve.DataType_t.Float16
        case _:
            raise RuntimeError("Invalid data type")
    NVL = nve.DistMemBlock(env, args.embedding_dim, args.num_table_rows, dtype)

    # The trampoline must not expose a borrowed view over its stack/vector
    # storage. Retained views have a bytearray owner and remain safe to access
    # after their callback has returned.
    assert env.retained_buffers
    for buffer in env.retained_buffers:
        assert isinstance(buffer.obj, bytearray)
        if buffer.nbytes:
            buffer[0] ^= 0xFF

    # Must explicitly destroy NVL and env before the dist process group, since dist is needed during their destruction
    NVL = None
    env = None
    gc.collect()

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
