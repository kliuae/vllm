# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


def sync_num_offload_blocks_across_workers(num_offload_blocks: int) -> int:
    """All-reduce MIN so every rank allocates the same offload pool size."""
    if not dist.is_initialized():
        return num_offload_blocks

    from vllm.distributed.parallel_state import get_world_group

    world_group = get_world_group()
    if world_group.world_size <= 1:
        return num_offload_blocks

    blocks_tensor = torch.tensor([num_offload_blocks], dtype=torch.int64, device="cpu")
    dist.all_reduce(blocks_tensor, group=world_group.cpu_group, op=dist.ReduceOp.MIN)
    synced = int(blocks_tensor.item())
    if synced != num_offload_blocks:
        logger.info(
            "SimpleCPUOffload: aligned num_offload_blocks from %d to %d "
            "across %d workers",
            num_offload_blocks,
            synced,
            world_group.world_size,
        )
    return synced


def rank_replicated_layers(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig, world_size: int
) -> set[str]:
    """Layers whose KV cache every rank of the world group holds a full copy of."""
    from vllm.v1.core.kv_cache_planning import kv_cache_groups_tp_replicas
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec, UniformTypeKVCacheSpecs

    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    # PP stages and data-parallel peers of the world group hold different KV.
    if world_size == 1 or world_size != tp_size:
        return set()
    dcp_size = parallel_config.decode_context_parallel_size
    layers: set[str] = set()
    for group in kv_cache_config.kv_cache_groups:
        group_spec = group.kv_cache_spec
        for name in group.layer_names:
            spec = (
                group_spec.kv_cache_specs[name]
                if isinstance(group_spec, UniformTypeKVCacheSpecs)
                else group_spec
            )
            replicas = kv_cache_groups_tp_replicas(
                [KVCacheGroupSpec([name], spec)], tp_size, dcp_size
            )
            if replicas == tp_size:
                layers.add(name)
    return layers


def gpu_total_bytes(gpu_config: KVCacheConfig) -> int:
    assert len(gpu_config.kv_cache_tensors) > 0
    # Every KVCacheTensor describes placement within the same backing allocation,
    # so its size is the total GPU KV cache size.
    return gpu_config.kv_cache_tensors[0].size
