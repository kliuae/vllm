# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache placement for MiniMax-M3 decode engines that keep the rank-owned index
cache under a block-outermost layout.

The rank-owned index cache (``index_rank_owned.py``) reads each index layer's pages
as one run, while the hybrid KV cache manager only saves the DSpark drafter's pages
below its window when one block id is one slab of every other layer's page (a
block-outermost layout). One backing allocation holds both: first the index layers,
each layer's pages in one run, then a slab per block holding the other layers' pages
side by side. Cache groups overlay each other inside the slab, as in
``get_kv_cache_config_from_groups``. A block id therefore costs the index layers'
pages plus one slab, the same bytes as a plain block-outermost placement, and
MoRI-IO still registers one backing.
"""

import math
from collections import defaultdict

from vllm.config import VllmConfig
from vllm.models.minimax_m3.amd import index_rank_owned
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _get_layer_block_stride,
    _get_per_layer_spec,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SparseCacheRole,
)


def is_rank_owned_index(spec: KVCacheSpec) -> bool:
    return (
        isinstance(spec, MLAAttentionSpec)
        and getattr(spec, "cache_role", None) == SparseCacheRole.INDEXER
    )


class _Split:
    """Index layers by spec, other layers by group and spec, and the byte sizes."""

    def __init__(self, kv_cache_groups: list[KVCacheGroupSpec]):
        self.index: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
        self.slab: list[defaultdict[KVCacheSpec, list[str]]] = []
        for group in kv_cache_groups:
            by_spec: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
            for name in group.layer_names:
                spec = _get_per_layer_spec(group, name)
                (self.index if is_rank_owned_index(spec) else by_spec)[spec].append(
                    name
                )
            self.slab.append(by_spec)
        self.index_bytes = sum(
            _get_layer_block_stride(spec) * len(names)
            for spec, names in self.index.items()
        )
        slab_specs = [spec for by_spec in self.slab for spec in by_spec]
        self.alignment = math.lcm(
            1, *(spec.get_block_stride_alignment() for spec in slab_specs)
        )
        self.slab_bytes = round_up(
            max(
                (
                    sum(spec.page_size_bytes * len(n) for spec, n in by_spec.items())
                    for by_spec in self.slab
                ),
                default=0,
            ),
            self.alignment,
        )


def applies(vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroupSpec]) -> bool:
    if not index_rank_owned.enabled() or not kv_cache_groups:
        return False
    if vllm_config.attention_config.hisparse_config is not None:
        return False
    if any(group.host_resident for group in kv_cache_groups):
        return False
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not layout.is_block_outermost:
        return False
    split = _Split(kv_cache_groups)
    return bool(split.index) and split.slab_bytes > 0


class RankOwnedIndexKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Index layers layer-outermost, the other layers block-outermost, one backing."""

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        num_blocks: int,
    ) -> KVCacheConfig:
        if not applies(vllm_config, kv_cache_groups):
            return super().get_kv_cache_config_from_groups(
                vllm_config, kv_cache_groups, num_blocks
            )
        split = _Split(kv_cache_groups)
        # The slab region starts aligned for its pages, so its size can exceed
        # num_blocks * bytes per block by less than one alignment unit.
        slab_base = round_up(split.index_bytes * num_blocks, split.alignment)
        size = slab_base + split.slab_bytes * num_blocks

        tensors: list[KVCacheTensor] = []
        offset = 0
        for spec, names in split.index.items():
            page = _get_layer_block_stride(spec)
            tensors.append(
                KVCacheTensor(
                    size=size,
                    layers=names,
                    layer_stride=page * num_blocks,
                    block_stride=page,
                    offset=offset,
                )
            )
            offset += page * num_blocks * len(names)
        for by_spec in split.slab:
            offset = slab_base
            for spec, names in by_spec.items():
                tensors.append(
                    KVCacheTensor(
                        size=size,
                        layers=names,
                        layer_stride=spec.page_size_bytes,
                        block_stride=split.slab_bytes,
                        offset=offset,
                    )
                )
                offset += spec.page_size_bytes * len(names)

        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    def _get_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
    ) -> int | None:
        if not applies(vllm_config, kv_cache_groups):
            return None
        split = _Split(kv_cache_groups)
        return split.index_bytes + split.slab_bytes
