# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache group accessors for this connector on images from before #61452.

Those images describe a group as a KVCacheGroupSpec (layer_names plus one
kv_cache_spec, possibly a UniformTypeKVCacheSpecs) instead of a KVCacheGroup
(kv_cache_specs, manager_config, block_size). Mamba groups need the manager
parameters only the newer API carries, so they are refused on the older one.
"""

from typing import Any

from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheSpec


def has_group_manager_api(group: Any) -> bool:
    return hasattr(group, "manager_config")


def _spec(group: Any) -> Any:
    spec = group.kv_cache_spec
    return getattr(spec, "first_spec", spec)


def group_specs(group: Any) -> dict[str, KVCacheSpec]:
    if has_group_manager_api(group):
        return group.kv_cache_specs
    specs = getattr(group.kv_cache_spec, "kv_cache_specs", None)
    if specs:
        return dict(specs)
    return {name: group.kv_cache_spec for name in group.layer_names}


def group_distinct_specs(group: Any) -> tuple[KVCacheSpec, ...]:
    if has_group_manager_api(group):
        return group.distinct_specs
    return tuple(dict.fromkeys(group_specs(group).values()))


def group_block_size(group: Any) -> int:
    if has_group_manager_api(group):
        return group.block_size
    return group.kv_cache_spec.block_size


def group_manager_cls(group: Any) -> type:
    if has_group_manager_api(group):
        return group.manager_cls
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    manager_cls = KVCacheSpecRegistry.get_manager_class(_spec(group), group.role)
    if manager_cls is None:
        raise NotImplementedError(
            f"MoRIIO: no KV cache manager registered for {type(_spec(group))}"
        )
    return manager_cls


def is_mamba_group(group: Any) -> bool:
    is_mamba = issubclass(group_manager_cls(group), MambaManager)
    if is_mamba and not has_group_manager_api(group):
        raise NotImplementedError(
            "MoRIIO transfers Mamba state only with the KVCacheGroup API (#61452)"
        )
    return is_mamba


def group_sliding_window(group: Any) -> int:
    """The group's sliding window in tokens, 0 for other managers."""
    if not issubclass(group_manager_cls(group), SlidingWindowManager):
        return 0
    if has_group_manager_api(group):
        return group.manager_config.params.sliding_window
    return _spec(group).sliding_window
