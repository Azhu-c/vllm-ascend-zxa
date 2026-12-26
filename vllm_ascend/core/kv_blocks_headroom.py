# SPDX-License-Identifier: Apache-2.0
"""Physical KV budgets for DyntraLB admission, prefetch and swaps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KVHeadroom:
    reserve_fraction: float
    growth_tokens: int


def headroom_config(config: Any) -> KVHeadroom | None:
    scheduler = (config.additional_config or {}).get("scheduler_config") or {}
    values = scheduler.get("kv_blocks_headroom")
    if values is None:
        return None
    keys = {"reserve_fraction", "growth_tokens", "report_interval_ms"}
    if not isinstance(values, dict) or set(values) - keys:
        raise ValueError(f"kv_blocks_headroom accepts {sorted(keys)}")
    fraction = values.get("reserve_fraction", 0.05)
    growth = values.get("growth_tokens", 16)
    if type(fraction) not in (int, float) or not 0 <= fraction < 1:
        raise ValueError("kv_blocks_headroom.reserve_fraction must be in [0, 1)")
    if type(growth) is not int or growth < 0:
        raise ValueError("kv_blocks_headroom.growth_tokens must be a nonnegative integer")
    # Keep accepting previous configs. Routing no longer samples pressure.
    interval = values.get("report_interval_ms", 100)
    if type(interval) is not int or interval <= 0:
        raise ValueError("kv_blocks_headroom.report_interval_ms must be a positive integer")
    return KVHeadroom(fraction, growth)


def estimate_kv_blocks(scheduler: Any, request_id: str, tokens: int, computed: int, growth_tokens: int) -> int:
    manager = scheduler.kv_cache_manager
    main_tokens = min(tokens + growth_tokens, manager.max_model_len)
    with_lookahead = min(main_tokens + scheduler.num_lookahead_tokens, manager.max_model_len)
    return manager.coordinator.get_num_blocks_to_allocate(
        request_id=request_id,
        num_tokens=with_lookahead,
        new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=computed,
        num_local_computed_tokens=computed,
        num_tokens_main_model=main_tokens,
        apply_admission_cap=True,
    )


def estimate_request_kv_blocks(scheduler: Any, request: Any, growth_tokens: int) -> int:
    return estimate_kv_blocks(
        scheduler, request.request_id, request.num_tokens, request.num_computed_tokens, growth_tokens
    )


def kv_pool_floor(scheduler: Any, policy: KVHeadroom) -> tuple[int, int]:
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    floor = math.ceil((pool.num_gpu_blocks - 1) * policy.reserve_fraction)
    return pool.get_num_free_blocks(), max(floor, manager.watermark_blocks)


def kv_pool_headroom(scheduler: Any, policy: KVHeadroom) -> tuple[int, int]:
    free, floor = kv_pool_floor(scheduler, policy)
    running_growth = sum(
        estimate_request_kv_blocks(scheduler, request, policy.growth_tokens) for request in scheduler.running
    )
    return free, floor + running_growth


def local_admission_reserve(scheduler: Any, headroom_reserve: int) -> int:
    # Let one request use the entire pool on an idle rank so a prompt that
    # legitimately needs more than the watermarked budget can still progress.
    if not scheduler.running and not scheduler._inflight_prefills:
        return 0
    return headroom_reserve + scheduler._inflight_prefill_reserved_blocks()
