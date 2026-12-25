# SPDX-License-Identifier: Apache-2.0
"""Local physical-KV admission checks for the DyntraLB scheduler."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class KVGuardConfig:
    enabled: bool = True
    max_usage_ratio: float = 0.95
    growth_tokens: int = 128
    log_interval_steps: int = 64

    @classmethod
    def from_vllm_config(cls, config):
        scheduler = (config.additional_config or {}).get("scheduler_config") or {}
        values = scheduler.get("dyntra_lb_kv_guard", {})
        if not isinstance(values, dict):
            raise ValueError("scheduler_config.dyntra_lb_kv_guard must be an object")
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown dyntra_lb_kv_guard keys: {sorted(unknown)}")
        result = cls(**values)
        if type(result.enabled) is not bool:
            raise ValueError("dyntra_lb_kv_guard.enabled must be a bool")
        if (
            type(result.max_usage_ratio) not in (int, float)
            or not math.isfinite(result.max_usage_ratio)
            or not 0 < result.max_usage_ratio <= 1
        ):
            raise ValueError("dyntra_lb_kv_guard.max_usage_ratio must be in (0, 1]")
        for key, lower in (("growth_tokens", 0), ("log_interval_steps", 1)):
            if type(getattr(result, key)) is not int or getattr(result, key) < lower:
                raise ValueError(f"dyntra_lb_kv_guard.{key} must be an integer >= {lower}")
        return result


class KVAdmissionGuard:
    def __init__(self, policy):
        self.policy = policy
        self._last_log = {}
        self.blocked = 0

    @classmethod
    def from_config(cls, scheduler, config):
        policy = KVGuardConfig.from_vllm_config(config)
        if not policy.enabled:
            return None
        manager = scheduler.kv_cache_manager
        required = {
            "allocate_slots": (manager.allocate_slots, {"reserved_blocks", "has_scheduled_reqs"}),
            "get_num_blocks_to_allocate": (
                manager.coordinator.get_num_blocks_to_allocate,
                {"new_computed_blocks", "num_tokens_main_model", "apply_admission_cap"},
            ),
        }
        for name, (method, keys) in required.items():
            params = inspect.signature(method).parameters
            if not keys <= params.keys() and not any(p.kind == p.VAR_KEYWORD for p in params.values()):
                raise RuntimeError(
                    f"DyntraLB KV guard: incompatible {name} signature; missing {sorted(keys - params.keys())}"
                )
        guard = cls(policy)
        capacity, floor = guard._capacity(scheduler)
        from vllm.logger import logger

        logger.info(
            "[dyntra_lb_kv_guard] enabled DP%d capacity=%d max_usage_ratio=%.4f base_reserve=%d growth_tokens=%d",
            config.parallel_config.data_parallel_rank,
            capacity,
            policy.max_usage_ratio,
            floor,
            policy.growth_tokens,
        )
        return guard

    def _capacity(self, scheduler):
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        null = int(getattr(pool, "null_block", None) is not None)
        capacity = pool.num_gpu_blocks - null
        if capacity <= 0:
            raise RuntimeError("DyntraLB KV guard needs a nonempty physical KV pool")
        # The ratio is an admission budget, not a cap on already-running work.
        floor = max(
            capacity - math.floor(capacity * self.policy.max_usage_ratio),
            manager.watermark_blocks,
        )
        return capacity, floor

    @staticmethod
    def _computed(scheduler, request, kwargs):
        local = request.num_computed_tokens + kwargs.get("num_new_computed_tokens", 0)
        total = local + kwargs.get("num_external_computed_tokens", 0)
        blocks = kwargs.get("new_computed_blocks")
        if blocks is None:
            blocks = scheduler.kv_cache_manager.empty_kv_cache_blocks
        return local, total, blocks.blocks

    def _forecast(self, scheduler, request, kwargs=None, *, growth=None, num_new_tokens=0, future_lookahead=True):
        """Additional blocks only; the coordinator accounts for resident/shared KV."""
        kwargs = kwargs or {}
        manager = scheduler.kv_cache_manager
        local, total, blocks = self._computed(scheduler, request, kwargs)
        placeholders = getattr(request, "num_output_placeholders", 0)
        known = max(
            request.num_tokens,
            getattr(request, "num_tokens_with_spec", request.num_tokens) + placeholders,
            min(total, manager.max_model_len) + num_new_tokens,
        )
        growth = self.policy.growth_tokens if growth is None else growth
        end = manager.max_model_len
        max_tokens = getattr(request, "max_tokens", None)
        prompt = getattr(request, "num_prompt_tokens", None)
        if type(max_tokens) is int and type(prompt) is int and max_tokens >= 0:
            end = min(end, max(known, prompt + max_tokens))
        main = min(known + growth, end)
        lookahead = kwargs.get("num_lookahead_tokens", 0)
        if future_lookahead:
            lookahead = max(lookahead, scheduler.num_lookahead_tokens)
        return manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(main + lookahead, manager.max_model_len),
            new_computed_blocks=blocks,
            num_encoder_tokens=kwargs.get("num_encoder_tokens", 0),
            total_computed_tokens=min(total, manager.max_model_len),
            num_local_computed_tokens=local,
            num_tokens_main_model=main,
            apply_admission_cap=True,
        )

    def _step_cost(self, scheduler, request, num_new_tokens, kwargs):
        # Match allocate_slots' actual allocation query (no admission cap).
        manager = scheduler.kv_cache_manager
        local, total, blocks = self._computed(scheduler, request, kwargs)
        main = min(total, manager.max_model_len) + num_new_tokens
        return manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(main + kwargs.get("num_lookahead_tokens", 0), manager.max_model_len),
            new_computed_blocks=blocks,
            num_encoder_tokens=kwargs.get("num_encoder_tokens", 0),
            total_computed_tokens=total,
            num_local_computed_tokens=local,
            num_tokens_main_model=main,
        )

    @staticmethod
    def _protected(scheduler, excluded):
        # Paused KV already reduces free blocks. Never credit it as released.
        requests = {
            req.request_id: req
            for req in [*scheduler.running, *scheduler._inflight_prefills]
            if req.request_id not in excluded
        }
        return list(requests.values())

    def _log(self, scheduler, phase, request_id, action, free, needed, reserve, capacity):
        step = scheduler.current_step
        key = (phase, action)
        last = self._last_log.get(key)
        if last is not None and step - last < self.policy.log_interval_steps:
            return
        self._last_log[key] = step
        from vllm.logger import logger

        logger.info(
            "[dyntra_lb_kv_guard] DP%d step=%d phase=%s action=%s request_id=%s "
            "free=%d need=%d reserve=%d budget=%d kv_used=%d/%d blocked_total=%d",
            scheduler.vllm_config.parallel_config.data_parallel_rank,
            step,
            phase,
            action,
            request_id,
            free,
            needed,
            reserve,
            max(0, free - reserve),
            capacity - free,
            capacity,
            self.blocked,
        )

    def allocate(self, scheduler, request, num_new_tokens, **kwargs):
        manager = scheduler.kv_cache_manager
        capacity, floor = self._capacity(scheduler)
        free = manager.block_pool.get_num_free_blocks()
        protected = self._protected(scheduler, {request.request_id})
        growth = sum(self._forecast(scheduler, req) for req in protected)
        reserve = max(kwargs.get("reserved_blocks", 0), floor + growth)
        step_need = self._step_cost(scheduler, request, num_new_tokens, kwargs)
        full_now = self._forecast(
            scheduler, request, kwargs, growth=0, num_new_tokens=num_new_tokens, future_lookahead=False
        )
        need = max(step_need, self._forecast(scheduler, request, kwargs, num_new_tokens=num_new_tokens))
        phase = "kv_prefetch" if kwargs.get("delay_cache_blocks", False) else "admission"

        # A fully resident resume must not stall just because the admission
        # margin is exhausted. No new physical blocks are consumed in this case.
        resident = step_need == 0 and full_now == 0
        idle = not protected
        if resident:
            reserve = min(kwargs.get("reserved_blocks", 0), free)
        elif need + reserve > free:
            # A soft admission margin must not strand an otherwise valid large
            # request on an idle rank. Physical fit and the native allocator
            # remain mandatory, and no other active/in-flight request is ignored.
            if idle and max(step_need, full_now) + kwargs.get("reserved_blocks", 0) <= free:
                reserve = kwargs.get("reserved_blocks", 0)
                self._log(
                    scheduler,
                    phase,
                    request.request_id,
                    "idle_progress",
                    free,
                    max(step_need, full_now),
                    reserve,
                    capacity,
                )
            else:
                self.blocked += 1
                scheduler._lb_kv_waiting_for_blocks = True
                self._log(scheduler, phase, request.request_id, "wait", free, need, reserve, capacity)
                return None

        kwargs["reserved_blocks"] = reserve
        # The explicit reserve includes the native watermark; do not add it twice.
        kwargs["has_scheduled_reqs"] = False
        result = manager.allocate_slots(request, num_new_tokens, **kwargs)
        if result is None:
            self.blocked += 1
            scheduler._lb_kv_waiting_for_blocks = True
            self._log(scheduler, phase, request.request_id, "native_wait", free, need, reserve, capacity)
        return result

    def plan_fits(self, scheduler, modifications):
        if not modifications:
            return True
        if "in_req_ids" in modifications:
            ids = list(dict.fromkeys(modifications["in_req_ids"]))
            candidates = [scheduler.requests.get(req_id) for req_id in ids]
        else:
            wanted = list(modifications.get("in_blk", ()))
            candidates = []
            block_size = scheduler.cache_config.block_size
            for request in scheduler._lb_admission_candidates:
                blocks = (len(request.all_token_ids) + block_size - 1) // block_size
                if blocks in wanted:
                    wanted.remove(blocks)
                    candidates.append(request)
            if wanted:
                return False
        if not candidates:
            return True
        if any(req is None for req in candidates):
            return False
        capacity, floor = self._capacity(scheduler)
        free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        protected = self._protected(scheduler, {req.request_id for req in candidates})
        need = sum(self._forecast(scheduler, req) for req in candidates)
        reserve = floor + sum(self._forecast(scheduler, req) for req in protected)
        if need == 0 or need + reserve <= free:
            return True
        self.blocked += 1
        scheduler._lb_kv_waiting_for_blocks = True
        self._log(
            scheduler,
            "plan",
            ",".join(req.request_id for req in candidates),
            "cancel_plan",
            free,
            need,
            reserve,
            capacity,
        )
        return False
