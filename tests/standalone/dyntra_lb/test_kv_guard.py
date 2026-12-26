# SPDX-License-Identifier: Apache-2.0
"""Physical allocation and admission with a finite model of the block pool."""

import math
import random
import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from source_modules import load_source

guard_module = load_source("dyntra_lb_kv_guard")
KVAdmissionGuard = guard_module.KVAdmissionGuard
KVGuardConfig = guard_module.KVGuardConfig


@dataclass(eq=False)
class Request:
    request_id: str
    num_tokens: int
    num_computed_tokens: int = 0
    num_output_placeholders: int = 0
    max_tokens: int = 8192
    status: str = "WAITING"

    @property
    def num_tokens_with_spec(self):
        return self.num_tokens

    @property
    def num_prompt_tokens(self):
        return self.num_tokens

    @property
    def all_token_ids(self):
        return range(self.num_tokens)


class Manager:
    """Finite physical pool; own logical slots can include active shared prefixes."""

    def __init__(self, capacity=100, free=None, groups=1, lookahead=0):
        self.capacity = capacity
        self.free = capacity if free is None else free
        self.groups = groups
        self.owned = {}
        self.max_model_len = 65536
        self.watermark_blocks = 0
        self.empty_kv_cache_blocks = NS(blocks=tuple([] for _ in range(groups)))
        self.block_pool = NS(num_gpu_blocks=capacity + 1, null_block=object(), get_num_free_blocks=lambda: self.free)
        self.queries = []
        self.allocations = []
        self.reject_native = False
        self.extra_actual = 0
        self.coordinator = NS(get_num_blocks_to_allocate=self.cost)

    def cost(
        self,
        *,
        request_id,
        num_tokens,
        new_computed_blocks,
        num_encoder_tokens,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
    ):
        self.queries.append(
            dict(
                request_id=request_id,
                num_tokens=num_tokens,
                total_computed_tokens=total_computed_tokens,
                num_local_computed_tokens=num_local_computed_tokens,
                num_tokens_main_model=num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
            )
        )
        active_shared = sum(getattr(block, "ref_cnt", 0) > 0 for group in new_computed_blocks for block in group)
        target = self.groups * math.ceil(num_tokens / 128)
        return max(0, target - self.owned.get(request_id, 0) - active_shared) + (
            0 if apply_admission_cap else self.extra_actual
        )

    def allocate_slots(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        delay_cache_blocks=False,
        num_encoder_tokens=0,
        full_sequence_must_fit=False,
        reserved_blocks=0,
        has_scheduled_reqs=True,
    ):
        self.allocations.append(
            dict(request_id=request.request_id, reserved_blocks=reserved_blocks, has_scheduled_reqs=has_scheduled_reqs)
        )
        local = request.num_computed_tokens + num_new_computed_tokens
        total = local + num_external_computed_tokens
        main = min(total, self.max_model_len) + num_new_tokens
        target = min(main + num_lookahead_tokens, self.max_model_len)
        cost = self.cost(
            request_id=request.request_id,
            num_tokens=target,
            new_computed_blocks=(new_computed_blocks or self.empty_kv_cache_blocks).blocks,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=total,
            num_local_computed_tokens=local,
            num_tokens_main_model=main,
        )
        watermark = self.watermark_blocks if has_scheduled_reqs else 0
        if self.reject_native or cost + reserved_blocks + watermark > self.free:
            return None
        self.free -= cost
        assert self.free >= 0, "physical pool oversubscribed"
        self.owned[request.request_id] = self.groups * math.ceil(target / 128)
        return NS(blocks=((request.request_id,),))

    def get_computed_blocks(self, request):
        return self.empty_kv_cache_blocks, 0, 0

    def get_blocks(self, request_id):
        return NS(blocks=((request_id,),))


def scheduler(capacity=100, free=None, ratio=0.9, growth=0, groups=1, lookahead=0):
    manager = Manager(capacity, free, groups)
    cfg = NS(
        additional_config={
            "scheduler_config": {
                "dyntra_lb_kv_guard": {
                    "max_usage_ratio": ratio,
                    "growth_tokens": growth,
                    "log_interval_steps": 64,
                }
            }
        },
        parallel_config=NS(data_parallel_rank=3),
    )
    s = NS(
        kv_cache_manager=manager,
        vllm_config=cfg,
        running=[],
        _inflight_prefills=set(),
        current_step=1,
        num_lookahead_tokens=lookahead,
        _lb_paused_req_ids=set(),
        _lb_kv_headroom=None,
        requests={},
        cache_config=NS(block_size=128),
        _lb_admission_candidates=[],
        scheduler_reserve_full_isl=True,
    )
    s._lb_kv_guard = KVAdmissionGuard.from_config(s, cfg)
    return s


def active(s, request_id="active", blocks=1, tokens=None, inflight=False):
    request = Request(request_id, tokens or blocks * 128, blocks * 128, status="RUNNING")
    s.kv_cache_manager.owned[request_id] = blocks
    s.requests[request_id] = request
    if inflight:
        s._inflight_prefills.add(request)
    else:
        s.running.append(request)
    return request


def allocate(s, req, tokens=None, **kwargs):
    return s._lb_kv_guard.allocate(s, req, req.num_tokens if tokens is None else tokens, **kwargs)


class GuardTests(unittest.TestCase):
    def setUp(self):
        # The guard imports its logger only to emit diagnostics.
        self.logger = MagicMock()
        ctx = patch.dict(sys.modules, {"vllm.logger": NS(logger=self.logger)})
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_pool_capacity_excludes_null_and_rounds_reserve_up(self):
        s = scheduler(capacity=3237, ratio=0.95)
        self.assertEqual(s._lb_kv_guard._capacity(s), (3237, 162))

    def test_headroom_preserves_running_growth_watermark_and_inflight(self):
        headroom = load_source("kv_blocks_headroom")
        s = scheduler(capacity=100, free=40)
        s._inflight_prefill_reserved_blocks = lambda: 3
        config = s.vllm_config.additional_config["scheduler_config"]
        config["kv_blocks_headroom"] = {"reserve_fraction": 0.10, "growth_tokens": 16}
        policy = headroom.headroom_config(s.vllm_config)
        self.assertEqual(headroom.local_admission_reserve(s, 10), 0)
        active(s, tokens=128)
        self.assertEqual(headroom.kv_pool_headroom(s, policy), (40, 11))
        s.kv_cache_manager.watermark_blocks = 12
        free, reserve = headroom.kv_pool_headroom(s, policy)
        self.assertEqual(free - headroom.local_admission_reserve(s, reserve), 24)

    def test_equal_budget_passes(self):
        s = scheduler(free=50)
        active(s)
        self.assertIsNotNone(allocate(s, Request("new", 40 * 128)))
        self.assertEqual(s.kv_cache_manager.free, 10)

    def test_over_budget_waits_without_allocation(self):
        s = scheduler(free=50)
        active(s)
        self.assertIsNone(allocate(s, Request("new", 41 * 128)))
        self.assertEqual(s.kv_cache_manager.allocations, [])
        self.assertEqual(s._lb_kv_guard.blocked, 1)

    def test_successive_candidates_share_one_real_free_pool(self):
        s = scheduler(free=60)
        active(s)
        first = Request("first", 30 * 128)
        self.assertIsNotNone(allocate(s, first))
        s.running.append(first)
        self.assertIsNone(allocate(s, Request("second", 30 * 128)))
        self.assertEqual(s.kv_cache_manager.free, 30)

    def test_paused_kv_is_not_credited_as_free(self):
        s = scheduler(free=2)
        s._lb_paused_req_ids.add("paused")
        self.assertIsNone(allocate(s, Request("new", 3 * 128)))
        self.assertEqual(s.kv_cache_manager.free, 2)

    def test_zero_allocation_resident_resume_can_progress(self):
        s = scheduler(free=0, growth=128)
        req = Request("paused", 128, 127, status="PREEMPTED")
        s.kv_cache_manager.owned[req.request_id] = 1
        s._lb_paused_req_ids.add(req.request_id)
        self.assertIsNotNone(allocate(s, req, tokens=1))
        self.assertEqual(s.kv_cache_manager.free, 0)

    def test_running_growth_and_mtp_lookahead_are_protected(self):
        s = scheduler(free=4, ratio=1.0, growth=128, lookahead=3)
        active(s)
        self.assertIsNone(allocate(s, Request("new", 128), num_lookahead_tokens=3))
        # Each request needs 3 total slots (128 current + 128 growth + 3 lookahead).
        self.assertTrue(any(q["num_tokens"] == 259 for q in s.kv_cache_manager.queries))

    def test_inflight_request_shared_with_running_is_counted_once(self):
        s = scheduler(free=3, ratio=1.0, growth=128)
        req = active(s)
        s._inflight_prefills.add(req)
        self.assertIsNotNone(allocate(s, Request("new", 128)))

    def test_unallocated_inflight_prefill_tail_is_reserved(self):
        s = scheduler(free=8, ratio=1.0)
        active(s, tokens=1024, blocks=1, inflight=True)
        self.assertIsNone(allocate(s, Request("new", 256)))

    def test_active_shared_prefix_is_not_double_counted(self):
        s = scheduler(free=5, ratio=1.0)
        active(s)
        cached = NS(blocks=([NS(ref_cnt=2) for _ in range(8)],))
        req = Request("new", 1280)
        self.assertIsNotNone(allocate(s, req, tokens=256, num_new_computed_tokens=1024, new_computed_blocks=cached))
        self.assertEqual(s.kv_cache_manager.free, 3)

    def test_free_cached_prefix_blocks_still_cost_physical_slots_when_pinned(self):
        s = scheduler(free=5, ratio=1.0)
        active(s)
        cached = NS(blocks=([NS(ref_cnt=0) for _ in range(8)],))
        self.assertIsNone(
            allocate(s, Request("new", 1280), tokens=256, num_new_computed_tokens=1024, new_computed_blocks=cached)
        )

    def test_multiple_groups_use_coordinator_cost(self):
        s = scheduler(free=5, ratio=1.0, groups=3)
        active(s, blocks=3)
        self.assertIsNone(allocate(s, Request("new", 256)))

    def test_actual_allocation_can_exceed_recycling_admission_estimate(self):
        s = scheduler(free=2, ratio=1.0)
        active(s)
        s.kv_cache_manager.extra_actual = 2
        self.assertIsNone(allocate(s, Request("new", 128)))

    def test_idle_large_request_uses_real_capacity_to_avoid_starvation(self):
        s = scheduler()
        self.assertIsNotNone(allocate(s, Request("large", 95 * 128)))
        self.assertEqual(s.kv_cache_manager.free, 5)

    def test_idle_exception_never_oversubscribes_physical_pool(self):
        s = scheduler()
        self.assertIsNone(allocate(s, Request("too_large", 101 * 128)))

    def test_idle_exception_preserves_explicit_native_reservations(self):
        s = scheduler()
        self.assertIsNone(allocate(s, Request("large", 95 * 128), reserved_blocks=20))

    def test_zero_allocation_remote_load_does_not_require_future_mtp_slots(self):
        s = scheduler(free=0, growth=128, lookahead=3)
        req = Request("remote", 128)
        s.kv_cache_manager.owned[req.request_id] = 1
        self.assertIsNotNone(
            allocate(
                s, req, tokens=0, num_external_computed_tokens=128, num_lookahead_tokens=0, delay_cache_blocks=True
            )
        )

    def test_idle_exception_does_not_ignore_an_inflight_load(self):
        s = scheduler(free=99)
        active(s, inflight=True)
        self.assertIsNone(allocate(s, Request("large", 95 * 128)))

    def test_native_failure_does_not_retry_or_mutate_ownership(self):
        s = scheduler()
        s.kv_cache_manager.reject_native = True
        self.assertIsNone(allocate(s, Request("new", 128)))
        self.assertEqual(len(s.kv_cache_manager.allocations), 1)
        self.assertEqual(s.kv_cache_manager.owned, {})

    def test_legacy_reserve_is_preserved_and_watermark_not_added_twice(self):
        s = scheduler(free=50)
        active(s)
        s.kv_cache_manager.watermark_blocks = 5
        self.assertIsNotNone(allocate(s, Request("new", 20 * 128), reserved_blocks=30))
        call = s.kv_cache_manager.allocations[-1]
        self.assertEqual(call["reserved_blocks"], 30)
        self.assertFalse(call["has_scheduled_reqs"])

    def test_chunked_prefill_is_checked_for_full_current_sequence(self):
        s = scheduler(free=20)
        active(s)
        self.assertIsNone(allocate(s, Request("long_prompt", 30 * 128), tokens=128))

    def test_padding_and_placeholders_are_included(self):
        s = scheduler(free=3, ratio=1.0)
        active(s)
        req = Request("new", 128, 127, num_output_placeholders=129)
        self.assertIsNotNone(allocate(s, req, tokens=1))
        self.assertTrue(any(q["num_tokens_main_model"] == 257 for q in s.kv_cache_manager.queries))

    def test_plan_cost_sums_candidates_without_crediting_outgoing_blocks(self):
        s = scheduler(free=15)
        active(s, blocks=85)
        s.requests.update(a=Request("a", 3 * 128), b=Request("b", 3 * 128))
        self.assertFalse(s._lb_kv_guard.plan_fits(s, {"in_req_ids": ["a", "b"], "out_req_ids": ["active"]}))

    def test_missing_plan_candidate_cancels(self):
        s = scheduler()
        self.assertFalse(s._lb_kv_guard.plan_fits(s, {"in_req_ids": ["gone"]}))

    def test_plan_with_no_incoming_requests_passes(self):
        s = scheduler(free=0)
        self.assertTrue(s._lb_kv_guard.plan_fits(s, {"in_req_ids": [], "out_req_ids": ["paused"]}))

    def test_invalid_configuration_is_rejected(self):
        for values in (
            {"enabled": 1},
            {"max_usage_ratio": 0},
            {"max_usage_ratio": float("nan")},
            {"max_usage_ratio": 1.1},
            {"growth_tokens": -1},
            {"growth_tokens": True},
            {"log_interval_steps": 0},
            {"typo": 1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                KVGuardConfig.from_vllm_config(
                    NS(additional_config={"scheduler_config": {"dyntra_lb_kv_guard": values}})
                )

    def test_disabled_config_does_not_require_runtime_apis(self):
        cfg = NS(additional_config={"scheduler_config": {"dyntra_lb_kv_guard": {"enabled": False}}})
        self.assertIsNone(KVAdmissionGuard.from_config(NS(), cfg))

    def test_incompatible_native_api_fails_early(self):
        s = scheduler()
        s.kv_cache_manager.allocate_slots = lambda request, tokens: None
        with self.assertRaises(RuntimeError):
            KVAdmissionGuard.from_config(s, s.vllm_config)

    def test_randomized_finite_pool_has_no_oversubscription(self):
        rng = random.Random(1234)
        s = scheduler(capacity=3237, ratio=0.95, growth=128, lookahead=3)
        admitted = blocked = 0
        for i in range(4000):
            s.current_step += 1
            if s.running and rng.random() < 0.4:
                finished = s.running.pop(rng.randrange(len(s.running)))
                s.kv_cache_manager.free += s.kv_cache_manager.owned.pop(finished.request_id)
            req = Request(str(i), rng.randint(1, 100) * 128)
            result = allocate(s, req, num_lookahead_tokens=3)
            if result is not None:
                admitted += 1
                req.num_computed_tokens = req.num_tokens
                s.running.append(req)
            else:
                blocked += 1
            self.assertGreaterEqual(s.kv_cache_manager.free, 0)
            self.assertEqual(s.kv_cache_manager.free + sum(s.kv_cache_manager.owned.values()), 3237)
        self.assertGreater(admitted, 100)
        self.assertGreater(blocked, 100)
