# SPDX-License-Identifier: Apache-2.0
"""CPU lifecycle regressions using methods extracted from the patched source."""

from __future__ import annotations
import __future__

import ast
import time
import unittest
from dataclasses import dataclass
from types import MethodType
from types import SimpleNamespace as NS

from source_modules import ROOT, DyntraLBPausePolicy

SCHEDULER = "vllm_ascend/core/dyntra_lb_scheduler.py"
LOGS = []
Status = NS(
    WAITING="WAITING",
    PREEMPTED="PREEMPTED",
    RUNNING="RUNNING",
    WAITING_FOR_REMOTE_KVS="REMOTE",
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR="GRAMMAR",
)
Policy = NS(FCFS="fcfs", PRIORITY="priority")


@dataclass(eq=False)
class Request:
    request_id: str
    blocks: int = 1
    status: str = "WAITING"
    num_computed_tokens: int = 0
    priority: int = 0
    arrival_time: int = 0
    num_stale_output_tokens: int = 0
    num_in_flight_tokens: int = 0
    drop_stale_output: bool = False
    shared_prefix_boundary: int = 0

    @property
    def num_tokens(self):
        return self.blocks * 128

    @property
    def all_token_ids(self):
        return range(self.num_tokens)

    def __lt__(self, other):
        return (self.priority, self.arrival_time) < (other.priority, other.arrival_time)


class Queue(list):
    def remove_requests(self, requests):
        for request in requests:
            if request in self:
                self.remove(request)

    def add_request(self, request):
        self.append(request)

    def prepend_request(self, request):
        self.insert(0, request)


class Manager:
    def __init__(self, free=1000):
        self.free = free
        self.owned = {}
        self.allocations = []
        self.reject = False
        self.block_pool = NS(get_num_free_blocks=lambda: self.free)

    def get_computed_blocks(self, request):
        return NS(blocks=([],)), 0, 0

    def allocate_slots(self, request, num_new_tokens, **kwargs):
        self.allocations.append((request.request_id, kwargs))
        need = max(0, request.blocks - self.owned.get(request.request_id, 0))
        if self.reject or need + kwargs.get("reserved_blocks", 0) > self.free:
            return None
        self.free -= need
        self.owned[request.request_id] = request.blocks
        return NS(blocks=([request.request_id],))

    def get_blocks(self, request_id):
        return NS(blocks=([request_id],))


class Connector:
    def __init__(self):
        self.answers = {}
        self.queries = []
        self.started = []

    def get_num_new_matched_tokens(self, request, local):
        self.queries.append(request.request_id)
        return self.answers.get(request.request_id, (request.num_tokens - 1, True))

    def update_state_after_alloc(self, request, blocks, tokens):
        self.started.append(request.request_id)


SOURCE = (ROOT / SCHEDULER).read_text()


def methods(source):
    mixin = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "DyntraLBPolicyMixin")
    return {m.name: m for m in mixin.body if isinstance(m, ast.FunctionDef)}


METHODS = methods(SOURCE)
NAMESPACE = {
    "PauseState": NS(UNPAUSED=1),
    "RequestStatus": Status,
    "SchedulingPolicy": Policy,
    "time": time,
    "get_dyntra_lb_request_block_num": lambda s, r: r.blocks,
    "estimate_request_kv_blocks": lambda s, r, growth: max(0, r.blocks - s.kv_cache_manager.owned.get(r.request_id, 0)),
    "kv_pool_headroom": lambda s, config: (s.kv_cache_manager.free, 1),
    "local_admission_reserve": lambda s, reserve: reserve,
    "logger": NS(info=lambda fmt, *args: LOGS.append(fmt % args)),
}
for name in (
    "_lb_can_apply_pair",
    "_lb_plan_fits",
    "_lb_apply_plan",
    "_lb_prioritize_overdue",
    "_waiting_requests_in_schedule_order",
    "_refresh_blocked_waiting_requests",
    "_run_lb_kv_prefetch",
    "prepare_dyntra_lb_step",
    "_lb_defer_unready_exchange",
    "_apply_load_balance_modifications",
    "_can_admit_waiting_request",
    "_has_pending_deliverable_output",
    "_lb_allocate_slots_with_kv_guard",
):
    module = ast.fix_missing_locations(ast.Module(body=[METHODS[name]], type_ignores=[]))
    exec(compile(module, "<patched scheduler method>", "exec", flags=__future__.annotations.compiler_flag), NAMESPACE)


def scheduler(maximum=64, free=1000, connector=True):
    s = NS(
        running=[],
        waiting=Queue(),
        skipped_waiting=Queue(),
        requests={},
        policy=Policy.FCFS,
        current_step=1,
        _pause_state=1,
        num_waiting_for_streaming_input=0,
        max_num_running_reqs=maximum,
        connector=Connector() if connector else None,
        kv_cache_manager=Manager(free),
        _lb_kv_prefetch_enabled=True,
        _lb_prefetch_not_ready_req_ids=set(),
        _lb_admission_candidates=[],
        _lb_admit_req_ids=None,
        modifications=None,
        _lb_kv_headroom=None,
        _lb_kv_guard=None,
        _inflight_prefills=set(),
        _enable_diagnostics=True,
        scheduler_reserve_full_isl=True,
        _lb_paused_req_ids=set(),
        _lb_kv_waiting_for_blocks=False,
        lb_freeze=False,
        completed=set(),
        paused=[],
        promotions=[],
        _lb_pause_policy=DyntraLBPausePolicy(max_pause_steps=4, min_run_steps=4),
    )
    for name, method in NAMESPACE.items():
        if name in METHODS:
            setattr(s, name, MethodType(method, s))

    def is_blocked(status):
        return status in (Status.WAITING_FOR_REMOTE_KVS, Status.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR)

    def promote(request):
        # Simulates the native worker-completion signal, never a timer or
        # optimistic num_computed_tokens value. Production uses native hooks.
        s.promotions.append(request.request_id)
        if request.request_id not in s.completed:
            return False
        s.completed.remove(request.request_id)
        request.status = Status.WAITING
        return True

    def pause(request, timestamp):
        request.status = Status.PREEMPTED
        s._lb_paused_req_ids.add(request.request_id)
        s.waiting.prepend_request(request)
        s.paused.append(request.request_id)
        s._lb_pause_policy.pause(request.request_id, s.current_step)

    s._is_blocked_waiting_status = is_blocked
    s._try_promote_blocked_waiting_request = promote
    s._lb_pause_request = pause
    return s


def add(s, request_id, blocks=1, queue="waiting", status=None, computed=None):
    req = Request(request_id, blocks)
    if status is not None:
        req.status = status
    if computed is not None:
        req.num_computed_tokens = computed
    s.requests[request_id] = req
    getattr(s, queue).append(req)
    if queue == "running" or req.num_computed_tokens:
        s.kv_cache_manager.owned[request_id] = blocks
    return req


def paired_plan(s, old, new, legacy=False):
    result = {"out_blk": [old.blocks], "in_blk": [new.blocks], "freeze": False}
    if not legacy:
        result.update(out_req_ids=[old.request_id], in_req_ids=[new.request_id])
    s.modifications = result
    return result


class LifecycleTests(unittest.TestCase):
    def test_async_prefetch_is_excluded_from_the_first_snapshot(self):
        s = scheduler()
        old = add(s, "old", 47, "running", Status.RUNNING, 47 * 128)
        new = add(s, "new", 38)
        self.assertEqual(s.prepare_dyntra_lb_step(), [])
        self.assertEqual(new.status, Status.WAITING_FOR_REMOTE_KVS)
        self.assertNotIn(new, s.waiting)
        self.assertIn(new, s.skipped_waiting)
        self.assertEqual(s.running, [old])
        self.assertEqual(s.connector.started, ["new"])
        self.assertEqual(s._lb_prefetch_not_ready_req_ids, {"new"})

    def test_pending_kv_is_not_reallocated_across_many_steps(self):
        s = scheduler()
        new = add(s, "new", 38)
        for step in range(1, 10):
            s.current_step = step
            self.assertEqual(s.prepare_dyntra_lb_step(), [])
        self.assertEqual(s.connector.started, ["new"])
        self.assertEqual(len(s.kv_cache_manager.allocations), 1)
        self.assertGreater(new.num_computed_tokens, 0)

    def test_completion_feedback_makes_the_same_request_a_candidate(self):
        s = scheduler()
        new = add(s, "new", 38)
        s.prepare_dyntra_lb_step()
        s.completed.add("new")
        s.current_step += 1
        self.assertEqual(s.prepare_dyntra_lb_step(), [new])
        self.assertEqual(new.status, Status.WAITING)
        self.assertEqual(s.connector.started, ["new"])

    def test_two_phase_lifecycle_retains_old_then_permits_swap(self):
        s = scheduler()
        old = add(s, "old", 63, "running", Status.RUNNING, 63 * 128)
        new = add(s, "new", 61)
        s.prepare_dyntra_lb_step()
        # Even a stale/malicious plan must not pause the original request.
        paired_plan(s, old, new)
        s._apply_load_balance_modifications()
        self.assertEqual(s.running, [old])
        self.assertEqual(s.paused, [])
        s.completed.add("new")
        s.current_step += 1
        self.assertEqual(s.prepare_dyntra_lb_step(), [new])
        free_after_prefetch = s.kv_cache_manager.free
        paired_plan(s, old, new)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, ["old"])
        self.assertEqual(s._lb_admit_req_ids, {"new"})
        self.assertEqual(s.kv_cache_manager.free, free_after_prefetch)

    def test_remote_request_in_main_waiting_is_refreshed_too(self):
        s = scheduler()
        req = add(s, "remote", 4, status=Status.WAITING_FOR_REMOTE_KVS, computed=511)
        s.completed.add(req.request_id)
        self.assertEqual(s.prepare_dyntra_lb_step(), [req])
        self.assertEqual(req.status, Status.WAITING)

    def test_existing_remote_request_is_in_not_ready_result(self):
        s = scheduler()
        req = add(s, "remote", 2, "skipped_waiting", Status.WAITING_FOR_REMOTE_KVS, 255)
        self.assertEqual(s._run_lb_kv_prefetch({req.request_id}), {req.request_id})
        self.assertEqual(s.kv_cache_manager.allocations, [])

    def test_metadata_not_ready_is_excluded_without_allocation(self):
        s = scheduler()
        add(s, "new")
        s.connector.answers["new"] = (None, False)
        self.assertEqual(s.prepare_dyntra_lb_step(), [])
        self.assertEqual(s.kv_cache_manager.allocations, [])

    def test_retry_unknown_metadata_can_later_begin_prefetch(self):
        s = scheduler()
        req = add(s, "new")
        s.connector.answers["new"] = (None, False)
        s.prepare_dyntra_lb_step()
        s.connector.answers.pop("new")
        s.prepare_dyntra_lb_step()
        self.assertEqual(req.status, Status.WAITING_FOR_REMOTE_KVS)
        self.assertEqual(s.connector.started, ["new"])

    def test_native_allocation_rejection_retains_waiting_request(self):
        s = scheduler(free=0)
        req = add(s, "new")
        self.assertEqual(s.prepare_dyntra_lb_step(), [])
        self.assertIn(req, s.waiting)
        self.assertEqual(req.status, Status.WAITING)
        self.assertEqual(s.connector.started, [])

    def test_existing_capacity_guard_still_wraps_prefetch(self):
        s = scheduler()
        req = add(s, "new")
        guarded = []
        s._lb_kv_guard = NS(allocate=lambda *a, **k: guarded.append(a[1].request_id))
        self.assertEqual(s.prepare_dyntra_lb_step(), [])
        self.assertEqual(guarded, [req.request_id])
        self.assertEqual(s.connector.started, [])

    def test_prefetch_bound_counts_existing_pending_loads(self):
        s = scheduler(maximum=2)
        add(s, "old-a", 1, "running", Status.RUNNING, 127)
        add(s, "old-b", 1, "running", Status.RUNNING, 127)
        for i in range(5):
            add(s, f"new-{i}")
        s.prepare_dyntra_lb_step()
        self.assertEqual(len(s.connector.started), 2)
        for _ in range(4):
            s.prepare_dyntra_lb_step()
        self.assertEqual(len(s.connector.started), 2)

    def test_completion_releases_a_prefetch_window_slot(self):
        s = scheduler(maximum=1)
        add(s, "old", 1, "running", Status.RUNNING, 127)
        one = add(s, "one")
        add(s, "two")
        s.prepare_dyntra_lb_step()
        self.assertEqual(s.connector.started, ["one"])
        s.completed.add(one.request_id)
        s.prepare_dyntra_lb_step()
        self.assertEqual(s.connector.started, ["one", "two"])

    def test_local_only_request_is_a_candidate_without_async_load(self):
        s = scheduler()
        req = add(s, "local")
        s.connector.answers[req.request_id] = (0, False)
        self.assertEqual(s.prepare_dyntra_lb_step(), [req])
        self.assertEqual(s.connector.started, [])

    def test_no_connector_keeps_native_candidates(self):
        s = scheduler(connector=False)
        req = add(s, "local")
        self.assertEqual(s.prepare_dyntra_lb_step(), [req])

    def test_disabled_prefetch_does_not_start_transfer(self):
        s = scheduler()
        s._lb_kv_prefetch_enabled = False
        req = add(s, "local")
        self.assertEqual(s.prepare_dyntra_lb_step(), [req])
        self.assertEqual(s.connector.started, [])

    def test_pending_async_output_is_not_a_replacement_candidate(self):
        s = scheduler()
        req = add(s, "paused", 2, status=Status.PREEMPTED, computed=255)
        req.num_stale_output_tokens = 1
        self.assertEqual(s.prepare_dyntra_lb_step(), [])

    def test_unready_grammar_is_not_a_candidate(self):
        s = scheduler()
        add(s, "grammar", status=Status.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR)
        self.assertEqual(s.prepare_dyntra_lb_step(), [])

    def test_ready_preempted_request_from_skipped_queue_is_kept(self):
        s = scheduler()
        req = add(s, "paused", 2, "skipped_waiting", Status.PREEMPTED, 255)
        self.assertEqual(s.prepare_dyntra_lb_step(), [req])

    def test_priority_merge_does_not_ignore_skipped_waiting(self):
        s = scheduler(connector=False)
        s.policy = Policy.PRIORITY
        low = add(s, "low")
        low.priority = 5
        high = add(s, "high", queue="skipped_waiting")
        high.priority = 1
        self.assertEqual(s.prepare_dyntra_lb_step(), [high, low])

    def ready_pair(self):
        s = scheduler(connector=False)
        old = add(s, "old", 47, "running", Status.RUNNING, 47 * 128)
        new = add(s, "new", 38, computed=38 * 128 - 1)
        s.prepare_dyntra_lb_step()
        paired_plan(s, old, new)
        return s, old, new

    def test_reused_id_cannot_replace_original_candidate(self):
        s, old, new = self.ready_pair()
        s.waiting.remove(new)
        add(s, new.request_id, new.blocks, computed=new.num_computed_tokens)
        s._apply_load_balance_modifications()
        self.assertEqual(s.running, [old])
        self.assertEqual(s._lb_admit_req_ids, set())

    def test_lb_pause_waits_for_actual_output_even_with_native_stale_counter(self):
        s = scheduler(connector=False)
        req = add(s, "paused", 2, status=Status.PREEMPTED, computed=255)
        s._lb_paused_req_ids.add(req.request_id)
        req.num_stale_output_tokens = 0
        req.num_in_flight_tokens = 1
        self.assertEqual(s.prepare_dyntra_lb_step(), [])
        req.num_in_flight_tokens = 0
        self.assertEqual(s.prepare_dyntra_lb_step(), [req])

    def test_status_change_after_snapshot_defers_before_pause(self):
        s, old, new = self.ready_pair()
        new.status = Status.WAITING_FOR_REMOTE_KVS
        s._apply_load_balance_modifications()
        self.assertEqual(s.running, [old])
        self.assertEqual(s.paused, [])

    def test_cancelled_in_request_defers_before_pause(self):
        s, old, new = self.ready_pair()
        s.requests.pop(new.request_id)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_in_request_removed_from_both_queues_defers(self):
        s, old, new = self.ready_pair()
        s.waiting.remove(new)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_request_not_in_ready_snapshot_cannot_force_pause(self):
        s, old, new = self.ready_pair()
        s._lb_admission_candidates = []
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_late_deliverable_output_defers_before_pause(self):
        s, old, new = self.ready_pair()
        new.num_stale_output_tokens = 1
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_capacity_guard_can_still_veto_ready_pair(self):
        s, old, new = self.ready_pair()
        s._lb_kv_guard = NS(plan_fits=lambda *args: False)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_legacy_headroom_can_still_veto_ready_pair(self):
        s, old, new = self.ready_pair()
        s._lb_kv_headroom = object()
        s.kv_cache_manager.free = 0
        s.kv_cache_manager.owned.pop(new.request_id)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_legacy_block_only_pair_is_supported(self):
        s, old, new = self.ready_pair()
        paired_plan(s, old, new, legacy=True)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [old.request_id])

    def test_unresolved_legacy_multiset_defers(self):
        s, old, new = self.ready_pair()
        plan = paired_plan(s, old, new, legacy=True)
        plan["in_blk"].append(999)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_multi_in_pair_defers_as_a_whole_when_one_is_unready(self):
        s, old, new = self.ready_pair()
        other = add(s, "other", 2, computed=255)
        s._lb_admission_candidates.append(other)
        other.status = Status.WAITING_FOR_REMOTE_KVS
        s.modifications["in_req_ids"].append(other.request_id)
        s.modifications["in_blk"].append(other.blocks)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])

    def test_out_only_optimization_is_preserved(self):
        s, old, new = self.ready_pair()
        s.modifications.update(in_req_ids=[], in_blk=[], freeze=True)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [old.request_id])

    def test_fill_only_plan_keeps_native_admission(self):
        s, old, new = self.ready_pair()
        new.status = Status.WAITING_FOR_REMOTE_KVS
        s.modifications.update(out_req_ids=[], out_blk=[])
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])
        self.assertEqual(s._lb_admit_req_ids, {new.request_id})

    def test_consumed_plan_does_not_apply_twice(self):
        s, old, new = self.ready_pair()
        s._apply_load_balance_modifications()
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [old.request_id])

    def test_diagnostic_reports_deferred_plan(self):
        s, old, new = self.ready_pair()
        new.status = Status.WAITING_FOR_REMOTE_KVS
        count = len(LOGS)
        s._apply_load_balance_modifications()
        self.assertTrue(any("action=defer_exchange" in x for x in LOGS[count:]))

    def test_force_pause_policy_is_still_honored(self):
        s, old, new = self.ready_pair()
        s._lb_pause_policy.can_pause = lambda *args: False
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])


class ExchangeTests(unittest.TestCase):
    def pair(self):
        s, old, new = LifecycleTests().ready_pair()
        s.current_step = 12
        s._lb_pause_policy.pause("old", 9)
        s._lb_pause_policy.resume("old", 10)
        return s, old, new

    def assert_rejected(self, s, new):
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [])
        self.assertFalse(s._can_admit_waiting_request(new))
        self.assertEqual(s._lb_admit_req_ids, set())
        self.assertTrue(s.lb_freeze)

    def test_resume_guard_blocks_both_halves_and_resets(self):
        s, old, new = self.pair()
        s._apply_load_balance_modifications()
        self.assertEqual(s.running, [old])
        self.assertFalse(s._can_admit_waiting_request(new))
        s._apply_load_balance_modifications()
        self.assertIsNone(s._lb_admit_req_ids)
        self.assertFalse(s.lb_freeze)

    def test_exact_boundary(self):
        s, old, new = self.pair()
        s.current_step = 14
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, ["old"])
        self.assertTrue(s._can_admit_waiting_request(new))

    def test_two_out_one_protected_no_partial_pause(self):
        s, old, new = self.pair()
        a = add(s, "eligible", 29, "running", Status.RUNNING)
        s.running.reverse()
        s.modifications["out_req_ids"].insert(0, a.request_id)
        s.modifications["out_blk"].insert(0, 29)
        self.assert_rejected(s, new)
        self.assertEqual(s.running, [a, old])

    def test_gone_out(self):
        s, old, new = self.pair()
        s.running.clear()
        self.assert_rejected(s, new)

    def test_deferral_never_opens_allowlist(self):
        for kind in ("kv_capacity", "in_not_ready", "no_slots", "paused_or_frozen", "invalid_in"):
            with self.subTest(kind=kind):
                s, old, new = self.pair()
                s.current_step = 14
                if kind == "kv_capacity":
                    s._lb_kv_guard = NS(plan_fits=lambda *args: False)
                elif kind == "in_not_ready":
                    new.status = Status.WAITING_FOR_REMOTE_KVS
                elif kind == "no_slots":
                    s.num_waiting_for_streaming_input = s.max_num_running_reqs
                elif kind == "invalid_in":
                    s.modifications["in_req_ids"] = ["new", "new"]
                else:
                    s._pause_state = 2
                self.assert_rejected(s, new)

    def test_overdue_keeps_priority_after_deferral(self):
        s, old, new = self.pair()
        due = add(s, "due", 7, status=Status.PREEMPTED)
        s._lb_pause_policy.pause("due", 8)
        s._apply_load_balance_modifications()
        self.assertFalse(s._can_admit_waiting_request(new))
        self.assertTrue(s._can_admit_waiting_request(due))
        self.assertEqual(s._lb_admit_req_ids, {"due"})
        self.assertFalse(s.lb_freeze)

    def test_diagnostics_disabled_has_identical_guard(self):
        s, old, new = self.pair()
        s._enable_diagnostics = False
        s._apply_load_balance_modifications()
        self.assertFalse(s._can_admit_waiting_request(new))
        self.assertEqual(s.running, [old])

    def test_ambiguous_legacy_block_pair_deferred(self):
        s, old, new = self.pair()
        s.current_step = 14
        add(s, "another", old.blocks, "running", Status.RUNNING)
        paired_plan(s, old, new, legacy=True)
        s._apply_load_balance_modifications()
        self.assertFalse(s._can_admit_waiting_request(new))
        self.assertEqual(s.paused, [])

    def test_same_size_other_id_is_not_paused_instead(self):
        s, old, new = self.pair()
        other = add(s, "other", old.blocks, "running", Status.RUNNING)
        self.assert_rejected(s, new)
        self.assertEqual(s.running, [old, other])

    def test_min_run_steps_zero_does_not_delay_ready_pair(self):
        s, old, new = self.pair()
        s._lb_pause_policy = DyntraLBPausePolicy(max_pause_steps=4, min_run_steps=0)
        s._lb_pause_policy.pause(old.request_id, 11)
        s._lb_pause_policy.resume(old.request_id, 12)
        s._apply_load_balance_modifications()
        self.assertEqual(s.paused, [old.request_id])
        self.assertTrue(s._can_admit_waiting_request(new))
