# SPDX-License-Identifier: Apache-2.0
import unittest
from random import Random

from source_modules import balance_load as balance


def plan(data, **kw):
    return balance(data, len(data), **{"max_num_seqs": 32, "with_request_indices": True, **kw})


def example(other_peak, heavy, waiting):
    # Seven peer DPs with 13 requests each. Only the maximum matters here.
    peers = [([other_peak - 12] + [1] * 12, 13)] + [([4] * 13, 13) for _ in range(6)]
    peers.insert(4, (heavy + waiting, len(heavy)))
    return peers


def actions(p):
    return p["out_blk"], p["in_blk"], p["freeze"]


class Decisions(unittest.TestCase):
    def test_drop_including_tentative_fill(self):
        # Like step 818, a drop alone beats the 59 -> 40 swap, even at 2%.
        data = example(91, [5, 5, 4, 4, 4, 3, 3, 3, 2, 4, 59, 34], [40])
        for limit in (1, 64):
            p = plan(data, max_iters=limit)[4]
            self.assertEqual(actions(p), ([59], [], True))
            self.assertEqual((p["out_slots"], p["in_slots"]), ([10], []))

    def test_hold_undoes_fill(self):
        # Like 786, the peer at 92 makes the peak reduction too small.
        data = example(92, [5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 59], [40])
        p = plan(data)[4]
        self.assertEqual(actions(p), ([], [], True))
        self.assertEqual((p["out_slots"], p["in_slots"]), ([], []))

    def test_do_not_keep_swap_that_raises_peak(self):
        data = example(182, [7, 6, 7, 5, 4, 4, 3, 3, 3, 4, 39, 36, 49], [33, 33])
        self.assertEqual(actions(plan(data)[4]), ([], [], True))

    def test_keep_swap_if_drop_loses_throughput(self):
        data = example(92, [5, 5, 4, 4, 3, 3, 3, 2, 2, 40, 59], [4])
        p = plan(data, pause_protected=[(4, 10)])[4]
        self.assertEqual(actions(p), ([40], [4], False))
        self.assertEqual((p["out_slots"], p["in_slots"]), ([9], [11]))

    def test_keep_concurrency_on_equal_peak(self):
        data = [([65, 65, 20], 2), ([75], 1)]
        p = plan(data, max_num_seqs=2, min_throughput_gain=0, step_latency_fixed_us=0, pause_protected=[(0, 0)])[0]
        self.assertEqual((p["out_slots"], p["in_slots"]), ([1], [2]))
        self.assertEqual(actions(p), ([65], [20], False))

    def test_full_rank_drop_without_fill(self):
        # Full batch. No free slot for a speculative fill.
        data = example(91, [5, 5, 4, 4, 4, 3, 3, 3, 2, 4, 59, 34, 1], [40])
        p = plan(data, max_num_seqs=13, min_throughput_gain=0)[4]
        self.assertEqual(actions(p), ([59], [], True))

    def test_non_target_ordinary_admission(self):
        data = example(91, [5, 5, 4, 4, 4, 3, 3, 3, 2, 4, 59, 34], [40])
        data[1] = ([4] * 13 + [2], 13)
        p = plan(data)
        self.assertEqual(actions(p[4]), ([59], [], True))
        self.assertEqual(actions(p[1]), ([], [2], False))

    def test_cost_cancels_marginal_drop(self):
        data = example(91, [5, 5, 4, 4, 4, 3, 3, 3, 2, 4, 59, 34], [40])
        self.assertEqual(actions(plan(data, pause_resume_cost_us=2400)[4]), ([], [], True))

    def test_pending_waiting_does_not_override_budget_or_pause_lock(self):
        data = [([200, 60], 1), ([70], 1)]
        locked = [(0, 0)]
        for budget in [1, 2]:
            p = plan(data, pause_protected=locked, admission_by_rank=[(budget, [2]), (0, [])])[0]
            self.assertEqual(p["out_slots"], [])
            self.assertEqual(p["in_slots"], [1] if budget == 2 else [])

    def test_no_new_pause_when_disabled(self):
        data = example(91, [5, 5, 4, 4, 4, 3, 3, 3, 2, 4, 59, 34], [40])
        for opts in (dict(max_iters=0), dict(threshold=10000)):
            self.assertEqual(actions(plan(data, **opts)[4]), ([], [40], False))
        # The existing planner may cancel a newly proposed fill without pausing a resident.
        self.assertEqual(actions(plan(data, max_pauses_per_rank=0)[4]), ([], [], True))

    def test_last_request_and_idle(self):
        for data in [[([], 0), ([], 0)], [([200], 1), ([], 0)]]:
            self.assertTrue(all(not a["out_slots"] for a in plan(data)))

    def test_random_slots_and_headroom(self):
        rng = Random(1234)
        for _ in range(1500):
            n = rng.choice([2, 4, 8])
            cap = rng.randint(1, 9)
            limit = rng.choice([0, 1, 2])
            data, locks, budgets = [], [], []
            for r in range(n):
                count = rng.randint(0, cap)
                waiting = rng.randint(0, 5)
                data.append(([rng.randint(1, 80) for _ in range(count + waiting)], count))
                locks.extend((r, s) for s in range(count) if rng.random() < 0.3)
                budgets.append((rng.randrange(60), [rng.randrange(30) for _ in range(waiting)]))
            opts = dict(
                max_num_seqs=cap,
                pause_protected=locks,
                max_pauses_per_rank=limit,
                threshold=rng.choice([0.05, 5]),
                min_throughput_gain=rng.choice([0, 0.02]),
                step_latency_per_seq_us=rng.choice([0, 30]),
                pause_resume_cost_us=rng.choice([0, 400]),
                admission_by_rank=budgets,
                min_balance_gain=rng.choice([None, 0.01]),
            )
            result = plan(data, **opts)
            compact = plan(data, with_request_indices=False, **opts)
            total = 0
            for r, act in enumerate(result):
                blocks, split = data[r]
                out_, in_ = act["out_slots"], act["in_slots"]
                self.assertEqual(actions(act), actions(compact[r]))
                self.assertEqual(len(out_), len(set(out_)))
                self.assertEqual(len(in_), len(set(in_)))
                self.assertTrue(all(s < split and (r, s) not in locks for s in out_))
                self.assertTrue(all(s >= split for s in in_))
                self.assertEqual(actions(act), ([blocks[s] for s in out_], [blocks[s] for s in in_], not in_))
                self.assertLessEqual(len(out_), limit)
                self.assertLessEqual(split - len(out_) + len(in_), cap)
                self.assertLessEqual(sum(budgets[r][1][s - split] for s in in_), budgets[r][0])
                total += split - len(out_) + len(in_)
            if any(split for _, split in data):
                self.assertGreater(total, 0)
