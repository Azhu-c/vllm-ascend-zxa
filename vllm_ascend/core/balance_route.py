# SPDX-License-Identifier: Apache-2.0
"""Live BR-0 planner, adapted from BalanceRoute fdd2a697 (Algorithms 2/3).

Changed: stdlib-only snapshot interface; H=0 only; no oracle output lengths.
The API ledger includes dispatched requests awaiting KV as conservative load.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

from vllm_ascend import envs


@dataclass(frozen=True)
class Settings:
    candidates: int = 4
    greedy_slots: int = 7
    collect_ms: float = 1.0
    pool_limit: int = 4096
    pool_timeout: float = 120.0

    def __post_init__(self):
        if type(self.candidates) is not int or not 1 <= self.candidates <= 16:
            raise ValueError("BR candidates must be in [1,16]")
        if type(self.greedy_slots) is not int or self.greedy_slots < 0:
            raise ValueError("BR greedy_slots must be nonnegative")
        if type(self.pool_limit) is not int or self.pool_limit < 1:
            raise ValueError("BR pool_limit must be positive")
        if not math.isfinite(self.collect_ms) or not 0 <= self.collect_ms <= 100:
            raise ValueError("BR collect_ms must be in [0,100]")
        if not math.isfinite(self.pool_timeout) or self.pool_timeout <= 0:
            raise ValueError("BR pool_timeout must be positive")

    @classmethod
    def from_env(cls):
        return cls(
            candidates=int(envs.VLLM_ASCEND_BR_CANDIDATES),
            greedy_slots=int(envs.VLLM_ASCEND_BR_GREEDY_SLOTS),
            collect_ms=float(envs.VLLM_ASCEND_BR_COLLECT_MS),
            pool_limit=int(envs.VLLM_ASCEND_BR_POOL_LIMIT),
            pool_timeout=float(envs.VLLM_ASCEND_BR_POOL_TIMEOUT_S),
        )


def enabled():
    value = envs.VLLM_ASCEND_BALANCEROUTE
    if value not in ("0", "1"):
        raise ValueError("VLLM_ASCEND_BALANCEROUTE must be 0 or 1")
    return value == "1"


def fscore(size, load, envelope, workers):
    return size - workers * max(size - (envelope - load), 0)


def plan(lengths, counts, loads, batch_limit, settings=None):
    """Return [(request_id, rank)] using pooled, two-stage BR-0.

    lengths preserves arrival order. Snapshots are copied, never mutated.
    Stage 2 exactly enumerates a prompt-descending candidate window (R<=16).
    This is a request-slot constraint, not a physical KV-block reservation.
    """
    if settings is None:
        settings = Settings()
    if not counts or len(counts) != len(loads) or batch_limit < 1:
        raise ValueError("Invalid worker snapshot")
    if any(type(x) is not int or x < 0 for x in [*counts, *loads]):
        raise ValueError("Worker counts/loads must be nonnegative integers")
    if any(type(x) is not int or x < 0 for x in lengths.values()):
        raise ValueError("Prompt lengths must be nonnegative integers")
    remaining = dict(lengths)
    load = list(loads)
    capacity = [max(batch_limit - n, 0) for n in counts]
    result = []
    workers = len(load)

    def admit(ids, rank):
        for rid in ids:
            load[rank] += remaining.pop(rid)
            capacity[rank] -= 1
            result.append((rid, rank))

    while remaining and sum(capacity) > settings.greedy_slots:
        rank = max(range(workers), key=lambda g: (capacity[g], -load[g], -g))
        envelope = max(load)
        rid = max(remaining, key=lambda r: fscore(remaining[r], load[rank], envelope, workers))
        admit([rid], rank)

    while remaining and any(capacity):
        envelope = max(load)
        rank = max((g for g in range(workers) if capacity[g]), key=lambda g: (capacity[g], envelope - load[g], -g))
        candidates = sorted(remaining, key=lambda r: -remaining[r])[: settings.candidates]
        best_ids, best_score = None, -math.inf
        for size in range(1, min(capacity[rank], len(candidates)) + 1):
            for subset in combinations(candidates, size):
                score = fscore(sum(remaining[r] for r in subset), load[rank], envelope, workers)
                if score > best_score:
                    best_ids, best_score = subset, score
        if best_score <= 0:
            best_ids = [max(candidates, key=lambda r: fscore(remaining[r], load[rank], envelope, workers))]
        admit(best_ids, rank)
    return result
