# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only DyntraLB planner; no torch or vLLM runtime is required."""

from collections.abc import Sequence
from typing import Literal, NamedTuple, TypedDict


class _RequestItem(TypedDict):
    blk_num: int
    newly_added: bool
    slot: int
    admission_blocks: int


class _CardData(TypedDict):
    card_idx: int
    running: list[_RequestItem]
    waiting: list[_RequestItem]
    tot_blk: int
    admission_budget: int | None


class _Modification(TypedDict):
    out_blk: list[int]
    in_blk: list[int]
    freeze: bool


class IndexedModification(_Modification, total=False):
    out_slots: list[int]
    in_slots: list[int]


class _NetScore(NamedTuple):
    peak: int
    bubble: float
    throughput: float


def _cp_protected_slots(cards: Sequence[_CardData], min_blocks: int, max_pairs: int) -> set[tuple[int, int]]:
    """At most one owner per idle helper, only for explicit CP runs."""
    limit = min(sum(not card["running"] for card in cards), max_pairs)
    if limit <= 0:
        return set()
    candidates = sorted(
        (
            (item["blk_num"], card["card_idx"], item["slot"])
            for card in cards
            for item in card["running"]
            if item["blk_num"] >= min_blocks
        ),
        reverse=True,
    )
    owners: dict[int, int] = {}
    for _, rank, slot in candidates:
        owners.setdefault(rank, slot)
        if len(owners) == limit:
            break
    return set(owners.items())


def balance_load(
    requests_by_rank: Sequence[tuple[Sequence[int], int]],
    dev_num: int,
    max_num_seqs: int | None = None,
    max_iters: int = 64,
    threshold: float = 5,
    *,
    min_throughput_gain: float = 0.02,
    step_latency_fixed_us: float = 20000.0,
    step_latency_per_block_us: float = 19.2,
    step_latency_per_seq_us: float = 0.0,
    pause_resume_cost_us: float = 0.0,
    gain_horizon_steps: int = 4,
    min_balance_gain: float | None = None,
    max_balance_throughput_loss: float = 0.0,
    admission_by_rank: Sequence[tuple[int, Sequence[int]]] | None = None,
    with_request_indices: bool = False,
    max_pauses_per_rank: int = 1,
    cp_min_blocks: int | None = None,
    cp_max_pairs: int = 1,
    pause_protected: Sequence[tuple[int, int]] = (),
) -> list[IndexedModification]:
    if dev_num <= 0:
        raise ValueError("dev_num must be positive")
    # Keep protected requests in every load and slot count. The final choice
    # may cancel proposed pauses, but never adds a new outgoing slot.
    pause_locked = set(pause_protected)
    modifications: list[IndexedModification] = [{"out_blk": [], "in_blk": [], "freeze": False} for _ in range(dev_num)]

    def calc_bubble(cards_info: Sequence[_CardData]) -> float:
        tot_blks = [c["tot_blk"] for c in cards_info]
        max_blk = max(tot_blks)
        avg_blk = sum(tot_blks) / dev_num
        if threshold < 1:
            return (max_blk - avg_blk) / max_blk if max_blk > 0 else 0.0
        return max_blk - avg_blk

    def rank_cost(blocks: int, count: int) -> float:
        return step_latency_per_block_us * blocks + step_latency_per_seq_us * count

    def other_rank_cost(card: _CardData) -> float:
        return max(
            (rank_cost(c["tot_blk"], len(c["running"])) for c in cards_data if c is not card),
            default=0.0,
        )

    def debit_admission(card: _CardData, blocks: int) -> None:
        budget = card["admission_budget"]
        if budget is not None:
            card["admission_budget"] = budget - blocks

    def fits_admission(card: _CardData, blocks: int) -> bool:
        budget = card["admission_budget"]
        return budget is None or blocks <= budget

    pause_step_cost = pause_resume_cost_us / gain_horizon_steps

    def perform_swap(
        run_item: _RequestItem,
        wait_item: _RequestItem,
        card: _CardData,
    ) -> None:
        debit_admission(card, wait_item["admission_blocks"] - run_item["admission_blocks"])
        card["tot_blk"] += wait_item["blk_num"] - run_item["blk_num"]
        card["running"].remove(run_item)
        card["waiting"].remove(wait_item)
        card["running"].append(wait_item)
        card["waiting"].append(run_item)

    def perform_pull_in(
        wait_item: _RequestItem,
        card: _CardData,
    ) -> None:
        debit_admission(card, wait_item["admission_blocks"])
        card["tot_blk"] += wait_item["blk_num"]
        card["waiting"].remove(wait_item)
        card["running"].append(wait_item)

    def fill_running_from_waiting(card: _CardData) -> bool:
        if max_num_seqs is None:
            return False
        pulled_any = False
        while len(card["running"]) < max_num_seqs and card["waiting"]:
            item = card["waiting"][0]
            if not fits_admission(card, item["admission_blocks"]):
                break
            item["newly_added"] = True
            perform_pull_in(item, card)
            pulled_any = True
        return pulled_any

    def find_best_swap(
        card: _CardData,
        mode: Literal["increase", "decrease"],
    ) -> tuple[_RequestItem, _RequestItem] | None:
        target_avg = sum(c["tot_blk"] for c in cards_data) / dev_num
        best_swap: tuple[_RequestItem, _RequestItem] | None = None
        best_dist = abs(card["tot_blk"] - target_avg)
        best_newly_added = False
        originals = original_running[card["card_idx"]]
        selected = {item["slot"] for item in card["running"]}
        paused_count = len(originals.keys() - selected)
        old_max = max(c["tot_blk"] for c in cards_data)
        other_max = max((c["tot_blk"] for c in cards_data if c is not card), default=0)
        count = len(card["running"])
        other_cost = other_rank_cost(card)
        old_latency = step_latency_fixed_us + max(other_cost, rank_cost(card["tot_blk"], count))
        old_bubble = old_max - target_avg

        for run_item in card["running"]:
            if (card["card_idx"], run_item["slot"]) in pause_locked:
                continue
            for wait_item in card["waiting"]:
                new_paused_count = paused_count + (run_item["slot"] in originals) - (wait_item["slot"] in originals)
                if new_paused_count > max_pauses_per_rank:
                    continue
                if not fits_admission(card, wait_item["admission_blocks"] - run_item["admission_blocks"]):
                    continue
                delta = wait_item["blk_num"] - run_item["blk_num"]
                if mode == "increase" and delta <= 0:
                    continue
                if mode == "decrease" and delta >= 0:
                    continue
                new_tot = card["tot_blk"] + delta
                # Reducing distance to the average is insufficient: increasing
                # the global maximum makes every decoding request slower.
                new_max = max(new_tot, other_max)
                if new_max > old_max:
                    continue
                new_avg = target_avg + delta / dev_num
                if not run_item["newly_added"]:
                    new_latency = step_latency_fixed_us + max(other_cost, rank_cost(new_tot, count))
                    # A resident request's KV stays pinned during a DyntraLB pause.
                    # Charge only a net new pause of an original running request.
                    extra_cost = pause_step_cost * max(new_paused_count - paused_count, 0)
                    gain = old_latency / (new_latency + extra_cost) - 1
                    if new_max == old_max and min_balance_gain is not None:
                        balance_gain = (old_bubble - (new_max - new_avg)) / old_bubble if old_bubble > 0 else 0.0
                        if (
                            balance_gain < min_balance_gain
                            or new_latency > old_latency
                            or gain < -max_balance_throughput_loss
                        ):
                            continue
                    elif gain < min_throughput_gain:
                        continue
                new_dist = abs(new_tot - new_avg)
                run_newly_added = run_item.get("newly_added", False)
                if new_dist < best_dist or (new_dist == best_dist and run_newly_added and not best_newly_added):
                    best_dist = new_dist
                    best_swap = (run_item, wait_item)
                    best_newly_added = run_newly_added
        return best_swap

    def try_drop_for_throughput(max_card: _CardData) -> bool:
        card_idx = max_card["card_idx"]
        total_reqs = sum(len(c["running"]) for c in cards_data)
        if total_reqs <= 1:
            return False

        max_blk = max_card["tot_blk"]
        count = len(max_card["running"])
        other_cost = other_rank_cost(max_card)
        current_latency = step_latency_fixed_us + max(other_cost, rank_cost(max_blk, count))
        current_tp = total_reqs / current_latency
        best_drop: _RequestItem | None = None
        required_tp = current_tp * (1 + min_throughput_gain)
        best_tp = required_tp
        best_newly_added = False
        originals = original_running[card_idx]
        selected = {item["slot"] for item in max_card["running"]}
        paused_count = len(originals.keys() - selected)

        for run_item in max_card["running"]:
            if (card_idx, run_item["slot"]) in pause_locked:
                continue
            if paused_count + (run_item["slot"] in originals) > max_pauses_per_rank:
                continue
            new_cost = rank_cost(max_blk - run_item["blk_num"], count - 1)
            extra_cost = pause_step_cost if run_item["slot"] in originals else 0.0
            new_latency = step_latency_fixed_us + max(other_cost, new_cost) + extra_cost
            new_tp = (total_reqs - 1) / new_latency
            run_newly_added = run_item.get("newly_added", False)
            if new_tp < required_tp:
                continue
            if (
                best_drop is None
                or new_tp > best_tp
                or (new_tp == best_tp and run_newly_added and not best_newly_added)
            ):
                best_tp = new_tp
                best_drop = run_item
                best_newly_added = run_newly_added

        if best_drop:
            debit_admission(max_card, -best_drop["admission_blocks"])
            max_card["tot_blk"] -= best_drop["blk_num"]
            max_card["running"].remove(best_drop)
            max_card["waiting"].append(best_drop)
            return True
        return False

    cards_data: list[_CardData] = []
    for rank in range(dev_num):
        blks, split = requests_by_rank[rank] if rank < len(requests_by_rank) else ([], 0)
        budget, admission_blocks = admission_by_rank[rank] if admission_by_rank is not None else (None, ())
        running: list[_RequestItem] = []
        waiting: list[_RequestItem] = []
        tot_run_blk = 0
        for index, blk_num in enumerate(blks):
            if blk_num == 0:
                break
            req_obj: _RequestItem = {
                "blk_num": blk_num,
                "newly_added": False,
                "slot": index,
                "admission_blocks": admission_blocks[index - split] if budget is not None and index >= split else 0,
            }
            if index < split:
                running.append(req_obj)
                tot_run_blk += blk_num
            else:
                waiting.append(req_obj)
        cards_data.append(
            {
                "card_idx": rank,
                "running": running,
                "waiting": waiting,
                "tot_blk": tot_run_blk,
                "admission_budget": budget,
            }
        )

    original_running = [{item["slot"]: item["blk_num"] for item in c["running"]} for c in cards_data]
    original_waiting = [{item["slot"]: item["blk_num"] for item in c["waiting"]} for c in cards_data]
    for card in cards_data:
        fill_running_from_waiting(card)

    if cp_min_blocks is not None:
        # CP leases and pause cooldowns overlap but have independent budgets.
        pause_locked.update(_cp_protected_slots(cards_data, cp_min_blocks, cp_max_pairs))

    # Generate feasible proposals with the existing gain, KV and pause gates.
    # The actions below are provisional: even a drop can still include a fill.
    iteration = 0
    while iteration < max_iters:
        cards_data.sort(key=lambda x: x["tot_blk"], reverse=True)
        if calc_bubble(cards_data) < threshold:
            break

        swapped_this_round = False
        dropped_this_round = False
        min_card = cards_data[-1]
        best_min_swap = find_best_swap(min_card, mode="increase")
        if best_min_swap:
            perform_swap(best_min_swap[0], best_min_swap[1], min_card)
            swapped_this_round = True

        if swapped_this_round:
            if calc_bubble(cards_data) < threshold:
                break
            cards_data.sort(key=lambda x: x["tot_blk"], reverse=True)

        max_card = cards_data[0]
        best_max_swap = find_best_swap(max_card, mode="decrease")
        if best_max_swap:
            perform_swap(best_max_swap[0], best_max_swap[1], max_card)
            swapped_this_round = True

        if not swapped_this_round and try_drop_for_throughput(max_card):
            dropped_this_round = True

        if calc_bubble(cards_data) < threshold:
            break
        if not swapped_this_round and not dropped_this_round:
            break
        iteration += 1

    # Compare the three *net* actions for the same outgoing slots. In
    # particular, holding the rank must also undo its speculative fill.
    projected = {c["card_idx"]: (c["tot_blk"], len(c["running"])) for c in cards_data}

    def choose_net_action(rank: int, outgoing: list[int], incoming: list[int]) -> tuple[list[int], list[int]]:
        others = [state for idx, state in projected.items() if idx != rank]
        other_peak = max((blocks for blocks, _ in others), default=0)
        other_blocks = sum(blocks for blocks, _ in others)
        other_count = sum(count for _, count in others)
        other_cost = max((rank_cost(blocks, count) for blocks, count in others), default=0.0)

        def score(blocks: int, count: int, pauses: int) -> _NetScore:
            peak = max(other_peak, blocks)
            bubble = peak - (other_blocks + blocks) / dev_num
            latency = step_latency_fixed_us + max(other_cost, rank_cost(blocks, count))
            latency += pauses * pause_step_cost
            total = other_count + count
            throughput = total / latency if latency > 0 else float("inf")
            return _NetScore(peak, bubble, throughput if total else 0.0)

        original = original_running[rank]
        hold_state = (sum(original.values()), len(original))
        drop_state = (hold_state[0] - sum(original[s] for s in outgoing), len(original) - len(outgoing))
        hold = score(*hold_state, 0)
        drop = score(*drop_state, len(outgoing))
        swap = score(*projected[rank], len(outgoing)) if incoming else None

        # Use the same hold baseline for both actions. The earlier proposal
        # gates still apply. Omitting In does not incur a second gain hurdle.
        def improves_hold(candidate: _NetScore, *, paired: bool) -> bool:
            if candidate.peak > hold.peak or candidate.bubble >= hold.bubble:
                return False
            if paired and candidate.peak == hold.peak and min_balance_gain is not None:
                return (
                    hold.bubble - candidate.bubble >= min_balance_gain * hold.bubble
                    and candidate.throughput >= hold.throughput * (1 - max_balance_throughput_loss)
                )
            return candidate.throughput >= hold.throughput

        # Prefer concurrency on a tie. Dropping In must win on *both* load
        # metrics without losing throughput, even if the swap itself is weak.
        prefer_drop = swap is None or (
            drop.peak < swap.peak and drop.bubble < swap.bubble and drop.throughput >= swap.throughput
        )
        if prefer_drop and other_count + drop_state[1] > 0 and improves_hold(drop, paired=False):
            projected[rank] = drop_state
            return outgoing, []
        if swap is not None and improves_hold(swap, paired=True):
            return outgoing, incoming
        projected[rank] = hold_state
        return [], []

    # Resolve one rank at a time in deterministic order. Later comparisons
    # include earlier decisions. Pure admissions bypass this pass.
    for card in cards_data:
        rank = card["card_idx"]
        # Derive the final diff by identity. Equal block counts do not identify
        # equal requests, and intermediate swaps can cancel each other.
        selected = {item["slot"] for item in card["running"]}
        out_slots = [slot for slot in original_running[rank] if slot not in selected]
        in_slots = [slot for slot in original_waiting[rank] if slot in selected]
        if out_slots:
            out_slots, in_slots = choose_net_action(rank, out_slots, in_slots)
        mod = modifications[rank]
        mod["out_blk"] = [original_running[rank][slot] for slot in out_slots]
        mod["in_blk"] = [original_waiting[rank][slot] for slot in in_slots]
        mod["freeze"] = not in_slots
        if with_request_indices:
            mod["out_slots"] = out_slots
            mod["in_slots"] = in_slots

    return modifications
