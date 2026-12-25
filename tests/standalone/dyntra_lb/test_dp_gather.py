# SPDX-License-Identifier: Apache-2.0
"""Exercise the production Decode snapshot + planner with real Gloo and no CP."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from runtime_contracts import RequestStatus, load_engine, load_scheduler, request


def _rank_main(rank, world, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=world, timeout=timedelta(seconds=45)
    )
    try:
        scheduler_type, block_count = load_scheduler()
        engine_type, _ = load_engine(block_count, distributed=dist, tensors=torch)
        settings = {"enabled": True, "mode": "static", "start_step": 0, "dynamic_cp_config": {"enabled": False}}
        config = SimpleNamespace(
            additional_config={
                "scheduler_config": {"dyntra_lb_config": settings, "dyntra_lb_kv_guard": {"enabled": False}}
            },
            scheduler_config=SimpleNamespace(max_num_seqs=2),
            dp_group=dist.group.WORLD,
            dp_rank=rank,
        )
        engine = engine_type()
        engine.scheduler = scheduler = scheduler_type(vllm_config=config)
        # Only parent engine initialization and request/queue objects are simulated.
        engine._init_data_parallel(config)
        engine.current_wave = 0
        assert not any(key.startswith("cp_") for key in engine._lb_planner_options)
        if rank == 0:
            # Same block counts. The first slot is protected for the first application step.
            scheduler.running = [request("protected", 40000), request("other", 40000)]
            scheduler._lb_pause_policy.protected_until["protected"] = 2
            scheduler.waiting.prepend_request(request("new", 8, RequestStatus.WAITING))
        elif rank == 1:
            scheduler.running = [request("light", 8)]
        # Rank 2 has no requests and must still gather on every round.
        for step in range(3):
            engine.step_counter = step
            scheduler.current_step = step
            if step == 2:
                scheduler.running = []
                scheduler.waiting.items.clear()
            engine.run_balance_load()
            plan = scheduler.modifications
            if step == 2 or rank != 0:
                assert not plan["in_req_ids"] and not plan["out_req_ids"]
            else:
                assert plan["in_req_ids"] == ["new"]
                assert plan["out_req_ids"] == (["other"] if step == 0 else ["protected"])
            assert plan["freeze"] == (not plan["in_req_ids"])
        # Every rank observes a long-request signal originating on the idle rank.
        engine._lb_pending_long_req = rank == world - 1
        assert engine._do_lb_allgather([]) is True
        assert engine._do_lb_allgather([]) is False
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_three_ranks_resolve_local_ids_with_cp_disabled(tmp_path):
    mp.spawn(_rank_main, args=(3, str(tmp_path / "group")), nprocs=3, join=True)
