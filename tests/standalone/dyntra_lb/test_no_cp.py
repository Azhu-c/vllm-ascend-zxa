# SPDX-License-Identifier: Apache-2.0
"""Validate the shipped profile, rank wire format, routing and physical KV settings."""

import json
from types import SimpleNamespace as NS

import pytest
from source_modules import ROOT, DyntraLBConfig, load_source

RankSnapshot = load_source("dyntra_lb_wire").RankSnapshot
KVGuardConfig = load_source("dyntra_lb_kv_guard").KVGuardConfig
route = load_source("kv_blocks_routing")


def test_decode_profile_disables_cp_without_disabling_lb():
    data = json.loads((ROOT / "examples/dyntra_lb/decode-no-cp.json").read_text())
    config = DyntraLBConfig(data["scheduler_config"]["dyntra_lb_config"])
    assert config.enabled and not config.dynamic_cp_config.enabled
    assert config.mode == "static" and config.start_step == 0
    assert not DyntraLBConfig({"enabled": True}).dynamic_cp_config.enabled
    assert not DyntraLBConfig().enabled
    assert KVGuardConfig.from_vllm_config(NS(additional_config=data)).enabled
    assert load_source("kv_blocks_headroom").headroom_config(NS(additional_config=data)) is None
    assert not any(key.startswith("cp_") for key in config.planner_options(None))


def test_explicit_optional_cp_only():
    config = DyntraLBConfig({"enabled": True, "dynamic_cp_config": {"enabled": True, "min_context_tokens": 129}})
    assert config.planner_options(128)["cp_min_blocks"] == 2
    with pytest.raises(ValueError):
        config.planner_options(None)


@pytest.mark.parametrize("admission", [None, (500, [1, 200])])
def test_snapshot_round_trip(admission):
    row = RankSnapshot([400, 7, 7, 128], 2, True, [1], admission)
    encoded = row.encode()
    assert RankSnapshot.decode(encoded, has_admission=admission is not None) == row


def test_deployed_lb1_golden_bytes():
    assert RankSnapshot([], 0, False, []).encode() == b"LB1\0\0\0"
    assert RankSnapshot([128, 9], 1, True, [0]).encode() == b"LB1\x01\x01\x01\x00\x80\x01\x09"
    assert RankSnapshot([2, 3], 1, False, [], (5, [2])).encode() == b"LB1\x01\0\0\x02\x05\x02\x03\x02"


@pytest.mark.parametrize(
    ("data", "headroom"),
    [
        (b"LB0\0\0\0", False),
        (b"LB1\0\0\x80", False),
        (b"LB1\x01\0\x01\x01\x02", False),
        (b"LB1\x02\0\x02\0\0\x04\x03", False),
        (b"LB1\x00\x00\x00", True),
        (b"LB1\x01\x00\x00\x03\x04\x04", True),
    ],
)
def test_bad_wire_payload(data, headroom):
    with pytest.raises(ValueError):
        RankSnapshot.decode(data, has_admission=headroom)


def test_routing_and_step_logging_are_independent(monkeypatch):
    for key in ("ROUTING", "LOG", "STEP_LOG"):
        monkeypatch.delenv("VLLM_ASCEND_KV_BLOCKS_" + key, raising=False)
    assert not route.extension_active()
    monkeypatch.setenv("VLLM_ASCEND_KV_BLOCKS_ROUTING", "1")
    assert route.enabled() and route.route_log_enabled()
    monkeypatch.setenv("VLLM_ASCEND_KV_BLOCKS_LOG", "0")
    assert not route.route_log_enabled()
    assert not route.step_log_enabled()


def test_route_counts_both_queues_and_honors_pins():
    req = NS(all_token_ids=range(129))
    scheduler = NS(cache_config=NS(block_size=128), running=[req], waiting=[req], skipped_waiting=[req])
    full = route.snapshot(scheduler, 0)
    scheduler.skipped_waiting = []
    totals = route.validate_states([full, route.snapshot(scheduler, 1)], [0, 1])
    assert totals == [6, 4]
    assert route.choose_rank(totals, 0, None) == 1
    assert route.choose_rank(totals, 0, 0) == 0
    assert route.choose_rank([2, 2], 1, None) == 1


@pytest.mark.parametrize("corrupt", [{"block_size": 8}, {"rank": 2}, {"waiting_blocks": [-1]}])
def test_invalid_or_mixed_rank_data_fails(corrupt):
    first = dict(version=1, rank=0, block_size=16, running_blocks=[5], waiting_blocks=[])
    second = {**first, "rank": 1, **corrupt}
    with pytest.raises(RuntimeError):
        route.validate_states([first, second], [0, 1])


def test_router_does_not_parse_scheduler_headroom():
    parallel = NS(data_parallel_size=2, data_parallel_external_lb=False, data_parallel_hybrid_lb=False)
    cfg = NS(parallel_config=parallel, kv_transfer_config=NS(kv_role="kv_consumer"))
    # Only the scheduler is responsible for validating its own policy.
    cfg.additional_config = {"scheduler_config": {"kv_blocks_headroom": {"reserve_fraction": 1}}}
    route.validate_config(cfg, 1)
    with pytest.raises(ValueError, match="reserve_fraction"):
        load_source("kv_blocks_headroom").headroom_config(cfg)


def test_routing_requirements():
    parallel = NS(data_parallel_size=8, data_parallel_external_lb=False, data_parallel_hybrid_lb=False)
    config = NS(parallel_config=parallel, kv_transfer_config=NS(kv_role="kv_consumer"), additional_config={})
    route.validate_config(config, 1)
    with pytest.raises(ValueError):
        route.validate_config(config, 2)
    config.kv_transfer_config.kv_role = "kv_producer"
    with pytest.raises(ValueError):
        route.validate_config(config, 1)


def test_comparison_policy_is_opt_in(monkeypatch):
    baseline = load_source("balance_route")
    monkeypatch.delenv("VLLM_ASCEND_BALANCEROUTE", raising=False)
    assert not baseline.enabled()
    assert baseline.plan({"a": 10}, [0, 1], [0, 20], 1) == [("a", 0)]
