# SPDX-License-Identifier: Apache-2.0
"""Exercise real KV route decisions and async cleanup with a CPU-only transport."""

import asyncio
import sys
from types import SimpleNamespace as NS

import pytest
from source_modules import load_source


@pytest.fixture(params=[None, {}, {"reserve_fraction": 0.99, "growth_tokens": 4096, "report_interval_ms": 1}])
def client(monkeypatch, request):
    # Import the extension without installing any global vLLM hooks.
    for key in ("ROUTING", "LOG", "STEP_LOG"):
        monkeypatch.setenv("VLLM_ASCEND_KV_BLOCKS_" + key, "0")
    extension = load_source("patch_kv_blocks_routing")
    monkeypatch.setenv("VLLM_ASCEND_KV_BLOCKS_ROUTING", "1")
    monkeypatch.setitem(
        sys.modules, "vllm.v1.pool.late_interaction", NS(get_late_interaction_engine_index=lambda *_: None)
    )

    class Native:
        def __init__(self, config, *_):
            self.vllm_config = config
            self.core_engines = [b"D0", b"D1"]
            self.engine_ranks_managed = [0, 1]
            self.eng_start_index = 0
            self.loads = [50, 10]
            self.calls = []
            self.sent = []

        async def _call_utility_async(self, method, *, engine):
            assert method == "get_ascend_kv_blocks_routing_state"
            rank = self.core_engines.index(engine)
            self.calls.append(rank)
            await asyncio.sleep(0)
            return dict(version=1, rank=rank, block_size=128, running_blocks=[self.loads[rank]], waiting_blocks=[])

        def get_core_engine_for_request(self, req):
            return self.core_engines[req.data_parallel_rank]

        async def add_request_async(self, req):
            self.sent.append((req.request_id, self.get_core_engine_for_request(req)))

        async def abort_requests_async(self, request_ids):
            pass

    class Client(extension.KVBlocksRoutingClientMixin, Native):
        pass

    parallel = NS(data_parallel_size=2, data_parallel_external_lb=False, data_parallel_hybrid_lb=False)
    config = NS(parallel_config=parallel, kv_transfer_config=NS(kv_role="kv_consumer"), additional_config={})
    if request.param is not None:
        config.additional_config["scheduler_config"] = {"kv_blocks_headroom": request.param}
    return Client(config, None, False)


def request(name, rank=None):
    return NS(request_id=name, data_parallel_rank=rank, pooling_params=None)


def test_serialized_fresh_pull_and_pinned_rank(client):
    async def run():
        a, b = request("a"), request("b", 0)
        await asyncio.gather(client.add_request_async(a), client.add_request_async(b))
        assert a.data_parallel_rank is None and b.data_parallel_rank == 0
        client.loads = [1, 50]
        await client.add_request_async(request("c"))
        assert client.calls == [0, 1] * 3
        assert client.sent == [("a", b"D1"), ("b", b"D0"), ("c", b"D0")]

    asyncio.run(run())


def test_ties_rotate_on_every_fresh_snapshot(client):
    async def run():
        client.loads = [20, 20]
        for name in ("a", "b", "c"):
            await client.add_request_async(request(name))
        assert client.sent == [("a", b"D0"), ("b", b"D1"), ("c", b"D0")]
        assert client.calls == [0, 1] * 3

    asyncio.run(run())


def test_invalid_snapshot_cannot_dispatch_or_poison_next_request(client):
    async def run():
        client.loads[0] = -1
        with pytest.raises(RuntimeError, match="Invalid KV-block snapshot"):
            await client.add_request_async(request("bad"))
        assert not client.sent and not client._kv_blocks_pending_requests
        client.loads[0] = 50
        await client.add_request_async(request("good"))
        assert client.sent == [("good", b"D1")]

    asyncio.run(run())


def test_abort_during_global_pull(client):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        pull = client._pull_kv_blocks_states

        async def hold_pull():
            started.set()
            await release.wait()
            return await pull()

        client._pull_kv_blocks_states = hold_pull
        pending = asyncio.create_task(client.add_request_async(request("cancel")))
        await started.wait()
        await client.abort_requests_async(["cancel"])
        release.set()
        await pending
        assert not client.sent
        assert not client._kv_blocks_pending_requests and not client._kv_blocks_aborted_requests

    asyncio.run(run())
