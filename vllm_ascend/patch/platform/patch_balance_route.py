# SPDX-License-Identifier: Apache-2.0
"""API-client-only BR-0 integration; leaves engine/DyntraLB scheduling intact.

Uses native ADD, output, abort and EP-wave handling. Validated against the
project's vLLM 58d3918 method sources, not merely its reported version string.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import inspect
import logging
import time
from dataclasses import dataclass

from vllm_ascend import envs
from vllm_ascend.core.balance_route import Settings, enabled, plan

LOG = logging.getLogger(__name__)
EXPECTED = {
    "DPLBAsyncMPClient.__init__": "692568c140acbdb0e02f0c5df7034e3e917cd19bbcbbc70bd05392ad10ca17f0",
    "DPLBAsyncMPClient.get_core_engine_for_request": "f9f091f3c1ab38c4de60ff58e216379bd6587570ac9bc3862c74ff9134f06255",
    "DPLBAsyncMPClient.process_engine_outputs": "332aeb5b222ce1b73780f1858a210fc1c70ef0e10237010b28280647ffa9b5f8",
    "DPLBAsyncMPClient.abort_requests_async": "2e9995eeef2cc91a9243876dbd557390a4bce110b9925aa9087898be5554bffe",
    "DPAsyncMPClient.add_request_async": "e937266fd11defc5e6980b72acf05e33e8531f0b51e0d1d8c0f66016b4c24269",
}


def validate_config(config, client_count=1):
    p = config.parallel_config
    if client_count != 1 or p.data_parallel_size <= 1:
        raise ValueError("BR-0 requires one API server and Decode DP>1")
    if p.data_parallel_external_lb or p.data_parallel_hybrid_lb:
        raise ValueError("BR-0 requires internal DP over every Decode rank")
    if getattr(p, "enable_elastic_ep", False) or getattr(p, "enable_fault_tolerance", False):
        raise ValueError("BR-0 does not support elastic EP or rank replacement")
    kv = config.kv_transfer_config
    if kv is None or kv.kv_role != "kv_consumer":
        raise ValueError("Enable BalanceRoute only on the Decode kv_consumer")
    if config.scheduler_config.max_num_seqs < 1:
        raise ValueError("Invalid max_num_seqs")
    for key in ("VLLM_ASCEND_KV_BLOCKS_ROUTING", "VLLM_ASCEND_KV_BLOCKS_LOG"):
        if getattr(envs, key) not in (None, "0"):
            raise ValueError(f"Set {key}=0 before enabling BalanceRoute")
    Settings.from_env()


def verify_client(module):
    if module.DPLBAsyncMPClient.__module__ != module.__name__:
        raise RuntimeError("Another extension replaced the DP client; disable competing routing")
    for dotted, expected in EXPECTED.items():
        cls, name = dotted.split(".")
        method = getattr(getattr(module, cls), name)
        actual = hashlib.sha256(inspect.getsource(method).encode()).hexdigest()
        if actual != expected:
            raise RuntimeError(
                f"Unsupported vLLM method {dotted}: {actual}; expected {expected}. "
                "Use inspect_target.py and adapt to the actual server source."
            )


@dataclass
class Entry:
    request: object
    prompt: int
    rank: object
    ready: object
    created: float
    pinned: bool = False
    generated: int = 0
    sending: bool = False
    cancelled: bool = False
    abort_sent: bool = False


class BalanceRouteClientMixin:
    def __init__(self, vllm_config, executor_class, log_stats, client_addresses=None, client_count=1, client_index=0):
        validate_config(vllm_config, client_count)
        self._br_settings = Settings.from_env()
        self._br_batch = vllm_config.scheduler_config.max_num_seqs
        self._br_pool = {}
        self._br_active = {}
        self._br_event = asyncio.Event()
        self._br_task = None
        self._br_fatal = None
        self._br_closed = False
        self._br_routes = 0
        super().__init__(vllm_config, executor_class, log_stats, client_addresses, client_count, client_index)
        n = vllm_config.parallel_config.data_parallel_size
        if list(self.engine_ranks_managed) != list(range(n)) or len(self.core_engines) != n:
            raise ValueError("BR-0 client must own all Decode ranks in rank order")
        LOG.warning(
            "[balanceroute_active] policy=pooled_br0 workers=%d B=%d R=%d collect_ms=%s dyntralb=unchanged",
            n,
            self._br_batch,
            self._br_settings.candidates,
            self._br_settings.collect_ms,
        )

    async def add_request_async(self, request):
        if self._br_closed or self.resources.engine_dead:
            raise RuntimeError("BalanceRoute client is closed or engine is dead")
        if self._br_fatal is not None:
            raise RuntimeError("BalanceRoute dispatch previously failed") from self._br_fatal
        rid = request.request_id
        if rid in self._br_pool or rid in self._br_active:
            raise ValueError(f"Duplicate active request ID: {rid}")
        if len(self._br_pool) >= self._br_settings.pool_limit:
            raise RuntimeError("BalanceRoute pool full; reduce offered load")
        ids = request.prompt_token_ids
        if ids is not None:
            length = len(ids)
        elif getattr(request, "prompt_embeds", None) is not None:
            length = int(request.prompt_embeds.shape[0])
        else:
            raise ValueError("BalanceRoute requires token IDs or prompt embeddings")
        from vllm.v1.pool.late_interaction import get_late_interaction_engine_index

        rank = request.data_parallel_rank
        if rank is None:
            rank = get_late_interaction_engine_index(request.pooling_params, len(self.core_engines))
        if rank is not None and (type(rank) is not int or not 0 <= rank < len(self.core_engines)):
            raise ValueError(f"Invalid pinned DP rank: {rank}")
        ready = asyncio.get_running_loop().create_future()
        entry = Entry(request, length, rank, ready, time.monotonic(), pinned=rank is not None)
        self._br_pool[rid] = entry
        if self._br_task is None:
            self._br_task = asyncio.create_task(self._br_dispatch())
        self._br_event.set()
        try:
            await asyncio.shield(ready)
        except asyncio.CancelledError:
            # shield keeps the send-ack future intact until native abort is safe.
            await self.abort_requests_async([rid])
            if not ready.done():
                ready.cancel()
            raise

    def _br_snapshot(self):
        counts = [0] * len(self.core_engines)
        loads = counts.copy()
        for entry in self._br_active.values():
            counts[entry.rank] += 1
            loads[entry.rank] += entry.prompt + entry.generated
        return counts, loads

    def _br_fail_pending(self, error):
        for entry in self._br_pool.values():
            if not entry.ready.done():
                entry.ready.set_exception(error)
        self._br_pool.clear()

    async def _br_dispatch(self):
        try:
            while not self._br_closed:
                # Timeout also detects an engine death while waiting for capacity.
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._br_event.wait(), timeout=0.25)
                self._br_event.clear()
                if self._br_closed:
                    return
                if self.resources.engine_dead:
                    raise RuntimeError("Decode engine died while BR pool was waiting")
                if not self._br_pool:
                    continue
                if self._br_settings.collect_ms:
                    await asyncio.sleep(self._br_settings.collect_ms / 1000)
                else:
                    await asyncio.sleep(0)
                if self._br_closed:
                    return
                if self.resources.engine_dead:
                    raise RuntimeError("Decode engine died during BR collection window")
                now = time.monotonic()
                for rid, entry in list(self._br_pool.items()):
                    if now - entry.created > self._br_settings.pool_timeout:
                        self._br_pool.pop(rid)
                        if not entry.ready.done():
                            entry.ready.set_exception(TimeoutError("BR pool admission timed out"))
                counts, loads = self._br_snapshot()
                admissions = []
                for rid, entry in self._br_pool.items():
                    rank = entry.rank
                    if rank is not None and counts[rank] < self._br_batch:
                        admissions.append((rid, rank))
                        counts[rank] += 1
                        loads[rank] += entry.prompt
                lengths = {rid: e.prompt for rid, e in self._br_pool.items() if e.rank is None}
                admissions += plan(lengths, counts, loads, self._br_batch, self._br_settings)
                for rid, rank in admissions:
                    if self.resources.engine_dead:
                        raise RuntimeError("Decode engine died before BR ADD")
                    entry = self._br_pool.pop(rid, None)
                    if entry is None:
                        continue  # aborted since this round was planned
                    entry.rank, entry.sending = rank, True
                    self._br_active[rid] = entry
                    original_rank = entry.request.data_parallel_rank
                    entry.request.data_parallel_rank = rank
                    try:
                        # Native method owns engine_inflight, reqs_in_flight,
                        # coordinator FIRST_REQ, current_wave and ADD transport.
                        await super().add_request_async(entry.request)
                        entry.sending = False
                        if entry.cancelled:
                            entry.abort_sent = True
                            await super().abort_requests_async([rid])
                        if not entry.ready.done():
                            if entry.cancelled:
                                entry.ready.cancel()
                            else:
                                entry.ready.set_result(None)
                    except BaseException as error:
                        if not entry.ready.done():
                            entry.ready.set_exception(RuntimeError(f"BR native ADD failed: {error}"))
                        raise
                    finally:
                        entry.request.data_parallel_rank = original_rank
                    self._br_routes += 1
                    if self._br_routes <= 16 or self._br_routes % 100 == 0:
                        counts, loads = self._br_snapshot()
                        LOG.warning(
                            "[balanceroute_route] seq=%d rank=%d pinned=%s prompt=%d counts=%s loads=%s pool=%d",
                            self._br_routes,
                            rank,
                            entry.pinned,
                            entry.prompt,
                            counts,
                            loads,
                            len(self._br_pool),
                        )
        except asyncio.CancelledError:
            self._br_fail_pending(RuntimeError("BalanceRoute dispatcher stopped"))
            raise
        except Exception as error:
            self._br_fatal = error
            self._br_fail_pending(error)
            LOG.exception("[balanceroute_failed] admission stopped; restart this service")

    @staticmethod
    async def process_engine_outputs(self, outputs):
        # Count the complete MTP output list, including the final output chunk.
        for output in outputs.outputs or ():
            entry = self._br_active.get(output.request_id)
            if entry is not None:
                entry.generated += len(output.new_token_ids)
        for rid in outputs.finished_requests or ():
            self._br_active.pop(rid, None)
        await super().process_engine_outputs(self, outputs)
        self._br_event.set()

    async def abort_requests_async(self, request_ids):
        native_ids = []
        marked = []
        for rid in request_ids:
            entry = self._br_pool.pop(rid, None)
            if entry is not None:
                entry.cancelled = True
                if not entry.ready.done():
                    entry.ready.cancel()
                continue  # engine never saw this request
            entry = self._br_active.get(rid)
            if entry is not None:
                entry.cancelled = True
                if entry.sending:
                    continue  # dispatcher aborts after the ADD send completes
                if entry.abort_sent:
                    continue
                entry.abort_sent = True
                marked.append(entry)
            native_ids.append(rid)
        if native_ids:
            try:
                await super().abort_requests_async(native_ids)
            except BaseException:
                for entry in marked:
                    entry.abort_sent = False
                raise
        # Dispatched slots are released on finished_requests, never on abort send.
        self._br_event.set()

    async def prepare_elastic_ep(self, *args, **kwargs):
        raise RuntimeError("Disable BalanceRoute before resizing DP")

    def shutdown(self, timeout=None):
        self._br_closed = True
        if hasattr(self, "_br_pool"):
            self._br_fail_pending(RuntimeError("BalanceRoute client shutdown"))
        if getattr(self, "_br_task", None) is not None:
            loop = self._br_task.get_loop()
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._br_task.cancel)
        if hasattr(self, "resources"):
            return super().shutdown(timeout=timeout)


def install_for_config(config):
    if not enabled():
        return
    validate_config(config)
    module = importlib.import_module("vllm.v1.engine.core_client")
    if getattr(module, "_ascend_balance_route_installed", False):
        return
    verify_client(module)
    original = module.DPLBAsyncMPClient
    cls = type("BalanceRouteDPLBAsyncMPClient", (BalanceRouteClientMixin, original), {"__module__": __name__})
    globals()[cls.__name__] = cls
    module.DPLBAsyncMPClient = cls
    module._ascend_balance_route_installed = True
