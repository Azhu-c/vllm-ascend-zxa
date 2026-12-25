# SPDX-License-Identifier: Apache-2.0
"""Opt-in, pre-step memory diagnostics; never initializes NPU in EngineCore."""

from __future__ import annotations

import math
import time

from vllm_ascend import envs

GIB = 1 << 30


def enabled():
    return envs.VLLM_ASCEND_KV_BLOCKS_STEP_LOG == "1"


def _percent(value):
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) and 0 <= result <= 100 else None


def _query_utilization(npu, device):
    """Use initialized worker runtime IDs, never physical npu-smi IDs."""
    device_id = device if isinstance(device, int) else getattr(device, "index", None)
    if device_id is None:
        device_id = npu.current_device()
    try:
        import acl

        query = acl.rt.get_device_utilization_rate
    except (ImportError, AttributeError):
        query = None
    if query is not None:
        info, ret = query(device_id)
        if ret != 0:
            raise RuntimeError(f"acl.rt.get_device_utilization_rate returned {ret}")
        if not isinstance(info, dict):
            raise TypeError("Unexpected pyACL utilization response")
        cube = _percent(info.get("cube_utilization"))
        vector = _percent(info.get("vector_utilization"))
        supported = [value for value in (cube, vector) if value is not None]
        composite = sum(supported) / len(supported) if supported else None
        status = "ok" if len(supported) == 2 else "partial" if supported else "unsupported"
        return cube, vector, composite, "pyacl", status
    # Older installations may expose only the TorchNPU composite API. Do not
    # label its result as Cube or Vector, and do not invent their separate values.
    composite = _percent(npu.utilization(device))
    return None, None, composite, "torch_npu", "aggregate_only" if composite is not None else "unsupported"


def _util_interval(worker, logger):
    if not hasattr(worker, "_ascend_util_interval"):
        try:
            interval = float(envs.VLLM_ASCEND_DEVICE_UTIL_INTERVAL_S)
            if not math.isfinite(interval) or interval < 0:
                raise ValueError("interval must be finite and nonnegative")
        except ValueError as error:
            logger.warning("[step_device_util] invalid sampling interval; using 1 second: %s", error)
            interval = 1.0
        worker._ascend_util_interval = interval
    return worker._ascend_util_interval


def log_worker_utilization(worker, scheduler_output, call, npu, logger):
    if envs.VLLM_ASCEND_DEVICE_UTIL_LOG != "1":
        return
    now = time.monotonic()
    previous = getattr(worker, "_ascend_util_last_sample", None)
    interval = _util_interval(worker, logger)
    if previous is not None and now - previous < interval:
        return
    worker._ascend_util_last_sample = now
    cube = vector = composite = None
    source, status = "none", "unavailable"
    # Profiler objects can remain after stop: conservatively exclude that run.
    # Dynamic/external profiling and vNPU usage need the explicit flags below.
    if getattr(worker, "profiler", None) is not None or envs.VLLM_ASCEND_UTIL_PROFILING_ACTIVE == "1":
        status = "profiling_excluded"
    elif envs.VLLM_ASCEND_UTIL_VIRTUALIZED == "1":
        status = "virtualization_excluded"
    else:
        try:
            cube, vector, composite, source, status = _query_utilization(npu, worker.device)
        except Exception as error:
            if not getattr(worker, "_ascend_util_log_warned", False):
                logger.warning("[step_device_util] utilization unavailable: %s", error)
                worker._ascend_util_log_warned = True
    elapsed_ms = (time.monotonic() - now) * 1000

    def text(value):
        return "unavailable" if value is None else f"{value:.2f}%"

    logger.info(
        "[step_device_util] DP%d rank=%s device=%s worker_call=%d "
        "phase=before_execute ts_unix_ms=%d query_ms=%.3f interval_s=%.3f "
        "scheduled_tokens=%d scheduled_reqs=%d cube_pct=%s vector_pct=%s "
        "npu_util_pct=%s util_source=%s util_status=%s",
        worker.vllm_config.parallel_config.data_parallel_rank,
        worker.rank,
        worker.device,
        call,
        time.time_ns() // 1_000_000,
        elapsed_ms,
        interval,
        scheduler_output.total_num_scheduled_tokens,
        len(scheduler_output.num_scheduled_tokens),
        text(cube),
        text(vector),
        text(composite),
        source,
        status,
    )


def log_kv_pool(scheduler, rank, wave, step):
    if not enabled():
        return
    from vllm.logger import logger

    pool = scheduler.kv_cache_manager.block_pool
    total = pool.num_gpu_blocks
    free = pool.get_num_free_blocks()
    null = int(getattr(pool, "null_block", None) is not None)
    capacity = total - null
    used = capacity - free
    percent = 100.0 * used / capacity if capacity else 0.0
    logger.info(
        "[step_kv_memory] DP%d wave=%d step=%d phase=before_step "
        "kv_used=%d/%d kv_pct=%.2f%% kv_free=%d pool_total=%d null_blocks=%d",
        rank,
        wave,
        step,
        used,
        capacity,
        percent,
        free,
        total,
        null,
    )


def log_worker_memory(worker, scheduler_output):
    if not enabled():
        return
    import torch
    from vllm.logger import logger

    call = getattr(worker, "_ascend_memory_log_call", 0) + 1
    worker._ascend_memory_log_call = call
    device = worker.device
    npu = torch.npu
    # No synchronize/empty_cache: keep the existing execution order intact.
    # These are instantaneous host-side samples, not per-step peak values.
    try:
        free, total = npu.mem_get_info(device)
        pct = 100.0 * (total - free) / total if total else 0.0
        device_text = f"device_used={(total - free) / GIB:.2f}/{total / GIB:.2f}GiB device_pct={pct:.2f}%"
    except Exception as error:
        device_text = "device_used=unavailable device_pct=unavailable"
        if not getattr(worker, "_ascend_memory_log_warned", False):
            logger.warning("[step_device_memory] mem_get_info unavailable: %s", error)
            worker._ascend_memory_log_warned = True
    try:
        allocated = npu.memory_allocated(device)
        reserved = npu.memory_reserved(device)
        allocator_text = f"torch_allocated={allocated / GIB:.2f}GiB torch_reserved={reserved / GIB:.2f}GiB"
    except Exception as error:
        allocator_text = "torch_allocated=unavailable torch_reserved=unavailable"
        if not getattr(worker, "_ascend_allocator_log_warned", False):
            logger.warning("[step_device_memory] allocator stats unavailable: %s", error)
            worker._ascend_allocator_log_warned = True
    parallel = worker.vllm_config.parallel_config
    logger.info(
        "[step_device_memory] DP%d rank=%s device=%s worker_call=%d "
        "phase=before_execute scheduled_tokens=%d scheduled_reqs=%d %s %s",
        parallel.data_parallel_rank,
        worker.rank,
        device,
        call,
        scheduler_output.total_num_scheduled_tokens,
        len(scheduler_output.num_scheduled_tokens),
        device_text,
        allocator_text,
    )
    log_worker_utilization(worker, scheduler_output, call, npu, logger)
