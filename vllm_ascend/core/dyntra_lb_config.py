# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

from vllm_ascend.core.dyntra_cp_policy import DynamicCPConfig


class DyntraLBConfig:
    """Configuration object for ``additional_config["scheduler_config"]["dyntra_lb_config"]``."""

    _defaults = {
        "enabled": False,
        "enable_diagnostics": False,
        "mode": "dynamic",
        "start_step": 250,
        "end_step": -1,
        "bubble_threshold": 5.0,
        "long_req_block_threshold": 700,
        "dynamic_max_step": 256,
        "balance_interval": 1,
        "max_pause_steps": 4,
        "min_run_steps": 4,
        "max_pauses_per_rank": 1,
        "min_throughput_gain": 0.02,
        "step_latency_fixed_us": 20000.0,
        "step_latency_per_block_us": 19.2,
        "step_latency_per_seq_us": 0.0,
        "pause_resume_cost_us": 0.0,
        "gain_horizon_steps": 4,
        "min_balance_gain": None,
        "max_balance_throughput_loss": 0.0,
        "dynamic_cp_config": None,
    }
    _valid_modes = {"static", "dynamic"}

    def __init__(self, user_config: dict | None = None):
        if user_config is None:
            user_config = {}
        elif not isinstance(user_config, dict):
            raise ValueError(f"dyntra_lb_config must be a dict, got {type(user_config).__name__}.")

        unknown = set(user_config) - set(self._defaults)
        if unknown:
            raise ValueError(f"Unknown dyntra_lb_config keys: {sorted(unknown)}")

        for key, default in self._defaults.items():
            if key != "dynamic_cp_config":
                setattr(self, key, user_config.get(key, default))
        self.dynamic_cp_config = DynamicCPConfig(user_config.get("dynamic_cp_config"))
        self._validate_config()

    def planner_options(self, block_size: int | None) -> dict:
        """Keep CP thresholds out of the normal Decode path."""
        options = {
            "with_request_indices": True,
            "max_pauses_per_rank": self.max_pauses_per_rank,
            "min_throughput_gain": self.min_throughput_gain,
            "step_latency_fixed_us": self.step_latency_fixed_us,
            "step_latency_per_block_us": self.step_latency_per_block_us,
            "step_latency_per_seq_us": self.step_latency_per_seq_us,
            "pause_resume_cost_us": self.pause_resume_cost_us,
            "gain_horizon_steps": self.gain_horizon_steps,
            "min_balance_gain": self.min_balance_gain,
            "max_balance_throughput_loss": self.max_balance_throughput_loss,
        }
        cp = self.dynamic_cp_config
        if cp.enabled:
            if type(block_size) is not int or block_size <= 0:
                raise ValueError("Dynamic CP requires a positive attention block size")
            options.update(
                cp_min_blocks=(cp.min_context_tokens + block_size - 1) // block_size, cp_max_pairs=cp.max_pairs
            )
        return options

    def _validate_config(self):
        if self.dynamic_cp_config.enabled and not self.enabled:
            raise ValueError("dynamic_cp_config requires dyntra_lb_config.enabled=true")
        if not isinstance(self.enabled, bool):
            raise ValueError(f"dyntra_lb_config.enabled must be a bool, got {type(self.enabled).__name__}.")
        if not isinstance(self.enable_diagnostics, bool):
            raise ValueError(
                f"dyntra_lb_config.enable_diagnostics must be a bool, got {type(self.enable_diagnostics).__name__}."
            )
        if not isinstance(self.mode, str) or self.mode not in self._valid_modes:
            raise ValueError(f"dyntra_lb_config.mode must be one of {sorted(self._valid_modes)}, got {self.mode!r}.")

        for key in (
            "start_step",
            "end_step",
            "long_req_block_threshold",
            "dynamic_max_step",
            "balance_interval",
            "max_pause_steps",
            "min_run_steps",
            "max_pauses_per_rank",
        ):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"dyntra_lb_config.{key} must be an int, got {type(value).__name__}.")

        for key in (
            "bubble_threshold",
            "min_throughput_gain",
            "step_latency_fixed_us",
            "step_latency_per_block_us",
            "step_latency_per_seq_us",
            "pause_resume_cost_us",
            "max_balance_throughput_loss",
        ):
            value = getattr(self, key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"dyntra_lb_config.{key} must be a finite number, got {value!r}.")
            setattr(self, key, float(value))

        if self.start_step < 0:
            raise ValueError(f"dyntra_lb_config.start_step must be >= 0, got {self.start_step}.")
        if self.end_step < -1:
            raise ValueError(f"dyntra_lb_config.end_step must be -1 or >= 0, got {self.end_step}.")
        if self.end_step != -1 and self.end_step <= self.start_step:
            raise ValueError(
                "dyntra_lb_config.end_step must be greater than start_step when it is set, "
                f"got start_step={self.start_step}, end_step={self.end_step}."
            )
        if self.bubble_threshold <= 0:
            raise ValueError(f"dyntra_lb_config.bubble_threshold must be > 0, got {self.bubble_threshold}.")
        if self.long_req_block_threshold <= 0:
            raise ValueError(
                f"dyntra_lb_config.long_req_block_threshold must be > 0, got {self.long_req_block_threshold}."
            )
        if self.dynamic_max_step <= 0:
            raise ValueError(f"dyntra_lb_config.dynamic_max_step must be > 0, got {self.dynamic_max_step}.")
        for key in ("balance_interval", "max_pause_steps", "min_run_steps"):
            if getattr(self, key) <= 0:
                raise ValueError(f"dyntra_lb_config.{key} must be > 0, got {getattr(self, key)}.")
        if self.max_pauses_per_rank < 0:
            raise ValueError("dyntra_lb_config.max_pauses_per_rank must be >= 0.")
        if not 0 <= self.min_throughput_gain < 1:
            raise ValueError("dyntra_lb_config.min_throughput_gain must be >= 0 and < 1.")
        for key in ("step_latency_fixed_us", "step_latency_per_block_us"):
            if getattr(self, key) <= 0:
                raise ValueError(f"dyntra_lb_config.{key} must be > 0, got {getattr(self, key)}.")

        if type(self.gain_horizon_steps) is not int or self.gain_horizon_steps <= 0:
            raise ValueError("dyntra_lb_config.gain_horizon_steps must be a positive integer.")
        if self.step_latency_per_seq_us < 0 or self.pause_resume_cost_us < 0:
            raise ValueError("DyntraLB sequence and pause/resume costs must be nonnegative.")
        if not 0 <= self.max_balance_throughput_loss < 1:
            raise ValueError("dyntra_lb_config.max_balance_throughput_loss must be in [0, 1).")
        if self.min_balance_gain is not None and (
            type(self.min_balance_gain) not in (int, float) or not 0 < self.min_balance_gain <= 1
        ):
            raise ValueError("dyntra_lb_config.min_balance_gain must be in (0, 1] or null.")
