"""Closed-loop VLA execution schedulers: Sync, Async Naive, and Async RTC-style Blending."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, List, Optional

import numpy as np
import torch

from .latency_injector import LatencyInjector


@dataclass(frozen=True)
class SchedulerConfig:
    mode: str = "sync"             # "sync" | "async_naive" | "async_rtc"
    execution_horizon: int = 10    # Number of actions executed from each chunk before re-querying
    blend_steps: int = 4           # Cosine overlap blending window for async_rtc
    hold_mode: str = "zero_delta"  # "zero_delta" (OSC_POSE delta action) | "repeat_last"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EpisodeControlStats:
    total_sim_steps: int
    inference_calls: int
    stall_steps: int
    underrun_events: int
    trajectory_jerk: float
    action_tv: float
    real_gpu_mean_ms: float
    real_gpu_p95_ms: float
    real_gpu_p99_ms: float
    injected_latency: dict
    effective_control_hz: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_trajectory_smoothness(actions: List[np.ndarray]) -> tuple[float, float]:
    """Compute mean L2 jerk (3rd diff) and mean L1 total variation (1st diff) over executed actions."""
    if len(actions) < 4:
        return 0.0, 0.0
    arr = np.asarray(actions, dtype=np.float64)
    # Exclude discrete binary gripper channel for 7-DoF LIBERO OSC_POSE; keep all joints for 14-DoF ALOHA
    arm = arr[:, :-1] if arr.shape[-1] == 7 else arr
    d1 = np.diff(arm, n=1, axis=0)
    d3 = np.diff(arm, n=3, axis=0)
    tv = float(np.mean(np.sum(np.abs(d1), axis=-1)))
    jerk = float(np.mean(np.linalg.norm(d3, axis=-1)))
    return round(jerk, 6), round(tv, 6)


class EdgeActionScheduler:
    """Simulates real-time closed-loop VLA execution under injected edge latency.

    Supports:
      - `sync`: stop-and-wait; robot holds stationary for `delay_steps` whenever a new chunk is queried.
      - `async_naive`: dispatches next inference early so computation overlaps with executing the current
        chunk; hard-switches to `new_chunk[delay_steps:]` upon arrival. If latency spikes past the
        remaining chunk tail (p99 underrun), holds stationary until arrival.
      - `async_rtc`: overlapped async execution with smooth cosine blending over `blend_steps` between
        the remaining tail of the active chunk and the time-aligned slice of the newly arrived chunk.
    """

    def __init__(
        self,
        config: SchedulerConfig,
        latency_injector: LatencyInjector,
        action_dim: int = 7,
    ) -> None:
        self.config = config
        self.latency = latency_injector
        self.action_dim = action_dim
        self.reset()

    def reset(self, initial_action: Optional[np.ndarray] = None) -> None:
        self._active_chunk: Optional[np.ndarray] = None
        self._active_idx: int = 0
        self._pending_chunk: Optional[np.ndarray] = None
        self._pending_arrival_step: Optional[int] = None
        self._pending_delay_steps: int = 0
        self._sync_stall_remaining: int = 0
        if initial_action is not None:
            self._last_action = np.asarray(initial_action, dtype=np.float32).copy()
        else:
            self._last_action = np.zeros(self.action_dim, dtype=np.float32)

        self.step_count: int = 0
        self.inference_calls: int = 0
        self.stall_steps: int = 0
        self.underrun_events: int = 0
        self.real_gpu_latencies_ms: List[float] = []
        self.executed_actions: List[np.ndarray] = []

    def _hold_action(self) -> np.ndarray:
        if self.config.hold_mode == "repeat_last":
            return self._last_action.copy()
        # OSC_POSE delta action in LIBERO: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        act = np.zeros(self.action_dim, dtype=np.float32)
        if self.action_dim >= 7:
            act[-1] = self._last_action[-1]
        return act

    def _query_policy(self, predict_chunk_fn: Callable[[Any], np.ndarray], obs: Any) -> tuple[np.ndarray, int]:
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunk = np.asarray(predict_chunk_fn(obs), dtype=np.float32)
        if use_cuda:
            torch.cuda.synchronize()
        real_ms = (time.perf_counter() - t0) * 1000.0
        self.real_gpu_latencies_ms.append(real_ms)
        self.inference_calls += 1
        if chunk.ndim == 1:
            chunk = chunk[None, :]
        _, delay_steps = self.latency.sample_delay_steps()
        return chunk, delay_steps

    def _install_arrived_async_chunk(self) -> None:
        assert self._pending_chunk is not None
        new_chunk = self._pending_chunk
        d = self._pending_delay_steps
        # Skip the `d` steps that elapsed while this inference was in flight (observation staleness compensation)
        start_idx = min(d, max(0, len(new_chunk) - 1))
        aligned_new = new_chunk[start_idx:].copy()

        if (
            self.config.mode == "async_rtc"
            and self._active_chunk is not None
            and self._active_idx < len(self._active_chunk)
            and self.config.blend_steps > 0
        ):
            old_tail = self._active_chunk[self._active_idx :]
            k = min(self.config.blend_steps, len(old_tail), len(aligned_new))
            if k > 0:
                # Smooth cosine transition from old chunk tail to new aligned chunk
                alphas = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, k + 2)[1:-1]))[:, None]
                blended = (1.0 - alphas) * old_tail[:k] + alphas * aligned_new[:k]
                # Keep discrete gripper crisp for 7-DoF LIBERO OSC_POSE; blend smoothly for continuous 14-DoF ALOHA
                if aligned_new.shape[-1] == 7:
                    blended[:, -1] = aligned_new[:k, -1]
                aligned_new[:k] = blended

        self._active_chunk = aligned_new
        self._active_idx = 0
        self._pending_chunk = None
        self._pending_arrival_step = None
        self._pending_delay_steps = 0

    def step(self, obs: Any, predict_chunk_fn: Callable[[Any], np.ndarray]) -> np.ndarray:
        """Advance scheduler by 1 simulation control step and return the action to execute."""
        mode = self.config.mode
        horizon = max(1, self.config.execution_horizon)

        if mode == "sync":
            if self._sync_stall_remaining > 0:
                self._sync_stall_remaining -= 1
                self.stall_steps += 1
                act = self._hold_action()
                self._record(act)
                return act

            need_new = (
                self._active_chunk is None
                or self._active_idx >= min(horizon, len(self._active_chunk))
            )
            if need_new:
                chunk, delay_steps = self._query_policy(predict_chunk_fn, obs)
                self._active_chunk = chunk
                self._active_idx = 0
                if delay_steps > 0:
                    # Robot stalls during the current step and the next (delay_steps - 1) steps
                    self._sync_stall_remaining = delay_steps - 1
                    self.stall_steps += 1
                    act = self._hold_action()
                    self._record(act)
                    return act

            assert self._active_chunk is not None
            act = self._active_chunk[self._active_idx].copy()
            self._active_idx += 1
            self._record(act)
            return act

        # --- Async Naive & Async RTC modes ---
        # 1. Check if an in-flight inference arrives at this step
        if self._pending_chunk is not None and self._pending_arrival_step is not None:
            if self.step_count >= self._pending_arrival_step:
                self._install_arrived_async_chunk()

        # 2. Bootstrap initial chunk on step 0 (before any chunk exists)
        if self._active_chunk is None and self._pending_chunk is None:
            chunk, delay_steps = self._query_policy(predict_chunk_fn, obs)
            if delay_steps == 0:
                self._active_chunk = chunk
                self._active_idx = 0
            else:
                self._pending_chunk = chunk
                self._pending_delay_steps = delay_steps
                self._pending_arrival_step = self.step_count + delay_steps

        # 3. Trigger overlapped prefetch once `horizon` actions of current chunk have been consumed
        if (
            self._active_chunk is not None
            and self._pending_chunk is None
            and self._active_idx >= horizon
        ):
            chunk, delay_steps = self._query_policy(predict_chunk_fn, obs)
            if delay_steps == 0:
                self._pending_chunk = chunk
                self._pending_delay_steps = 0
                self._pending_arrival_step = self.step_count
                self._install_arrived_async_chunk()
            else:
                self._pending_chunk = chunk
                self._pending_delay_steps = delay_steps
                self._pending_arrival_step = self.step_count + delay_steps

        # 4. Execute next action from active chunk, or stall on underrun (p99 deadline miss!)
        if self._active_chunk is not None and self._active_idx < len(self._active_chunk):
            act = self._active_chunk[self._active_idx].copy()
            self._active_idx += 1
        else:
            self.stall_steps += 1
            if self.step_count > 0:
                self.underrun_events += 1
            act = self._hold_action()

        self._record(act)
        return act

    def _record(self, act: np.ndarray) -> None:
        self._last_action = act
        self.executed_actions.append(act)
        self.step_count += 1

    def finalize_stats(self) -> EpisodeControlStats:
        jerk, tv = compute_trajectory_smoothness(self.executed_actions)
        if self.real_gpu_latencies_ms:
            arr = np.asarray(self.real_gpu_latencies_ms, dtype=np.float64)
            gpu_mean = round(float(np.mean(arr)), 2)
            gpu_p95 = round(float(np.percentile(arr, 95)), 2)
            gpu_p99 = round(float(np.percentile(arr, 99)), 2)
        else:
            gpu_mean = gpu_p95 = gpu_p99 = 0.0

        inj = self.latency.summary()
        active_ratio = max(0.0, (self.step_count - self.stall_steps) / max(1, self.step_count))
        eff_hz = round(self.latency.config.control_freq_hz * active_ratio, 2)
        return EpisodeControlStats(
            total_sim_steps=self.step_count,
            inference_calls=self.inference_calls,
            stall_steps=self.stall_steps,
            underrun_events=self.underrun_events,
            trajectory_jerk=jerk,
            action_tv=tv,
            real_gpu_mean_ms=gpu_mean,
            real_gpu_p95_ms=gpu_p95,
            real_gpu_p99_ms=gpu_p99,
            injected_latency=inj,
            effective_control_hz=eff_hz,
        )
