"""VLALAGBENCH / TIDAL / VLA-HWBench style edge latency and p99 jitter injection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import numpy as np

from edgevla_bench.profiler.roofline import RooflineAnalysis


@dataclass(frozen=True)
class LatencyModelConfig:
    name: str
    mean_ms: float = 0.0
    cpu_preprocess_ms: float = 0.0
    jitter_cv: float = 0.0           # Lognormal CV producing realistic p95/p99 spikes
    spike_prob: float = 0.0          # Probability of thermal throttling / OS preemption spike
    spike_multiplier: float = 1.6
    safety_scale: float = 1.0        # e.g., 1.5x theoretical Roofline margin
    control_freq_hz: float = 20.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def fixed(cls, latency_ms: float, control_freq_hz: float = 20.0) -> "LatencyModelConfig":
        return cls(
            name=f"fixed_{int(round(latency_ms))}ms",
            mean_ms=float(latency_ms),
            cpu_preprocess_ms=0.0,
            jitter_cv=0.0,
            spike_prob=0.0,
            control_freq_hz=control_freq_hz,
        )

    @classmethod
    def from_roofline(
        cls,
        analysis: RooflineAnalysis,
        safety_scale: float = 1.0,
        spike_prob: float = 0.03,
        spike_multiplier: float = 1.55,
    ) -> "LatencyModelConfig":
        # Recover thermal CV implied by p99/mean ratio
        ratio = max(1.001, analysis.p99_total_ms / max(1e-3, analysis.mean_total_ms))
        sigma = math.log(ratio) / 2.3263
        cv = math.sqrt(max(0.0, math.exp(sigma * sigma) - 1.0))
        return cls(
            name=f"edge_{analysis.hardware_key}_{analysis.precision.name}_x{safety_scale:.2f}",
            mean_ms=analysis.gpu_latency_ms * safety_scale,
            cpu_preprocess_ms=analysis.cpu_preprocess_ms * safety_scale,
            jitter_cv=cv,
            spike_prob=spike_prob,
            spike_multiplier=spike_multiplier,
            safety_scale=safety_scale,
            control_freq_hz=1000.0 / analysis.control_period_ms,
        )


class LatencyInjector:
    """Samples per-call end-to-end edge latency (GPU + ARM CPU preprocess + p99 tail jitter)."""

    def __init__(self, config: LatencyModelConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self._frac_step_carry = 0.0
        self.history_ms: list[float] = []

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._frac_step_carry = 0.0
        self.history_ms.clear()

    def sample_latency_ms(self) -> float:
        base = self.config.mean_ms + self.config.cpu_preprocess_ms
        if base <= 0.0:
            self.history_ms.append(0.0)
            return 0.0

        val = base
        if self.config.jitter_cv > 0.0:
            cv = self.config.jitter_cv
            sigma = math.sqrt(math.log(1.0 + cv * cv))
            mu = -0.5 * sigma * sigma
            val *= float(self.rng.lognormal(mean=mu, sigma=sigma))

        if self.config.spike_prob > 0.0 and self.rng.random() < self.config.spike_prob:
            val *= self.config.spike_multiplier

        self.history_ms.append(val)
        return val

    def sample_delay_steps(self) -> tuple[float, int]:
        """Return (sampled_latency_ms, discrete_sim_delay_steps) using fractional carry."""
        lat_ms = self.sample_latency_ms()
        if lat_ms <= 0.0:
            return 0.0, 0
        period_ms = 1000.0 / self.config.control_freq_hz
        exact_steps = (lat_ms / period_ms) + self._frac_step_carry
        delay_steps = int(math.floor(exact_steps + 1e-9))
        self._frac_step_carry = max(0.0, exact_steps - delay_steps)
        return lat_ms, delay_steps

    def summary(self) -> dict:
        if not self.history_ms:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
        arr = np.asarray(self.history_ms, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "max_ms": round(float(np.max(arr)), 2),
        }
