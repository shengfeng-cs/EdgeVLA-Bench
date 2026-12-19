"""Edge and PC hardware profiles for analytical Roofline modeling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import yaml


DEFAULT_HARDWARE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "hardware_profiles.yaml"


@dataclass(frozen=True)
class EdgeHardwareProfile:
    key: str
    display_name: str
    architecture: str
    category: str
    memory_gb: float
    memory_bandwidth_gbs: float
    tflops_fp16: float
    tflops_fp8: float
    tflops_int8: float
    tflops_int4: float
    supports_native_fp8: bool
    supports_native_fp4: bool
    supports_native_int8: bool
    unified_memory: bool
    os_reserved_gb: float
    camera_buffer_gb: float
    memory_contention_factor: float
    compute_utilization: float
    bandwidth_utilization: float
    cpu_preprocess_ms: float
    thermal_jitter_cv: float
    tdp_watts: float
    est_price_usd: float = 0.0

    @property
    def usable_memory_gb(self) -> float:
        return max(0.5, self.memory_gb - self.os_reserved_gb - self.camera_buffer_gb)

    @property
    def effective_bandwidth_gbs(self) -> float:
        # Unified memory contention reduces achievable GPU DRAM bandwidth on edge SoCs.
        return (self.memory_bandwidth_gbs * self.bandwidth_utilization) / self.memory_contention_factor

    def effective_tflops(self, weight_bits: int, act_bits: int = 16, quant_format: str = "int") -> float:
        """Return achievable dense compute throughput (TFLOPS) for a given precision."""
        fmt = quant_format.lower()
        if weight_bits <= 4 and act_bits <= 4 and fmt == "fp" and self.supports_native_fp4:
            peak = self.tflops_int4
        elif weight_bits <= 4:
            # W4A16 on Ampere/Ada dequantizes weights to FP16 in registers; INT4 NPU can use int4 peak.
            if self.category == "edge_npu":
                peak = self.tflops_int4
            elif self.supports_native_fp4 and fmt == "fp":
                peak = self.tflops_int4 * 0.75
            else:
                peak = self.tflops_fp16 * 0.92
        elif weight_bits <= 8 and act_bits <= 8:
            if fmt == "fp" and self.supports_native_fp8:
                peak = self.tflops_fp8
            elif self.supports_native_int8:
                peak = self.tflops_int8
            else:
                peak = self.tflops_fp16
        elif weight_bits <= 8:
            # W8A16 weight-only quantization: memory traffic drops 2x, compute runs in FP16 tensor cores.
            peak = self.tflops_fp16 * 0.96
        else:
            peak = self.tflops_fp16
        return peak * self.compute_utilization

    def ridge_point(self, weight_bits: int, act_bits: int = 16, quant_format: str = "int") -> float:
        """Arithmetic intensity ridge point (FLOPs / Byte) separating memory- and compute-bound."""
        tflops = self.effective_tflops(weight_bits, act_bits, quant_format)
        bw = self.effective_bandwidth_gbs
        return (tflops * 1e12) / (bw * 1e9)

    def tail_multiplier(self, quantile: str = "p99") -> float:
        """Lognormal tail multiplier approximating thermal throttling and OS scheduling jitter."""
        cv = self.thermal_jitter_cv
        # For lognormal with small CV, sigma ~= sqrt(ln(1 + cv^2)); z95=1.645, z99=2.326.
        import math

        sigma = math.sqrt(math.log(1.0 + cv * cv))
        mu = -0.5 * sigma * sigma
        z = {"p50": 0.0, "p90": 1.2816, "p95": 1.6449, "p99": 2.3263}[quantile]
        return math.exp(mu + z * sigma)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usable_memory_gb"] = round(self.usable_memory_gb, 3)
        d["effective_bandwidth_gbs"] = round(self.effective_bandwidth_gbs, 2)
        return d


def load_hardware_profiles(config_path: Path | str | None = None) -> Dict[str, EdgeHardwareProfile]:
    path = Path(config_path) if config_path else DEFAULT_HARDWARE_CONFIG
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    profiles: Dict[str, EdgeHardwareProfile] = {}
    for key, cfg in raw["profiles"].items():
        profiles[key] = EdgeHardwareProfile(key=key, **cfg)
    return profiles
