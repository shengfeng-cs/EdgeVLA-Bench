"""QVLA-style per-module quantization sensitivity audit and latency/VRAM benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from .engine import QuantizationReport, apply_quantization
from .schemes import PRESET_QUANT_PLANS, QuantizationPlan


@dataclass
class QuantSensitivityResult:
    plan_name: str
    description: str
    weight_mb_before: float
    weight_mb_after: float
    compression_ratio: float
    peak_vram_mb: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    action_mse: float
    action_rmse: float
    action_mae: float
    action_max_abs_err: float
    first_step_mae: float
    cosine_similarity: float
    quant_report: Dict[str, Any]

    def to_dict(self) -> dict:
        return asdict(self)


def _time_inference_calls(
    infer_fn: Callable[[Any], np.ndarray],
    samples: List[Any],
    warmup: int = 2,
    repeats: int = 1,
    seed: int = 42,
) -> tuple[List[np.ndarray], List[float], float]:
    """Run synchronized CUDA/CPU inference calls and record outputs, latencies, and peak VRAM."""
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Warmup passes
    for i in range(warmup):
        torch.manual_seed(seed + i)
        if use_cuda:
            torch.cuda.manual_seed_all(seed + i)
        _ = infer_fn(samples[i % len(samples)])
    if use_cuda:
        torch.cuda.synchronize()

    outputs: List[np.ndarray] = []
    latencies_ms: List[float] = []
    for rep in range(repeats):
        for idx, sample in enumerate(samples):
            # Fix RNG seed per sample so Flow Matching noise is identical across BF16 vs quantized models!
            torch.manual_seed(seed + idx)
            if use_cuda:
                torch.cuda.manual_seed_all(seed + idx)
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = infer_fn(sample)
            if use_cuda:
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            if rep == 0:
                outputs.append(np.asarray(out, dtype=np.float32))

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if use_cuda
        else 0.0
    )
    return outputs, latencies_ms, peak_vram_mb


def compute_action_error_metrics(
    ref_outputs: List[np.ndarray],
    cand_outputs: List[np.ndarray],
) -> Dict[str, float]:
    """Compute open-loop action divergence between baseline and quantized action chunks."""
    diffs = [c - r for r, c in zip(ref_outputs, cand_outputs)]
    stacked_diff = np.concatenate([d.reshape(-1) for d in diffs], axis=0)
    stacked_ref = np.concatenate([r.reshape(-1) for r in ref_outputs], axis=0)
    stacked_cand = np.concatenate([c.reshape(-1) for c in cand_outputs], axis=0)

    mse = float(np.mean(stacked_diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(stacked_diff)))
    max_abs = float(np.max(np.abs(stacked_diff)))

    first_step_errs = [np.abs(d[0]).mean() if d.ndim >= 2 else np.abs(d).mean() for d in diffs]
    first_step_mae = float(np.mean(first_step_errs))

    denom = (np.linalg.norm(stacked_ref) * np.linalg.norm(stacked_cand)) + 1e-12
    cos_sim = float(np.dot(stacked_ref, stacked_cand) / denom)
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_abs": max_abs,
        "first_step_mae": first_step_mae,
        "cos_sim": cos_sim,
    }


def run_sensitivity_audit(
    model_factory: Callable[[], Any],
    infer_builder: Callable[[Any], Callable[[Any], np.ndarray]],
    samples: List[Any],
    plan_names: Optional[List[str]] = None,
    warmup: int = 2,
    repeats: int = 2,
    seed: int = 42,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> List[QuantSensitivityResult]:
    """Evaluate baseline + a list of quantization plans with identical RNG noise and probe samples."""
    if not plan_names:
        plan_names = [
            "bf16",
            "int8_wo_all",
            "int4_wo_all",
            "ablate_vision_int4",
            "ablate_vlm_int4",
            "ablate_action_int4",
            "mixed_vit16_vlm4_act8",
            "fake_w8a8_all",
            "fake_w4a8_all",
        ]
    if "bf16" not in plan_names:
        plan_names = ["bf16"] + list(plan_names)

    results: List[QuantSensitivityResult] = []
    ref_outputs: Optional[List[np.ndarray]] = None

    for pname in plan_names:
        plan: QuantizationPlan = PRESET_QUANT_PLANS[pname]
        model = model_factory()
        qreport: QuantizationReport = apply_quantization(model, plan, compute_dtype=compute_dtype)
        infer_fn = infer_builder(model)
        outputs, latencies_ms, peak_vram_mb = _time_inference_calls(
            infer_fn,
            samples=samples,
            warmup=warmup,
            repeats=repeats,
            seed=seed,
        )
        if pname == "bf16":
            ref_outputs = outputs
        assert ref_outputs is not None
        err = compute_action_error_metrics(ref_outputs, outputs)
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        results.append(
            QuantSensitivityResult(
                plan_name=pname,
                description=plan.description,
                weight_mb_before=qreport.before_mb,
                weight_mb_after=qreport.after_mb,
                compression_ratio=qreport.compression_ratio,
                peak_vram_mb=round(peak_vram_mb, 2),
                mean_latency_ms=round(float(np.mean(lat_arr)), 2),
                p50_latency_ms=round(float(np.percentile(lat_arr, 50)), 2),
                p95_latency_ms=round(float(np.percentile(lat_arr, 95)), 2),
                p99_latency_ms=round(float(np.percentile(lat_arr, 99)), 2),
                action_mse=round(err["mse"], 6),
                action_rmse=round(err["rmse"], 6),
                action_mae=round(err["mae"], 6),
                action_max_abs_err=round(err["max_abs"], 6),
                first_step_mae=round(err["first_step_mae"], 6),
                cosine_similarity=round(err["cos_sim"], 6),
                quant_report=qreport.to_dict(),
            )
        )
        # Release GPU memory aggressively between plans (essential on 8GB RTX 4060!)
        del infer_fn
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results
