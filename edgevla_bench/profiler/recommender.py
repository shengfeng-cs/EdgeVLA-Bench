"""Decision-support Edge Chip & Quantization Recommender (`edgevla recommend`).

Synthesizes VLA-Perf analytical Roofline predictions, empirical QVLA visual-robustness findings,
and VLALAGBENCH Sync/Async/RTC scheduling laws to rank edge SoCs and output a complete deployment
prescription (chip + precision plan + denoising steps + scheduler + pitfall warnings).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .hardware import EdgeHardwareProfile, load_hardware_profiles
from .model_spec import VLAModelSpec, load_model_profiles
from .roofline import PRESET_PRECISIONS, PrecisionConfig, RooflineAnalysis, analyze_roofline


@dataclass
class DeploymentRecommendation:
    rank: int
    hardware_key: str
    hardware_name: str
    category: str
    est_price_usd: float
    tdp_watts: float
    precision_key: str
    denoising_steps: int
    recommended_scheduler: str
    recommended_horizon: int
    recommended_blend_steps: int
    mean_latency_ms: float
    p99_latency_ms: float
    effective_p99_with_safety_ms: float
    cpu_share_pct: float
    total_memory_gb: float
    usable_memory_gb: float
    memory_headroom_gb: float
    fits_in_memory: bool
    verdict: str
    score: float
    rationale: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _select_candidate_precisions(hw: EdgeHardwareProfile, perturbation: str) -> List[str]:
    """Choose physically meaningful precision schemes for a hardware target & visual regime."""
    cands = ["bf16", "int8_wo", "mixed_vit16_vlm4_act8", "int4_wo"]
    if hw.supports_native_fp8:
        cands.append("fp8")
    if hw.supports_native_fp4:
        cands.append("fp4")
    return cands


def _score_candidate(
    roofl: RooflineAnalysis,
    hw: EdgeHardwareProfile,
    prec: PrecisionConfig,
    target_hz: float,
    perturbation: str,
    safety_scale: float,
    denoising_steps: int,
) -> DeploymentRecommendation:
    period_ms = 1000.0 / max(1.0, target_hz)
    eff_p99 = roofl.p99_total_ms * safety_scale
    warnings: List[str] = []

    if not roofl.fits_in_memory:
        warnings.append(
            f"OOM: requires {roofl.total_memory_gb:.2f} GB > {roofl.usable_memory_gb:.2f} GB usable."
        )
        return DeploymentRecommendation(
            rank=0,
            hardware_key=hw.key,
            hardware_name=hw.display_name,
            category=hw.category,
            est_price_usd=hw.est_price_usd,
            tdp_watts=hw.tdp_watts,
            precision_key=prec.name,
            denoising_steps=denoising_steps,
            recommended_scheduler="none (OOM)",
            recommended_horizon=0,
            recommended_blend_steps=0,
            mean_latency_ms=roofl.mean_total_ms,
            p99_latency_ms=roofl.p99_total_ms,
            effective_p99_with_safety_ms=round(eff_p99, 1),
            cpu_share_pct=roofl.cpu_share_pct,
            total_memory_gb=roofl.total_memory_gb,
            usable_memory_gb=roofl.usable_memory_gb,
            memory_headroom_gb=roofl.memory_headroom_gb,
            fits_in_memory=False,
            verdict="OOM",
            score=0.0,
            rationale="Exceeds usable edge memory after OS & camera buffer reservation.",
            warnings=warnings,
        )

    # Scheduler selection under target control frequency & safety margin
    stalled_ticks = int(eff_p99 // period_ms)
    if eff_p99 <= period_ms:
        sched = "sync"
        horizon = max(4, min(10, int(target_hz // 2)))
        blend = 0
        verdict = "REALTIME_SYNC_OK"
        rt_score = 40.0
    elif eff_p99 <= period_ms * 10.0:
        sched = "async_rtc" if target_hz >= 40.0 else "async_naive"
        horizon = max(stalled_ticks + 4, 15 if target_hz <= 25.0 else 50)
        blend = 4 if target_hz >= 40.0 else 2
        verdict = "EDGE_ASYNC_RTC_OK" if sched == "async_rtc" else "EDGE_ASYNC_OK"
        # Smooth penalty proportional to latency ratio
        rt_score = max(14.0, 36.0 - 2.2 * (eff_p99 / period_ms))
    else:
        sched = "async_rtc_degraded"
        horizon = max(stalled_ticks + 6, 20)
        blend = 4
        verdict = "LATENCY_BOTTLENECK"
        rt_score = max(4.0, 12.0 - 0.5 * (eff_p99 / period_ms))
        warnings.append(
            f"Effective p99 ({eff_p99:.0f} ms) exceeds 10x control period ({period_ms:.0f} ms); "
            f"consider reducing denoising steps K or splitting VLM to edge server."
        )

    # Empirical QVLA visual robustness & precision accuracy score (0-25)
    if prec.name in ("bf16", "fp8"):
        acc_score = 25.0
    elif prec.name in ("int8_wo", "mixed_vit16_vlm4_act8", "mixed_vlm4_act16"):
        acc_score = 24.0
    elif prec.name == "int4_wo":
        if perturbation in ("medium", "heavy"):
            acc_score = 16.5
            warnings.append(
                "Uniform INT4 quantizes ViT encoder; under medium/heavy visual noise prefer `mixed_vit16_vlm4_act8` (+10% SR empirically)."
            )
        else:
            acc_score = 21.5
    elif prec.name == "fp4":
        acc_score = 22.0 if hw.supports_native_fp4 else 14.0
    else:
        acc_score = 18.0

    # Memory headroom score (0-15)
    headroom_ratio = roofl.memory_headroom_gb / max(0.5, roofl.usable_memory_gb)
    mem_score = min(15.0, 6.0 + 18.0 * headroom_ratio)
    if roofl.memory_headroom_gb < 1.2:
        warnings.append(
            f"Tight memory margin ({roofl.memory_headroom_gb:.2f} GB free); disable background desktop/ROS buffers."
        )

    # Cost & power efficiency score (0-20)
    price = max(150.0, hw.est_price_usd)
    cost_score = min(12.0, 12.0 * (500.0 / (price + 250.0)) * 1.5)
    power_score = min(8.0, 8.0 * (45.0 / (hw.tdp_watts + 25.0)) * 1.2)

    # Actionable engineering warnings from empirical discoveries
    if roofl.cpu_share_pct >= 35.0:
        warnings.append(
            f"ARM CPU image preprocessing accounts for {roofl.cpu_share_pct:.1f}% of latency; "
            "offload resize/normalize to GPU/VIC/ISP pipeline."
        )
    if prec.vlm_w_bits <= 4 and not hw.supports_native_fp4 and hw.category != "edge_npu":
        warnings.append(
            "Ampere/Ada lacks native INT4 Tensor Cores: deploy via TensorRT-LLM/AWQ/Marlin fused W4A16 kernels (avoid Python dequant)."
        )

    total_score = round(rt_score + acc_score + mem_score + cost_score + power_score, 1)
    rationale = (
        f"{verdict} at {target_hz:.0f}Hz ({eff_p99:.1f}ms p99 w/ {safety_scale:.2f}x margin); "
        f"{roofl.total_memory_gb:.2f}/{roofl.usable_memory_gb:.2f}GB mem; "
        f"use {prec.name} + {sched} (H={horizon})."
    )
    return DeploymentRecommendation(
        rank=0,
        hardware_key=hw.key,
        hardware_name=hw.display_name,
        category=hw.category,
        est_price_usd=hw.est_price_usd,
        tdp_watts=hw.tdp_watts,
        precision_key=prec.name,
        denoising_steps=denoising_steps,
        recommended_scheduler=sched,
        recommended_horizon=horizon,
        recommended_blend_steps=blend,
        mean_latency_ms=roofl.mean_total_ms,
        p99_latency_ms=roofl.p99_total_ms,
        effective_p99_with_safety_ms=round(eff_p99, 1),
        cpu_share_pct=roofl.cpu_share_pct,
        total_memory_gb=roofl.total_memory_gb,
        usable_memory_gb=roofl.usable_memory_gb,
        memory_headroom_gb=roofl.memory_headroom_gb,
        fits_in_memory=True,
        verdict=verdict,
        score=total_score,
        rationale=rationale,
        warnings=warnings,
    )


def recommend_edge_deployment(
    model_key: str = "pi05_libero",
    target_hz: Optional[float] = None,
    budget_usd: Optional[float] = None,
    max_tdp_w: Optional[float] = None,
    perturbation: str = "medium",
    denoising_steps: Optional[int] = None,
    safety_scale: float = 1.25,
    include_pc_gpu: bool = False,
    top_k: int = 6,
) -> Dict[str, Any]:
    """Rank edge hardware + precision + scheduler prescriptions for a given VLA deployment target."""
    models = load_model_profiles()
    hws = load_hardware_profiles()
    roofl_key = "act_aloha" if model_key.startswith("act_aloha") else model_key
    if roofl_key not in models:
        raise ValueError(f"Unknown model '{model_key}'. Available: {sorted(models.keys())}")
    m_spec: VLAModelSpec = models[roofl_key]
    hz = float(target_hz) if target_hz is not None else float(m_spec.control_freq_hz)
    k_steps = int(denoising_steps) if denoising_steps is not None else int(m_spec.denoising_steps)

    best_per_hw: List[DeploymentRecommendation] = []
    for hw in hws.values():
        if not include_pc_gpu and hw.category == "pc_gpu":
            continue
        if budget_usd is not None and hw.est_price_usd > budget_usd:
            continue
        if max_tdp_w is not None and hw.tdp_watts > max_tdp_w:
            continue

        hw_cands: List[DeploymentRecommendation] = []
        for pkey in _select_candidate_precisions(hw, perturbation):
            prec = PRESET_PRECISIONS[pkey]
            roofl = analyze_roofline(m_spec, hw, prec, denoising_steps_override=k_steps)
            rec = _score_candidate(roofl, hw, prec, hz, perturbation, safety_scale, k_steps)
            hw_cands.append(rec)
        # Keep the top precision prescription per chip so the user sees a clean chip-level comparison
        hw_cands.sort(key=lambda r: (r.fits_in_memory, r.score), reverse=True)
        if hw_cands:
            best_per_hw.append(hw_cands[0])

    best_per_hw.sort(key=lambda r: (r.fits_in_memory, r.score), reverse=True)
    ranked = best_per_hw[:top_k]
    for i, rec in enumerate(ranked, start=1):
        rec.rank = i

    return {
        "query": {
            "model_key": roofl_key,
            "model_name": m_spec.display_name,
            "target_hz": hz,
            "budget_usd": budget_usd,
            "max_tdp_w": max_tdp_w,
            "perturbation": perturbation,
            "denoising_steps": k_steps,
            "safety_scale": safety_scale,
            "include_pc_gpu": include_pc_gpu,
        },
        "recommendations": [r.to_dict() for r in ranked],
    }
