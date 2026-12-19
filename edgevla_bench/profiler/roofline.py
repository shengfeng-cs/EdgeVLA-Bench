"""VLA-Perf inspired analytical Roofline performance model for edge VLA deployment.

Models:
  1. Per-stage FLOPs, DRAM traffic, Arithmetic Intensity, and compute vs memory bound.
  2. Mixed-precision quantization per VLA stage (Vision / VLM / Action Expert).
  3. Real-to-edge gap factors (VLA-HWBench):
     - ARM CPU image preprocessing overhead
     - Unified memory capacity & contention
     - Thermal/OS p95 & p99 tail latency
  4. Control feasibility & edge-cloud split guidance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from .hardware import EdgeHardwareProfile
from .model_spec import VLAModelSpec


@dataclass(frozen=True)
class PrecisionConfig:
    """Per-module weight/activation quantization scheme for Roofline prediction."""

    name: str
    vision_w_bits: int = 16
    vlm_w_bits: int = 16
    action_w_bits: int = 16
    act_bits: int = 16
    quant_format: str = "int"  # "int" | "fp"

    def to_dict(self) -> dict:
        return asdict(self)


PRESET_PRECISIONS: Dict[str, PrecisionConfig] = {
    "bf16": PrecisionConfig("bf16", 16, 16, 16, 16, "fp"),
    "fp8": PrecisionConfig("fp8", 8, 8, 8, 8, "fp"),
    "int8_wo": PrecisionConfig("int8_wo", 8, 8, 8, 16, "int"),
    "w8a8": PrecisionConfig("w8a8", 8, 8, 8, 8, "int"),
    "int4_wo": PrecisionConfig("int4_wo", 4, 4, 4, 16, "int"),
    "fp4": PrecisionConfig("fp4", 4, 4, 4, 4, "fp"),
    "mixed_vlm4_act16": PrecisionConfig("mixed_vlm4_act16", 8, 4, 16, 16, "int"),
    "mixed_vit16_vlm4_act8": PrecisionConfig("mixed_vit16_vlm4_act8", 16, 4, 8, 16, "int"),
}


@dataclass
class StageRooflineResult:
    stage: str
    weight_bits: int
    act_bits: int
    flops_g: float
    bytes_mb: float
    arithmetic_intensity: float
    ridge_point: float
    compute_ms: float
    memory_ms: float
    latency_ms: float
    bottleneck: str  # "compute" | "memory" | "cpu"

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "flops_g": round(self.flops_g, 3),
            "bytes_mb": round(self.bytes_mb, 2),
            "arithmetic_intensity": round(self.arithmetic_intensity, 2),
            "ridge_point": round(self.ridge_point, 2),
            "compute_ms": round(self.compute_ms, 3),
            "memory_ms": round(self.memory_ms, 3),
            "latency_ms": round(self.latency_ms, 3),
            "bottleneck": self.bottleneck,
        }


@dataclass
class RooflineAnalysis:
    model_key: str
    model_name: str
    hardware_key: str
    hardware_name: str
    precision: PrecisionConfig
    stages: List[StageRooflineResult]
    gpu_latency_ms: float
    cpu_preprocess_ms: float
    mean_total_ms: float
    p95_total_ms: float
    p99_total_ms: float
    cpu_share_pct: float
    max_chunk_hz: float
    control_period_ms: float
    sync_steps_stalled: int
    async_feasible: bool
    recommended_action_horizon: int
    weights_gb: float
    kv_cache_gb: float
    workspace_gb: float
    total_memory_gb: float
    usable_memory_gb: float
    memory_headroom_gb: float
    fits_in_memory: bool
    dominant_bottleneck: str
    deployment_verdict: str

    def to_dict(self) -> dict:
        return {
            "model_key": self.model_key,
            "model_name": self.model_name,
            "hardware_key": self.hardware_key,
            "hardware_name": self.hardware_name,
            "precision": self.precision.to_dict(),
            "stages": [s.to_dict() for s in self.stages],
            "gpu_latency_ms": round(self.gpu_latency_ms, 2),
            "cpu_preprocess_ms": round(self.cpu_preprocess_ms, 2),
            "mean_total_ms": round(self.mean_total_ms, 2),
            "p95_total_ms": round(self.p95_total_ms, 2),
            "p99_total_ms": round(self.p99_total_ms, 2),
            "cpu_share_pct": round(self.cpu_share_pct, 1),
            "max_chunk_hz": round(self.max_chunk_hz, 2),
            "control_period_ms": round(self.control_period_ms, 2),
            "sync_steps_stalled": self.sync_steps_stalled,
            "async_feasible": self.async_feasible,
            "recommended_action_horizon": self.recommended_action_horizon,
            "weights_gb": round(self.weights_gb, 3),
            "kv_cache_gb": round(self.kv_cache_gb, 4),
            "workspace_gb": round(self.workspace_gb, 3),
            "total_memory_gb": round(self.total_memory_gb, 3),
            "usable_memory_gb": round(self.usable_memory_gb, 3),
            "memory_headroom_gb": round(self.memory_headroom_gb, 3),
            "fits_in_memory": self.fits_in_memory,
            "dominant_bottleneck": self.dominant_bottleneck,
            "deployment_verdict": self.deployment_verdict,
        }


def _transformer_layer_flops(seq_q: int, seq_kv: int, d: int, d_ff: int, num_heads: int, num_kv_heads: int, swiglu: bool = True) -> float:
    """Analytical FLOPs (2 * MACs) for one Transformer layer with GQA and SwiGLU/GELU MLP."""
    head_dim = d // num_heads
    kv_dim = num_kv_heads * head_dim
    # Projections: Q (d->d), K (d->kv_dim), V (d->kv_dim), O (d->d)
    proj_flops = 2.0 * seq_q * (2 * d * d + 2 * d * kv_dim)
    # Attention: QK^T and Att*V
    attn_flops = 4.0 * seq_q * seq_kv * d
    # MLP: SwiGLU has 3 linears (gate, up, down); standard ViT MLP has 2 linears
    mlp_mats = 3 if swiglu else 2
    mlp_flops = 2.0 * seq_q * (mlp_mats * d * d_ff)
    return proj_flops + attn_flops + mlp_flops


def _roofline_stage(
    stage: str,
    flops: float,
    total_bytes: float,
    hw: EdgeHardwareProfile,
    w_bits: int,
    a_bits: int,
    q_fmt: str,
) -> StageRooflineResult:
    eff_tflops = hw.effective_tflops(w_bits, a_bits, q_fmt)
    eff_bw_gbs = hw.effective_bandwidth_gbs
    ridge = hw.ridge_point(w_bits, a_bits, q_fmt)
    ai = flops / max(1.0, total_bytes)
    compute_ms = (flops / (eff_tflops * 1e12)) * 1e3
    memory_ms = (total_bytes / (eff_bw_gbs * 1e9)) * 1e3
    latency_ms = max(compute_ms, memory_ms)
    bottleneck = "compute" if compute_ms >= memory_ms else "memory"
    return StageRooflineResult(
        stage=stage,
        weight_bits=w_bits,
        act_bits=a_bits,
        flops_g=flops / 1e9,
        bytes_mb=total_bytes / (1024 ** 2),
        arithmetic_intensity=ai,
        ridge_point=ridge,
        compute_ms=compute_ms,
        memory_ms=memory_ms,
        latency_ms=latency_ms,
        bottleneck=bottleneck,
    )


def analyze_roofline(
    model: VLAModelSpec,
    hw: EdgeHardwareProfile,
    precision: PrecisionConfig,
    denoising_steps_override: Optional[int] = None,
    chunk_size_override: Optional[int] = None,
) -> RooflineAnalysis:
    """Run analytical Roofline modeling for a VLA model on a target edge/PC chip."""
    steps = denoising_steps_override if denoising_steps_override is not None else model.denoising_steps
    chunk = chunk_size_override if chunk_size_override is not None else model.chunk_size
    act_bytes = precision.act_bits / 8.0

    # --- Stage 0: CPU image preprocessing (resize, normalize, tensor upload) ---
    cpu_ms = hw.cpu_preprocess_ms * model.num_cameras
    stage_cpu = StageRooflineResult(
        stage="cpu_preprocess",
        weight_bits=16,
        act_bits=8,
        flops_g=0.0,
        bytes_mb=(model.num_cameras * model.image_size * model.image_size * 3 * 2) / (1024 ** 2),
        arithmetic_intensity=0.0,
        ridge_point=0.0,
        compute_ms=cpu_ms,
        memory_ms=0.0,
        latency_ms=cpu_ms,
        bottleneck="cpu",
    )

    # --- Stage 1: Vision Encoder (batch = num_cameras) ---
    vis = model.vision
    vis_flops = model.num_cameras * vis.num_layers * _transformer_layer_flops(
        seq_q=vis.tokens_per_image,
        seq_kv=vis.tokens_per_image,
        d=vis.hidden_size,
        d_ff=vis.intermediate_size,
        num_heads=vis.num_heads,
        num_kv_heads=vis.num_heads,
        swiglu=False,
    )
    vis_weight_bytes = vis.params_m * 1e6 * (precision.vision_w_bits / 8.0)
    # Activation read/write traffic across layers
    vis_act_bytes = model.num_cameras * vis.num_layers * vis.tokens_per_image * vis.hidden_size * act_bytes * 6.0
    stage_vision = _roofline_stage(
        "vision_encoder",
        vis_flops,
        vis_weight_bytes + vis_act_bytes,
        hw,
        precision.vision_w_bits,
        precision.act_bits,
        precision.quant_format,
    )

    # --- Stage 2: VLM Prefill (multimodal visual + language tokens) ---
    vlm = model.vlm
    s_vlm = model.num_cameras * vis.projected_tokens_per_image + model.prompt_tokens
    vlm_flops = vlm.num_layers * _transformer_layer_flops(
        seq_q=s_vlm,
        seq_kv=s_vlm,
        d=vlm.hidden_size,
        d_ff=vlm.intermediate_size,
        num_heads=vlm.num_heads,
        num_kv_heads=vlm.num_kv_heads,
        swiglu=True,
    )
    vlm_weight_bytes = vlm.params_m * 1e6 * (precision.vlm_w_bits / 8.0)
    vlm_head_dim = vlm.hidden_size // vlm.num_heads
    kv_cache_bytes = 2.0 * vlm.num_layers * vlm.num_kv_heads * vlm_head_dim * s_vlm * act_bytes
    vlm_act_bytes = vlm.num_layers * s_vlm * vlm.hidden_size * act_bytes * 6.0 + kv_cache_bytes
    stage_vlm = _roofline_stage(
        "vlm_prefill",
        vlm_flops,
        vlm_weight_bytes + vlm_act_bytes,
        hw,
        precision.vlm_w_bits,
        precision.act_bits,
        precision.quant_format,
    )

    # --- Stage 3: Action Generation (Flow Matching denoising OR Autoregressive decode) ---
    act = model.action_expert
    if model.action_head_type == "flow_matching":
        # Each denoising step runs Action Expert over `chunk` tokens attending to VLM KV cache + chunk tokens
        step_flops = act.num_layers * _transformer_layer_flops(
            seq_q=chunk,
            seq_kv=s_vlm + chunk,
            d=act.hidden_size,
            d_ff=act.intermediate_size,
            num_heads=act.num_heads,
            num_kv_heads=act.num_kv_heads,
            swiglu=True,
        )
        act_flops = steps * step_flops
        act_weight_bytes_per_step = act.params_m * 1e6 * (precision.action_w_bits / 8.0)
        act_stream_bytes = steps * (
            act_weight_bytes_per_step
            + kv_cache_bytes
            + act.num_layers * chunk * act.hidden_size * act_bytes * 4.0
        )
        act_w_bits_used = precision.action_w_bits
        act_stage_name = f"action_flow_matching({steps}steps)"
    else:
        # Autoregressive decoding (e.g., OpenVLA): each action token reads full VLM weights + KV cache
        step_flops = vlm.num_layers * _transformer_layer_flops(
            seq_q=1,
            seq_kv=s_vlm + steps // 2,
            d=vlm.hidden_size,
            d_ff=vlm.intermediate_size,
            num_heads=vlm.num_heads,
            num_kv_heads=vlm.num_kv_heads,
            swiglu=True,
        )
        act_flops = steps * step_flops
        act_stream_bytes = steps * (vlm_weight_bytes + kv_cache_bytes)
        act_w_bits_used = precision.vlm_w_bits
        act_stage_name = f"action_ar_decode({steps}toks)"

    stage_action = _roofline_stage(
        act_stage_name,
        act_flops,
        act_stream_bytes,
        hw,
        act_w_bits_used,
        precision.act_bits,
        precision.quant_format,
    )

    stages = [stage_cpu, stage_vision, stage_vlm, stage_action]
    # Add small kernel-launch / synchronization overhead (typical PyTorch eager / TRT runtime)
    kernel_overhead_ms = 2.5 if hw.category == "pc_gpu" else 4.0
    gpu_latency_ms = stage_vision.latency_ms + stage_vlm.latency_ms + stage_action.latency_ms + kernel_overhead_ms
    mean_total_ms = cpu_ms + gpu_latency_ms
    p95_total_ms = mean_total_ms * hw.tail_multiplier("p95")
    p99_total_ms = mean_total_ms * hw.tail_multiplier("p99")
    cpu_share_pct = 100.0 * cpu_ms / max(1e-6, mean_total_ms)

    # --- Memory footprint & Unified Memory check ---
    act_static_weight_bytes = act.params_m * 1e6 * (precision.action_w_bits / 8.0)
    weights_gb = (vis_weight_bytes + vlm_weight_bytes + act_static_weight_bytes) / (1024 ** 3)
    kv_cache_gb = kv_cache_bytes / (1024 ** 3)
    # Activation + CUDA/TensorRT workspace scales gently with model size
    workspace_gb = max(0.35, 0.14 * weights_gb + 0.25)
    total_memory_gb = weights_gb + kv_cache_gb + workspace_gb
    usable_gb = hw.usable_memory_gb
    headroom_gb = usable_gb - total_memory_gb
    fits = headroom_gb >= 0.0

    # --- Control loop feasibility ---
    control_period_ms = 1000.0 / model.control_freq_hz
    max_chunk_hz = 1000.0 / max(1e-3, mean_total_ms)
    import math

    sync_steps_stalled = max(1, math.ceil(p99_total_ms / control_period_ms))
    # Async execution is feasible when an entire inference (at p99) completes before the chunk expires
    chunk_duration_ms = chunk * control_period_ms
    async_feasible = fits and (p99_total_ms < 0.85 * chunk_duration_ms) and (chunk > 1)
    recommended_horizon = min(chunk, max(1, math.ceil(p99_total_ms / control_period_ms) + 2))

    # Dominant bottleneck across all stages
    slowest_stage = max(stages, key=lambda s: s.latency_ms)
    dominant_bottleneck = f"{slowest_stage.stage}:{slowest_stage.bottleneck}"

    if not fits:
        verdict = f"OOM (short by {-headroom_gb:.2f} GB) -> quantize further or offload"
    elif p99_total_ms <= control_period_ms:
        verdict = "REALTIME_SYNC_OK (p99 fits 1 control step)"
    elif async_feasible and p99_total_ms <= 250.0:
        verdict = f"EDGE_ASYNC_OK (use async/RTC, horizon >= {recommended_horizon} steps)"
    elif async_feasible:
        verdict = f"HIGH_LAG_RISK (p99={p99_total_ms:.0f}ms; reduce denoising steps or distill)"
    else:
        verdict = "NOT_REALTIME -> quantize/prune or split edge-server"

    return RooflineAnalysis(
        model_key=model.key,
        model_name=model.display_name,
        hardware_key=hw.key,
        hardware_name=hw.display_name,
        precision=precision,
        stages=stages,
        gpu_latency_ms=gpu_latency_ms,
        cpu_preprocess_ms=cpu_ms,
        mean_total_ms=mean_total_ms,
        p95_total_ms=p95_total_ms,
        p99_total_ms=p99_total_ms,
        cpu_share_pct=cpu_share_pct,
        max_chunk_hz=max_chunk_hz,
        control_period_ms=control_period_ms,
        sync_steps_stalled=sync_steps_stalled,
        async_feasible=async_feasible,
        recommended_action_horizon=recommended_horizon,
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        workspace_gb=workspace_gb,
        total_memory_gb=total_memory_gb,
        usable_memory_gb=usable_gb,
        memory_headroom_gb=headroom_gb,
        fits_in_memory=fits,
        dominant_bottleneck=dominant_bottleneck,
        deployment_verdict=verdict,
    )


def run_roofline_matrix(
    models: Dict[str, VLAModelSpec],
    hardwares: Dict[str, EdgeHardwareProfile],
    precisions: List[PrecisionConfig],
) -> List[RooflineAnalysis]:
    results: List[RooflineAnalysis] = []
    for model in models.values():
        for hw in hardwares.values():
            for prec in precisions:
                results.append(analyze_roofline(model, hw, prec))
    return results
