"""Per-module VLA quantization engine supporting packed INT8/INT4, bitsandbytes, TorchAO, and fake WxAy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from edgevla_bench.profiler.model_spec import classify_vla_module_name
from .schemes import ModuleQuantRule, QuantizationPlan


def _per_group_symmetric_quant_dequant(
    w: torch.Tensor,
    bits: int,
    group_size: int = 128,
) -> torch.Tensor:
    """Differentiable-free symmetric group-wise fake quantization on the last dimension."""
    qmax = (1 << (bits - 1)) - 1
    orig_shape = w.shape
    orig_dtype = w.dtype
    w_f = w.float()
    in_dim = orig_shape[-1]
    pad = (group_size - (in_dim % group_size)) % group_size
    if pad:
        w_f = F.pad(w_f, (0, pad))
    grouped = w_f.reshape(-1, w_f.shape[-1] // group_size, group_size)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
    q = torch.clamp(torch.round(grouped / scale), -qmax, qmax)
    deq = (q * scale).reshape(w_f.shape)
    if pad:
        deq = deq[..., :in_dim]
    return deq.reshape(orig_shape).to(orig_dtype)


def _per_token_dynamic_act_quant_dequant(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Dynamic per-token symmetric activation fake quantization."""
    qmax = (1 << (bits - 1)) - 1
    x_f = x.float()
    scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
    q = torch.clamp(torch.round(x_f / scale), -qmax, qmax)
    return (q * scale).to(x.dtype)


class _WeightMetaProxy:
    """Lightweight proxy for `.weight` metadata expected by LeRobot/HuggingFace VLA layers.

    LeRobot's SmolVLA and Pi0/Pi0.5 layers inspect `layer.self_attn.q_proj.weight.dtype` to cast
    activations before projection. Exposing `compute_dtype` (instead of packed `int8`/`uint8`)
    prevents accidental integer truncation of activations.
    """

    def __init__(self, dtype: torch.dtype, device: torch.device, shape: Tuple[int, int]) -> None:
        self.dtype = dtype
        self.device = device
        self.shape = torch.Size(shape)


class PackedInt8Linear(nn.Module):
    """Memory-saving per-channel symmetric INT8 weight-only Linear layer (~2x VRAM reduction)."""

    def __init__(self, linear: Optional[nn.Linear], compute_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.compute_dtype = compute_dtype
        if linear is None:
            return
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q_w = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        self.register_buffer("qweight", q_w)
        self.register_buffer("scale", scale.to(torch.float16).squeeze(1))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear_meta(cls, linear: nn.Linear, compute_dtype: torch.dtype = torch.bfloat16) -> "PackedInt8Linear":
        """Zero-RAM meta shell with exact PackedInt8Linear buffer shapes for mmap checkpoint loading."""
        mod = cls(None, compute_dtype=compute_dtype)
        mod.in_features = linear.in_features
        mod.out_features = linear.out_features
        mod.register_buffer("qweight", torch.empty((linear.out_features, linear.in_features), dtype=torch.int8, device="meta"))
        mod.register_buffer("scale", torch.empty((linear.out_features,), dtype=torch.float16, device="meta"))
        if linear.bias is not None:
            mod.register_buffer("bias", torch.empty((linear.out_features,), dtype=compute_dtype, device="meta"))
        else:
            mod.bias = None
        return mod

    @property
    def weight(self) -> _WeightMetaProxy:
        return _WeightMetaProxy(self.compute_dtype, self.qweight.device, (self.out_features, self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(1)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class PackedInt4Linear(nn.Module):
    """Memory-saving group-wise INT4 (2 weights packed per uint8) Linear layer (~3.5x VRAM reduction)."""

    def __init__(self, linear: Optional[nn.Linear], group_size: int = 128, compute_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.compute_dtype = compute_dtype
        if linear is None:
            return
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().float()
        # Pad in_features to an even multiple of group_size (and even number for 4-bit packing)
        eff_g = max(2, group_size if group_size % 2 == 0 else group_size + 1)
        self.group_size = eff_g
        pad = (eff_g - (self.in_features % eff_g)) % eff_g
        self.padded_in = self.in_features + pad
        if pad:
            w = F.pad(w, (0, pad))
        n_groups = self.padded_in // eff_g
        w_g = w.view(self.out_features, n_groups, eff_g)
        # Asymmetric 4-bit [0, 15] for better precision at 4 bits
        w_min = w_g.amin(dim=-1, keepdim=True)
        w_max = w_g.amax(dim=-1, keepdim=True)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
        q = torch.clamp(torch.round((w_g - w_min) / scale), 0, 15).to(torch.uint8)
        q_flat = q.view(self.out_features, self.padded_in)
        packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
        self.register_buffer("packed_weight", packed.contiguous())
        self.register_buffer("scales", scale.squeeze(-1).to(torch.float16).contiguous())
        self.register_buffer("mins", w_min.squeeze(-1).to(torch.float16).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear_meta(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "PackedInt4Linear":
        """Zero-RAM meta shell with exact PackedInt4Linear buffer shapes for mmap checkpoint loading."""
        mod = cls(None, group_size=group_size, compute_dtype=compute_dtype)
        mod.in_features = linear.in_features
        mod.out_features = linear.out_features
        eff_g = max(2, group_size if group_size % 2 == 0 else group_size + 1)
        mod.group_size = eff_g
        pad = (eff_g - (mod.in_features % eff_g)) % eff_g
        mod.padded_in = mod.in_features + pad
        n_groups = mod.padded_in // eff_g
        mod.register_buffer("packed_weight", torch.empty((mod.out_features, mod.padded_in // 2), dtype=torch.uint8, device="meta"))
        mod.register_buffer("scales", torch.empty((mod.out_features, n_groups), dtype=torch.float16, device="meta"))
        mod.register_buffer("mins", torch.empty((mod.out_features, n_groups), dtype=torch.float16, device="meta"))
        if linear.bias is not None:
            mod.register_buffer("bias", torch.empty((mod.out_features,), dtype=compute_dtype, device="meta"))
        else:
            mod.bias = None
        return mod

    @property
    def weight(self) -> _WeightMetaProxy:
        return _WeightMetaProxy(self.compute_dtype, self.packed_weight.device, (self.out_features, self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = (self.packed_weight & 0x0F).to(x.dtype)
        high = ((self.packed_weight >> 4) & 0x0F).to(x.dtype)
        unpacked = torch.empty(
            (self.out_features, self.padded_in),
            dtype=x.dtype,
            device=self.packed_weight.device,
        )
        unpacked[:, 0::2] = low
        unpacked[:, 1::2] = high
        n_groups = self.padded_in // self.group_size
        w = unpacked.view(self.out_features, n_groups, self.group_size)
        w = w * self.scales.to(x.dtype).unsqueeze(-1) + self.mins.to(x.dtype).unsqueeze(-1)
        w = w.view(self.out_features, self.padded_in)[:, : self.in_features]
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class BnbNF4Linear(nn.Module):
    """Wrapper around bitsandbytes Linear4bit exposing compute_dtype on `.weight` for VLA compatibility."""

    def __init__(self, linear: nn.Linear, compute_dtype: torch.dtype) -> None:
        super().__init__()
        import bitsandbytes as bnb  # type: ignore

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_dtype = compute_dtype
        dev = linear.weight.device
        inner = bnb.nn.Linear4bit(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            compute_dtype=compute_dtype,
            compress_statistics=True,
            quant_type="nf4",
        )
        inner.weight = bnb.nn.Params4bit(
            linear.weight.detach().to("cpu"),
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
        )
        if linear.bias is not None:
            inner.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.inner = inner.to(dev)

    @property
    def weight(self) -> _WeightMetaProxy:
        return _WeightMetaProxy(self.compute_dtype, self.inner.weight.device, (self.out_features, self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x.to(self.compute_dtype))


class FakeQuantLinear(nn.Module):
    """Simulated WxAy quantization (weight fake-quant pre-baked + dynamic per-token activation fake-quant)."""

    def __init__(self, linear: nn.Linear, weight_bits: int = 8, act_bits: int = 8, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.group_size = group_size
        q_w = _per_group_symmetric_quant_dequant(linear.weight.detach(), weight_bits, group_size)
        self.register_buffer("weight", q_w)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits < 16:
            x = _per_token_dynamic_act_quant_dequant(x, self.act_bits)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(x.dtype), bias)


class SmoothQuantLinear(nn.Module):
    """SmoothQuant-style (alpha=0.5) outlier-migrated W8A8 linear layer.

    On its first forward call (warmup), estimates per-input-channel activation magnitudes to compute
    migration scales `s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)`, folds `diag(s)` into W before
    INT8 weight quantization, and divides incoming activations by `s` before dynamic A8 quantization.
    """

    def __init__(self, linear: nn.Linear, alpha: float = 0.5, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.alpha = float(alpha)
        self.group_size = int(group_size)
        self.register_buffer("raw_weight", linear.weight.detach().clone())
        self.register_buffer("weight", _per_group_symmetric_quant_dequant(linear.weight.detach(), 8, group_size))
        self.register_buffer("inv_smooth", torch.ones(linear.in_features, dtype=torch.float32, device=linear.weight.device))
        self._calibrated = False
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

    def _calibrate_from(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            x_flat = x.detach().float().reshape(-1, self.in_features)
            act_max = x_flat.abs().amax(dim=0).clamp(min=1e-5)
            w_max = self.raw_weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
            scales = (act_max.pow(self.alpha) / w_max.pow(1.0 - self.alpha)).clamp(min=1e-4, max=1e4)
            scaled_w = (self.raw_weight.float() * scales.unsqueeze(0)).to(self.raw_weight.dtype)
            self.weight.copy_(_per_group_symmetric_quant_dequant(scaled_w, 8, self.group_size))
            self.inv_smooth.copy_(1.0 / scales)
            self._calibrated = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._calibrated:
            self._calibrate_from(x)
        x_s = x * self.inv_smooth.to(x.dtype)
        x_q = _per_token_dynamic_act_quant_dequant(x_s, 8)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x_q, self.weight.to(x.dtype), bias)


def _convert_linear(linear: nn.Linear, rule: ModuleQuantRule, compute_dtype: torch.dtype) -> Tuple[nn.Module, str]:
    mode = rule.mode
    if mode == "bf16":
        return linear, "bf16"
    if mode == "int8_wo":
        return PackedInt8Linear(linear, compute_dtype=compute_dtype), "int8_wo"
    if mode == "int4_wo":
        return PackedInt4Linear(linear, group_size=rule.group_size, compute_dtype=compute_dtype), "int4_wo"
    if mode == "bnb_nf4":
        if linear.weight.is_cuda:
            try:
                return BnbNF4Linear(linear, compute_dtype), "bnb_nf4"
            except Exception:
                return PackedInt4Linear(linear, group_size=rule.group_size, compute_dtype=compute_dtype), "int4_wo(fallback_from_bnb)"
        return PackedInt4Linear(linear, group_size=rule.group_size, compute_dtype=compute_dtype), "int4_wo(cpu_fallback)"
    if mode == "torchao_int8":
        try:
            from torchao.quantization import Int8WeightOnlyConfig, quantize_  # type: ignore

            wrapper = nn.Sequential(linear)
            quantize_(wrapper, Int8WeightOnlyConfig())
            return wrapper[0], "torchao_int8"
        except Exception:
            return PackedInt8Linear(linear, compute_dtype=compute_dtype), "int8_wo(fallback_from_torchao)"
    if mode == "torchao_int4":
        if linear.weight.is_cuda and linear.weight.dtype == torch.bfloat16 and linear.in_features % rule.group_size == 0 and linear.out_features % 8 == 0:
            try:
                from torchao.quantization import Int4WeightOnlyConfig, quantize_  # type: ignore

                wrapper = nn.Sequential(linear)
                quantize_(wrapper, Int4WeightOnlyConfig(group_size=rule.group_size))
                return wrapper[0], "torchao_int4"
            except Exception:
                pass
        return PackedInt4Linear(linear, group_size=rule.group_size, compute_dtype=compute_dtype), "int4_wo(fallback_from_torchao_int4)"
    if mode == "torchao_fp8":
        if linear.weight.is_cuda and linear.weight.dtype in (torch.bfloat16, torch.float16) and linear.in_features % 16 == 0 and linear.out_features % 16 == 0:
            try:
                from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_  # type: ignore

                wrapper = nn.Sequential(linear)
                quantize_(wrapper, Float8DynamicActivationFloat8WeightConfig())
                return wrapper[0], "torchao_fp8"
            except Exception:
                pass
        return linear, "bf16(fallback_from_torchao_fp8)"
    if mode == "torchao_fp8_wo":
        if linear.weight.is_cuda and linear.weight.dtype in (torch.bfloat16, torch.float16) and linear.in_features % 16 == 0 and linear.out_features % 16 == 0:
            try:
                from torchao.quantization import Float8WeightOnlyConfig, quantize_  # type: ignore

                wrapper = nn.Sequential(linear)
                quantize_(wrapper, Float8WeightOnlyConfig())
                return wrapper[0], "torchao_fp8_wo"
            except Exception:
                pass
        return linear, "bf16(fallback_from_torchao_fp8_wo)"
    if mode == "smooth_w8a8":
        return SmoothQuantLinear(linear, alpha=0.5, group_size=rule.group_size), "smooth_w8a8"
    if mode in ("fake_w8a8", "fake_w4a16", "fake_w4a8"):
        return FakeQuantLinear(linear, rule.weight_bits, rule.act_bits, rule.group_size), mode
    raise ValueError(f"Unsupported quantization mode: {mode}")


def _module_tensor_bytes(model: nn.Module) -> Dict[str, int]:
    """Sum exact parameter + buffer bytes grouped by VLA component."""
    totals = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        totals[classify_vla_module_name(name)] += p.numel() * p.element_size()
    for name, b in model.named_buffers():
        if id(b) in seen:
            continue
        seen.add(id(b))
        totals[classify_vla_module_name(name)] += b.numel() * b.element_size()
    return totals


@dataclass
class QuantizationReport:
    plan_name: str
    description: str
    before_mb: float
    after_mb: float
    compression_ratio: float
    by_group_before_mb: Dict[str, float]
    by_group_after_mb: Dict[str, float]
    layers_quantized: Dict[str, int]
    effective_modes: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def apply_quantization(
    model: nn.Module,
    plan: QuantizationPlan,
    compute_dtype: torch.dtype = torch.bfloat16,
    min_linear_params: int = 1024,
) -> QuantizationReport:
    """In-place per-module quantization of a VLA model according to `plan`."""
    before_bytes = _module_tensor_bytes(model)
    layers_quantized = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}
    modes_seen: Dict[str, set[str]] = {g: set() for g in layers_quantized}

    # Collect target nn.Linear modules first to avoid mutating while iterating
    targets: List[Tuple[str, nn.Module, str, nn.Linear, str, ModuleQuantRule]] = []
    for full_name, mod in model.named_modules():
        if type(mod) is not nn.Linear:
            continue
        if mod.weight.numel() < min_linear_params:
            continue
        group = classify_vla_module_name(full_name)
        rule = plan.rule_for(group)
        if rule.mode == "bf16":
            continue
        parts = full_name.rsplit(".", 1)
        if len(parts) == 2:
            parent_name, attr = parts
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            attr = parts[0]
        targets.append((full_name, parent, attr, mod, group, rule))

    for _full_name, parent, attr, linear, group, rule in targets:
        new_mod, eff_mode = _convert_linear(linear, rule, compute_dtype)
        setattr(parent, attr, new_mod)
        layers_quantized[group] += 1
        modes_seen[group].add(eff_mode)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    after_bytes = _module_tensor_bytes(model)
    before_total = sum(before_bytes.values()) / (1024 ** 2)
    after_total = sum(after_bytes.values()) / (1024 ** 2)
    ratio = before_total / max(1e-6, after_total)

    return QuantizationReport(
        plan_name=plan.name,
        description=plan.description,
        before_mb=round(before_total, 2),
        after_mb=round(after_total, 2),
        compression_ratio=round(ratio, 3),
        by_group_before_mb={k: round(v / (1024 ** 2), 2) for k, v in before_bytes.items()},
        by_group_after_mb={k: round(v / (1024 ** 2), 2) for k, v in after_bytes.items()},
        layers_quantized=layers_quantized,
        effective_modes={k: sorted(v) for k, v in modes_seen.items()},
    )


def save_quantized_weights(
    model: nn.Module,
    plan: QuantizationPlan,
    report: QuantizationReport,
    save_dir: "str | Any",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Persist an already-quantized model's compact state_dict (packed INT8/INT4 buffers) + metadata."""
    import json
    from pathlib import Path

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "quantized_state.pt"
    meta_path = out_dir / "quant_meta.json"

    # Move tensors to CPU cleanly before serializing so checkpoints load on any device
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, state_path)

    meta = {
        "plan": plan.to_dict(),
        "report": report.to_dict(),
        "extra": extra_meta or {},
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"state_path": str(state_path), "meta_path": str(meta_path)}


def apply_quantization_skeleton(
    model: nn.Module,
    plan: QuantizationPlan,
    compute_dtype: torch.dtype = torch.bfloat16,
    min_linear_params: int = 1024,
) -> Dict[str, int]:
    """Swap nn.Linear layers into zero-RAM meta-device PackedInt8/Int4 shells (for mmap loading)."""
    layers_swapped = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}
    targets: List[Tuple[nn.Module, str, nn.Linear, str, ModuleQuantRule]] = []
    for full_name, mod in model.named_modules():
        if type(mod) is not nn.Linear:
            continue
        if mod.weight.numel() < min_linear_params:
            continue
        group = classify_vla_module_name(full_name)
        rule = plan.rule_for(group)
        if rule.mode == "bf16":
            continue
        parts = full_name.rsplit(".", 1)
        if len(parts) == 2:
            parent = model.get_submodule(parts[0])
            attr = parts[1]
        else:
            parent = model
            attr = parts[0]
        targets.append((parent, attr, mod, group, rule))

    for parent, attr, linear, group, rule in targets:
        if rule.mode == "int8_wo":
            shell = PackedInt8Linear.from_linear_meta(linear, compute_dtype=compute_dtype)
        elif rule.mode == "int4_wo":
            shell = PackedInt4Linear.from_linear_meta(linear, group_size=rule.group_size, compute_dtype=compute_dtype)
        else:
            raise ValueError(f"Meta skeleton loading supports int8_wo/int4_wo, got '{rule.mode}'")
        setattr(parent, attr, shell)
        layers_swapped[group] += 1
    return layers_swapped


def _materialize_remaining_meta_buffers(model: nn.Module, device: torch.device) -> None:
    """Recompute tiny non-persistent buffers (e.g., RoPE inv_freq, position_ids) after meta+assign load."""
    for mod in model.modules():
        has_meta_buf = any(b is not None and b.device.type == "meta" for b in mod._buffers.values())
        if not has_meta_buf:
            continue
        # HuggingFace RotaryEmbedding (Gemma / PaliGemma / Llama / SigLIP)
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "config"):
            inv_freq, attn_scaling = mod.rope_init_fn(mod.config, device=device)
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq = inv_freq
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attn_scaling
        # SigLIP VisionEmbeddings non-persistent position_ids
        elif "position_ids" in mod._buffers and mod._buffers["position_ids"] is not None and mod._buffers["position_ids"].device.type == "meta":
            shape = mod._buffers["position_ids"].shape
            n = shape[-1]
            pos = torch.arange(n, dtype=torch.long, device=device).reshape(shape)
            mod.register_buffer("position_ids", pos, persistent=False)


def load_prequantized_weights(
    skeleton_model: nn.Module,
    plan: QuantizationPlan,
    save_dir: "str | Any",
    device: torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> QuantizationReport:
    """Load saved packed INT8/INT4 checkpoint with near-zero CPU RAM using meta skeleton + mmap."""
    import gc
    import json
    from pathlib import Path

    in_dir = Path(save_dir)
    state_path = in_dir / "quantized_state.pt"
    meta_path = in_dir / "quant_meta.json"

    is_meta = any(p.device.type == "meta" for p in skeleton_model.parameters())
    if is_meta:
        apply_quantization_skeleton(skeleton_model, plan, compute_dtype=compute_dtype)
    else:
        skeleton_model = skeleton_model.to(dtype=compute_dtype)
        apply_quantization(skeleton_model, plan, compute_dtype=compute_dtype)

    # mmap=True keeps tensors file-backed on disk without duplicating 3-4 GB into RAM / OS pagefile!
    state_dict = torch.load(state_path, map_location="cpu", mmap=True, weights_only=True)
    skeleton_model.load_state_dict(state_dict, strict=True, assign=True)
    _materialize_remaining_meta_buffers(skeleton_model, device=device)

    # Move module-by-module directly from mmap onto target device, keeping unused `lm_head` on CPU
    # so 8GB GPUs reclaim ~400-750 MB VRAM and avoid OS pagefile pressure.
    for mod_name, mod in skeleton_model.named_modules():
        if mod_name.endswith(".lm_head") or mod_name == "lm_head":
            continue
        for p_name, p in list(mod._parameters.items()):
            if p is not None and p.device != device:
                mod._parameters[p_name] = nn.Parameter(p.data.to(device), requires_grad=p.requires_grad)
        for b_name, b in list(mod._buffers.items()):
            if b is not None and b.device != device:
                mod._buffers[b_name] = b.to(device)

    del state_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rep_d = meta.get("report")
        if rep_d:
            return QuantizationReport(**rep_d)
    return QuantizationReport(
        plan_name=plan.name,
        description=plan.description,
        before_mb=0.0,
        after_mb=0.0,
        compression_ratio=1.0,
        by_group_before_mb={},
        by_group_after_mb={},
        layers_quantized={},
    )
