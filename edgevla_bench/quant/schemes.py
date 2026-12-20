"""Quantization scheme definitions and QVLA-style per-module ablation presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class ModuleQuantRule:
    """Quantization specification for a single VLA component (vision / vlm / action_expert)."""

    mode: str = "bf16"  # "bf16" | "int8_wo" | "int4_wo" | "bnb_nf4" | "torchao_int8" | "fake_w8a8" | "fake_w4a16" | "fake_w4a8"
    weight_bits: int = 16
    act_bits: int = 16
    group_size: int = 128

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class QuantizationPlan:
    """Full per-module quantization policy for a VLA model."""

    name: str
    description: str
    vision: ModuleQuantRule
    vlm: ModuleQuantRule
    action_expert: ModuleQuantRule
    other: ModuleQuantRule = ModuleQuantRule("bf16", 16, 16, 128)

    def rule_for(self, group: str) -> ModuleQuantRule:
        if group == "vision":
            return self.vision
        if group == "vlm":
            return self.vlm
        if group == "action_expert":
            return self.action_expert
        return self.other

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "vision": self.vision.to_dict(),
            "vlm": self.vlm.to_dict(),
            "action_expert": self.action_expert.to_dict(),
            "other": self.other.to_dict(),
        }


_BF16 = ModuleQuantRule("bf16", 16, 16, 128)
_INT8_WO = ModuleQuantRule("int8_wo", 8, 16, 128)
_INT4_WO = ModuleQuantRule("int4_wo", 4, 16, 128)
_BNB_NF4 = ModuleQuantRule("bnb_nf4", 4, 16, 64)
_TORCHAO_INT8 = ModuleQuantRule("torchao_int8", 8, 16, 128)
_TORCHAO_INT4 = ModuleQuantRule("torchao_int4", 4, 16, 128)
_TORCHAO_FP8 = ModuleQuantRule("torchao_fp8", 8, 8, 128)
_TORCHAO_FP8_WO = ModuleQuantRule("torchao_fp8_wo", 8, 16, 128)
_FAKE_W8A8 = ModuleQuantRule("fake_w8a8", 8, 8, 128)
_SMOOTH_W8A8 = ModuleQuantRule("smooth_w8a8", 8, 8, 128)
_FAKE_W4A16 = ModuleQuantRule("fake_w4a16", 4, 16, 128)
_FAKE_W4A8 = ModuleQuantRule("fake_w4a8", 4, 8, 128)


PRESET_QUANT_PLANS: Dict[str, QuantizationPlan] = {
    "bf16": QuantizationPlan(
        name="bf16",
        description="Unquantized BF16/FP16 reference baseline",
        vision=_BF16,
        vlm=_BF16,
        action_expert=_BF16,
    ),
    "int8_wo_all": QuantizationPlan(
        name="int8_wo_all",
        description="Real packed INT8 weight-only quantization across all VLA modules",
        vision=_INT8_WO,
        vlm=_INT8_WO,
        action_expert=_INT8_WO,
    ),
    "int4_wo_all": QuantizationPlan(
        name="int4_wo_all",
        description="Real packed INT4 (g128) weight-only quantization across all VLA modules",
        vision=_INT4_WO,
        vlm=_INT4_WO,
        action_expert=_INT4_WO,
    ),
    "bnb_nf4_all": QuantizationPlan(
        name="bnb_nf4_all",
        description="bitsandbytes NF4 4-bit quantization across all VLA modules",
        vision=_BNB_NF4,
        vlm=_BNB_NF4,
        action_expert=_BNB_NF4,
    ),
    "bnb_nf4_vlm_only": QuantizationPlan(
        name="bnb_nf4_vlm_only",
        description="Mixed precision: bitsandbytes NF4 on VLM backbone, BF16 on Vision & Action Expert",
        vision=_BF16,
        vlm=_BNB_NF4,
        action_expert=_BF16,
    ),
    "torchao_int8_all": QuantizationPlan(
        name="torchao_int8_all",
        description="TorchAO fused INT8 weight-only quantization across all VLA modules",
        vision=_TORCHAO_INT8,
        vlm=_TORCHAO_INT8,
        action_expert=_TORCHAO_INT8,
    ),
    "torchao_int4_all": QuantizationPlan(
        name="torchao_int4_all",
        description="TorchAO TinyGEMM fused INT4 (g128) weight-only quantization across all VLA modules",
        vision=_TORCHAO_INT4,
        vlm=_TORCHAO_INT4,
        action_expert=_TORCHAO_INT4,
    ),
    "torchao_fp8_all": QuantizationPlan(
        name="torchao_fp8_all",
        description="Native Ada/Blackwell FP8 dynamic activation + FP8 weight Tensor Core quantization (TorchAO)",
        vision=_TORCHAO_FP8,
        vlm=_TORCHAO_FP8,
        action_expert=_TORCHAO_FP8,
    ),
    "torchao_fp8_wo_all": QuantizationPlan(
        name="torchao_fp8_wo_all",
        description="TorchAO FP8 weight-only quantization across all VLA modules",
        vision=_TORCHAO_FP8_WO,
        vlm=_TORCHAO_FP8_WO,
        action_expert=_TORCHAO_FP8_WO,
    ),
    "mixed_vit16_vlm_ao4_act_ao8": QuantizationPlan(
        name="mixed_vit16_vlm_ao4_act_ao8",
        description="Fused QVLA mixed precision: Vision BF16 + VLM TorchAO INT4 TinyGEMM + Action TorchAO INT8",
        vision=_BF16,
        vlm=_TORCHAO_INT4,
        action_expert=_TORCHAO_INT8,
    ),
    "mixed_vit16_vlm_fp8_act_fp8": QuantizationPlan(
        name="mixed_vit16_vlm_fp8_act_fp8",
        description="Fused Ada/Thor FP8 QVLA: Vision BF16 + VLM/Action native FP8 dynamic",
        vision=_BF16,
        vlm=_TORCHAO_FP8,
        action_expert=_TORCHAO_FP8,
    ),
    "mixed_vit16_vlm4_act16": QuantizationPlan(
        name="mixed_vit16_vlm4_act16",
        description="QVLA mixed precision: Vision BF16 + VLM INT4 + Action Expert BF16",
        vision=_BF16,
        vlm=_INT4_WO,
        action_expert=_BF16,
    ),
    "mixed_vit16_vlm4_act8": QuantizationPlan(
        name="mixed_vit16_vlm4_act8",
        description="QVLA mixed precision: Vision BF16 + VLM INT4 + Action Expert INT8",
        vision=_BF16,
        vlm=_INT4_WO,
        action_expert=_INT8_WO,
    ),
    "mixed_vit8_vlm4_act16": QuantizationPlan(
        name="mixed_vit8_vlm4_act16",
        description="QVLA mixed precision: Vision INT8 + VLM INT4 + Action Expert BF16",
        vision=_INT8_WO,
        vlm=_INT4_WO,
        action_expert=_BF16,
    ),
    # --- Single-module ablation plans for QVLA sensitivity ranking ---
    "ablate_vision_int4": QuantizationPlan(
        name="ablate_vision_int4",
        description="Single-module sensitivity probe: ONLY Vision Encoder quantized to INT4",
        vision=_INT4_WO,
        vlm=_BF16,
        action_expert=_BF16,
    ),
    "ablate_vlm_int4": QuantizationPlan(
        name="ablate_vlm_int4",
        description="Single-module sensitivity probe: ONLY VLM Backbone quantized to INT4",
        vision=_BF16,
        vlm=_INT4_WO,
        action_expert=_BF16,
    ),
    "ablate_action_int4": QuantizationPlan(
        name="ablate_action_int4",
        description="Single-module sensitivity probe: ONLY Action Expert quantized to INT4",
        vision=_BF16,
        vlm=_BF16,
        action_expert=_INT4_WO,
    ),
    # --- Edge W8A8 / W4A8 activation-quantized simulation ---
    "fake_w8a8_all": QuantizationPlan(
        name="fake_w8a8_all",
        description="Simulated W8A8 (per-channel W8 + per-token dynamic A8) for Jetson/NPU TRT preview",
        vision=_FAKE_W8A8,
        vlm=_FAKE_W8A8,
        action_expert=_FAKE_W8A8,
    ),
    "smooth_w8a8_all": QuantizationPlan(
        name="smooth_w8a8_all",
        description="SmoothQuant-style outlier-migrated W8A8 (alpha=0.5 per-channel smoothing + dynamic A8)",
        vision=_SMOOTH_W8A8,
        vlm=_SMOOTH_W8A8,
        action_expert=_SMOOTH_W8A8,
    ),
    "fake_w4a8_all": QuantizationPlan(
        name="fake_w4a8_all",
        description="Simulated W4A8 (g128 W4 + per-token dynamic A8) aggressive edge quantization",
        vision=_FAKE_W4A8,
        vlm=_FAKE_W4A8,
        action_expert=_FAKE_W4A8,
    ),
    "fake_w4a16_all": QuantizationPlan(
        name="fake_w4a16_all",
        description="Simulated W4A16 (g128 W4 + FP16 activations)",
        vision=_FAKE_W4A16,
        vlm=_FAKE_W4A16,
        action_expert=_FAKE_W4A16,
    ),
}
