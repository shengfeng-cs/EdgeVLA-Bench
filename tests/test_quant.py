"""Unit tests for Module 2: Per-module VLA quantization engine."""

import torch
import torch.nn as nn

from edgevla_bench.quant import (
    PRESET_QUANT_PLANS,
    FakeQuantLinear,
    PackedInt4Linear,
    PackedInt8Linear,
    apply_quantization,
    load_prequantized_weights,
    save_quantized_weights,
)


class _ToyVLA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.language_model = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 128))
        self.action_expert = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 7))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.vision_model(x)
        h = self.language_model(h)
        return self.action_expert(h)


def test_packed_int8_reduces_footprint_and_preserves_output():
    torch.manual_seed(0)
    model = _ToyVLA().to(torch.float32)
    x = torch.randn(4, 128)
    ref = model(x).detach()

    rep = apply_quantization(model, PRESET_QUANT_PLANS["int8_wo_all"], compute_dtype=torch.float32)
    assert rep.after_mb < rep.before_mb * 0.45
    assert isinstance(model.vision_model[0], PackedInt8Linear)
    assert model.vision_model[0].weight.dtype == torch.float32
    assert isinstance(model.language_model[0], PackedInt8Linear)
    assert isinstance(model.action_expert[0], PackedInt8Linear)

    out = model(x).detach()
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
    assert cos > 0.995


def test_mixed_precision_targets_only_selected_groups():
    torch.manual_seed(0)
    model = _ToyVLA().to(torch.float32)
    x = torch.randn(2, 128)
    _ = model(x)

    rep = apply_quantization(model, PRESET_QUANT_PLANS["mixed_vit16_vlm4_act8"], compute_dtype=torch.float32)
    assert rep.layers_quantized["vision"] == 0
    assert rep.layers_quantized["vlm"] == 2
    assert rep.layers_quantized["action_expert"] >= 1
    assert isinstance(model.vision_model[0], nn.Linear)
    assert isinstance(model.language_model[0], PackedInt4Linear)
    assert isinstance(model.action_expert[0], PackedInt8Linear)
    out = model(x)
    assert out.shape == (2, 7)


def test_fake_w8a8_runs_cleanly():
    torch.manual_seed(1)
    model = _ToyVLA().to(torch.float32)
    x = torch.randn(3, 128)
    ref = model(x).detach()
    apply_quantization(model, PRESET_QUANT_PLANS["fake_w8a8_all"], compute_dtype=torch.float32)
    assert isinstance(model.language_model[0], FakeQuantLinear)
    out = model(x).detach()
    assert torch.isfinite(out).all()
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
    assert cos > 0.98


def test_prequantized_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(7)
    plan = PRESET_QUANT_PLANS["mixed_vit16_vlm4_act8"]
    model = _ToyVLA().to(torch.float32)
    x = torch.randn(4, 128)

    report = apply_quantization(model, plan, compute_dtype=torch.float32)
    expected = model(x).detach()

    save_quantized_weights(model, plan, report, tmp_path)

    reloaded = _ToyVLA().to(torch.float32)
    rep2 = load_prequantized_weights(
        reloaded,
        plan,
        tmp_path,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
    )
    actual = reloaded(x).detach()
    assert torch.equal(expected, actual), "Reloaded pre-quantized weights must match bit-for-bit"
    assert rep2.plan_name == plan.name
    assert rep2.after_mb == report.after_mb


def test_prequantized_meta_mmap_roundtrip(tmp_path):
    torch.manual_seed(11)
    plan = PRESET_QUANT_PLANS["mixed_vit16_vlm4_act8"]
    model = _ToyVLA().to(torch.float32)
    x = torch.randn(4, 128)

    report = apply_quantization(model, plan, compute_dtype=torch.float32)
    expected = model(x).detach()
    save_quantized_weights(model, plan, report, tmp_path)

    with torch.device("meta"):
        meta_skeleton = _ToyVLA()
    rep2 = load_prequantized_weights(
        meta_skeleton,
        plan,
        tmp_path,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
    )
    assert not any(p.device.type == "meta" for p in meta_skeleton.parameters())
    assert not any(b.device.type == "meta" for b in meta_skeleton.buffers())
    actual = meta_skeleton(x).detach()
    assert torch.equal(expected, actual), "Meta+mmap reloaded weights must match bit-for-bit"
    assert rep2.plan_name == plan.name


def test_smooth_w8a8_calibrates_and_preserves_output():
    torch.manual_seed(13)
    model = _ToyVLA().to(torch.float32)
    # Inject strong channel outliers into input to exercise SmoothQuant outlier migration
    x = torch.randn(4, 128)
    x[:, 0] *= 25.0
    x[:, 17] *= 18.0
    ref = model(x).detach()

    rep = apply_quantization(model, PRESET_QUANT_PLANS["smooth_w8a8_all"], compute_dtype=torch.float32)
    assert rep.layers_quantized["vlm"] == 2
    out = model(x).detach()
    assert torch.isfinite(out).all()
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
    assert cos > 0.99
