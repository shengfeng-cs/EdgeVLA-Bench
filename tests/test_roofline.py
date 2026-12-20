"""Unit tests for Module 1: VLA-Perf Roofline Edge Hardware Profiler."""

from edgevla_bench.profiler import (
    PRESET_PRECISIONS,
    analyze_roofline,
    load_hardware_profiles,
    load_model_profiles,
)


def test_profiles_load():
    hws = load_hardware_profiles()
    models = load_model_profiles()
    assert "rtx_4060_laptop_8g" in hws
    assert "rtx_4090d_24g" in hws
    assert "jetson_agx_orin_64g" in hws
    assert "jetson_agx_thor_t5000" in hws
    assert "smolvla_libero" in models
    assert "pi05_libero" in models
    assert "openvla_7b" in models


def test_quantization_reduces_memory_and_latency_for_pi05():
    hws = load_hardware_profiles()
    models = load_model_profiles()
    pi05 = models["pi05_libero"]
    rtx4060 = hws["rtx_4060_laptop_8g"]
    orin_agx = hws["jetson_agx_orin_64g"]
    thor = hws["jetson_agx_thor_t5000"]

    bf16_4060 = analyze_roofline(pi05, rtx4060, PRESET_PRECISIONS["bf16"])
    int4_4060 = analyze_roofline(pi05, rtx4060, PRESET_PRECISIONS["int4_wo"])
    assert not bf16_4060.fits_in_memory, "Pi0.5 3.5B BF16 should exceed usable VRAM on RTX 4060 8GB"
    assert int4_4060.fits_in_memory, "Pi0.5 3.5B INT4 should fit comfortably on RTX 4060 8GB"
    assert int4_4060.weights_gb < bf16_4060.weights_gb * 0.35

    bf16_orin = analyze_roofline(pi05, orin_agx, PRESET_PRECISIONS["bf16"])
    int4_orin = analyze_roofline(pi05, orin_agx, PRESET_PRECISIONS["int4_wo"])
    assert int4_orin.mean_total_ms < bf16_orin.mean_total_ms
    assert int4_orin.cpu_share_pct > bf16_orin.cpu_share_pct, "VLA-HWBench: CPU preprocess share rises after GPU quant"

    fp4_thor = analyze_roofline(pi05, thor, PRESET_PRECISIONS["fp4"])
    assert fp4_thor.mean_total_ms < int4_orin.mean_total_ms
    assert fp4_thor.fits_in_memory


def test_p99_tail_exceeds_mean():
    hws = load_hardware_profiles()
    models = load_model_profiles()
    res = analyze_roofline(models["smolvla_libero"], hws["jetson_orin_nano_super_8g"], PRESET_PRECISIONS["int4_wo"])
    assert res.p99_total_ms > res.p95_total_ms > res.mean_total_ms
    assert res.fits_in_memory
