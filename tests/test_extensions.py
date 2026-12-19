"""Unit tests for EdgeVLA-Bench extensions: recommender, comparison media, and interactive dashboard."""

from pathlib import Path
from PIL import Image

from edgevla_bench.profiler.recommender import recommend_edge_deployment
from edgevla_bench.report.comparison_media import ComparisonPanel, compose_side_by_side_gif
from edgevla_bench.report.html_report import build_html_report


def test_edge_recommender_filters_budget_and_warns_on_cpu_share():
    res = recommend_edge_deployment(
        model_key="act_aloha",
        target_hz=50.0,
        budget_usd=800.0,
        perturbation="medium",
    )
    recs = res["recommendations"]
    assert len(recs) >= 2
    assert all(r["est_price_usd"] <= 800.0 for r in recs)
    assert all(r["fits_in_memory"] for r in recs)
    # 50Hz ACT on ARM SoCs should flag high ARM CPU preprocessing share
    assert any("ARM CPU" in w for w in recs[0]["warnings"])


def test_edge_recommender_prefers_mixed_over_uniform_int4_under_heavy_perturb():
    res = recommend_edge_deployment(
        model_key="pi05_libero",
        target_hz=20.0,
        perturbation="heavy",
    )
    recs = res["recommendations"]
    assert len(recs) >= 3
    # Top non-FP4 chip should prefer mixed_vit16_vlm4_act8 or int8_wo over uniform int4_wo
    top_s600 = next(r for r in recs if r["hardware_key"] == "d_robotics_s600")
    assert top_s600["precision_key"] != "int4_wo"


def test_compose_side_by_side_gif_and_filmstrip(tmp_path: Path):
    g1 = tmp_path / "a.gif"
    g2 = tmp_path / "b.gif"
    frames1 = [Image.new("RGB", (64, 64), (200, 40, 40)) for _ in range(5)]
    frames2 = [Image.new("RGB", (64, 64), (40, 180, 60)) for _ in range(8)]
    frames1[0].save(g1, save_all=True, append_images=frames1[1:], duration=80, loop=0)
    frames2[0].save(g2, save_all=True, append_images=frames2[1:], duration=80, loop=0)

    out_gif = tmp_path / "side.gif"
    out_png = tmp_path / "strip.png"
    compose_side_by_side_gif(
        panels=[
            ComparisonPanel(g1, "Baseline", "Stalls 40", "FAIL", badge_ok=False),
            ComparisonPanel(g2, "Async RTC", "Stalls 4", "SUCCESS", badge_ok=True),
        ],
        output_gif=out_gif,
        banner_title="Unit Test Comparison",
        panel_size=(120, 90),
        save_filmstrip_png=out_png,
    )
    assert out_gif.is_file() and out_gif.stat().st_size > 100
    assert out_png.is_file() and out_png.stat().st_size > 100


def test_interactive_html_report_renders_tabs_and_js(tmp_path: Path):
    rec = recommend_edge_deployment(model_key="smolvla_libero", target_hz=20.0, budget_usd=800.0)
    out = build_html_report(
        output_path=tmp_path / "dash.html",
        recommendations_data=[rec],
        denoising_data=[
            {
                "model_key": "pi05_libero",
                "quant_plan": "mixed_vit16_vlm4_act8",
                "denoising_steps": 5,
                "episodes_total": 10,
                "success_count": 10,
                "success_rate": 1.0,
                "mean_steps_all": 230.0,
                "mean_jerk": 0.06,
                "mean_gpu_latency_ms": 500.0,
                "pred_agx_orin_ms": 110.0,
                "pred_thor_t4000_ms": 28.0,
                "gpu_speedup_vs_k10": 1.4,
                "orin_speedup_vs_k10": 1.4,
            }
        ],
    )
    txt = out.read_text(encoding="utf-8")
    assert "switchTab" in txt
    assert "filterTable" in txt
    assert "Edge Chip Recommender" in txt
    assert "Denoising Steps" in txt
