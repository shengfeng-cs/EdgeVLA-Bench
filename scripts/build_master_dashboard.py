"""Assemble the complete interactive offline EdgeVLA-Bench Master HTML Dashboard.

Combines all experiment pillars:
  - 160-row Roofline Matrix (`results/roofline_all.json`)
  - 8-config RTX 4060 CUDA-Event Sim-to-Real Calibration (`results/calibration/roofline_calibration.json`)
  - 10-plan SmolVLA-450M + 8-plan Pi0.5-3.5B QVLA Sensitivity Audits
  - 10-row Flow-Matching Denoising Steps (K=10->1) Pareto Ablation
  - 49-condition Cross-Embodiment MuJoCo Closed-Loop Matrix (444 total physical rollouts)
  - 5 Synchronized Side-by-Side Comparison GIF Demos
  - 4 Edge Chip Deployment Recommendations (Pi0.5 K=10/K=3, SmolVLA K=3, ACT-52M 50Hz)
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil

import edgevla_bench  # noqa: F401
from edgevla_bench.profiler.recommender import recommend_edge_deployment
from edgevla_bench.report.html_report import build_report_from_files


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    recs = [
        recommend_edge_deployment("pi05_libero", target_hz=20.0, denoising_steps=3, perturbation="heavy"),
        recommend_edge_deployment("pi05_libero", target_hz=20.0, denoising_steps=10, perturbation="heavy"),
        recommend_edge_deployment("smolvla_libero", target_hz=20.0, denoising_steps=3, budget_usd=800.0, perturbation="medium"),
        recommend_edge_deployment("act_aloha", target_hz=50.0, budget_usd=800.0, perturbation="medium"),
    ]

    out_html = ROOT / "results" / "master_report.html"
    build_report_from_files(
        output_html=out_html,
        roofline_json=ROOT / "results" / "roofline_all.json",
        calibration_json=ROOT / "results" / "calibration" / "roofline_calibration.json",
        quant_json=ROOT / "results" / "full_run" / "quant_audit.json",
        pi05_quant_json=ROOT / "results" / "pi05_sensitivity" / "pi05_quant_audit.json",
        denoising_json=ROOT / "results" / "denoising_ablation" / "denoising_results.json",
        demos_json=ROOT / "results" / "demos" / "demos_manifest.json",
        sim_jsons=[
            ROOT / "results" / "full_run" / "sim_results.json",
            ROOT / "results" / "pi05_ablation" / "sim_results.json",
            ROOT / "results" / "libero10_stress" / "sim_results.json",
            ROOT / "results" / "aloha_bench" / "sim_results.json",
        ],
        recommendations_data=recs,
        cloud_backends_json=ROOT / "results" / "rtx4090d_backends" / "backend_benchmark.json",
        cloud_large_scale_json=ROOT / "results" / "rtx4090d_large_scale" / "large_scale_sim_results.json",
        openvla_latency_json=ROOT / "results" / "rtx4090d_openvla" / "openvla_latency_bench.json",
        openvla_sim_json=ROOT / "results" / "rtx4090d_openvla" / "openvla_sim_results.json",
        title="EdgeVLA-Bench · Cross-Embodiment Master Dashboard (RTX 4060 + RTX 4090D · 1,500+ Rollouts · 4 VLA Paradigms)",
    )

    text = out_html.read_text(encoding="utf-8")
    imgs = re.findall(r"src='([^']+)'", text)
    broken = [p for p in imgs if not (out_html.parent / p).is_file()]
    print(
        f"Master Dashboard built -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB) | "
        f"embedded visuals={len(imgs)} | broken links={len(broken)}"
    )
    print(
        f"WORKSPACE FREE DISK: {shutil.disk_usage(ROOT).free / 1073741824:.2f} GB"
    )
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
