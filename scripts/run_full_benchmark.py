"""One-command end-to-end experiment runner for EdgeVLA-Bench.

Runs all 3 pillars and builds a single interactive offline HTML report:
  1. Roofline hardware prediction matrix (SmolVLA, Pi0.5, OpenVLA across RTX 4060 / Orin / Thor / S600)
  2. Per-module quantization sensitivity audit on real MuJoCo/LIBERO frames
  3. Closed-loop MuJoCo/LIBERO edge stress-test matrix:
     - Quantization accuracy drop (BF16 vs INT8 vs INT4 vs Mixed Precision)
     - Edge latency injection & Sync vs Async Naive vs Async RTC comparison
     - Visual perturbation robustness (clean vs medium perturbation)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import edgevla_bench  # noqa: F401  # Redirect runtime caches into project .cache/ before importing torch/HF
import torch

from edgevla_bench.profiler import PRESET_PRECISIONS, analyze_roofline, load_hardware_profiles, load_model_profiles
from edgevla_bench.quant.schemes import PRESET_QUANT_PLANS
from edgevla_bench.quant.sensitivity import QuantSensitivityResult, _time_inference_calls, compute_action_error_metrics
from edgevla_bench.report import build_html_report
from edgevla_bench.sim.latency_injector import LatencyModelConfig
from edgevla_bench.sim.libero_compat import LiberoTaskEnv
from edgevla_bench.sim.policy_adapter import load_lerobot_vla
from edgevla_bench.sim.runner import run_closed_loop_condition
from edgevla_bench.sim.scheduler import SchedulerConfig

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Run complete 3-pillar EdgeVLA-Bench experiment suite.")
    parser.add_argument("--model", type=str, default="smolvla_libero")
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--edge-target", type=str, default="jetson_agx_orin_64g")
    parser.add_argument("--out-dir", type=str, default="results/full_run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = out_dir / "rollouts"

    # =========================================================================
    # Pillar 1: Roofline Hardware Prediction Matrix
    # =========================================================================
    print("\n[1/3] Running Roofline Edge Hardware Modeling...")
    models = load_model_profiles()
    hws = load_hardware_profiles()
    roofline_rows = []
    for mkey in ("smolvla_libero", "pi05_libero", "openvla_7b"):
        for hkey in (
            "rtx_4060_laptop_8g",
            "jetson_orin_nano_super_8g",
            "jetson_orin_nx_16g",
            "jetson_agx_orin_64g",
            "jetson_agx_thor_t4000",
            "jetson_agx_thor_t5000",
            "d_robotics_s600",
        ):
            for pkey in ("bf16", "int8_wo", "int4_wo", "mixed_vit16_vlm4_act8", "fp4"):
                res = analyze_roofline(models[mkey], hws[hkey], PRESET_PRECISIONS[pkey])
                roofline_rows.append(res.to_dict())
    (out_dir / "roofline.json").write_text(json.dumps(roofline_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  -> Wrote {len(roofline_rows)} Roofline predictions to {out_dir / 'roofline.json'}")

    # =========================================================================
    # Pillar 2: Per-Module Quantization Sensitivity Audit
    # =========================================================================
    print(f"\n[2/3] Running Per-Module Quantization Sensitivity Audit on {args.model}...")
    env = LiberoTaskEnv(suite_name=args.suite, task_id=args.task_ids[0])
    probe_samples = []
    try:
        for i in range(4):
            probe_samples.append(env.reset(episode_idx=i, seed=args.seed + i))
    finally:
        env.close()

    audit_plans = [
        "bf16",
        "int8_wo_all",
        "int4_wo_all",
        "bnb_nf4_all",
        "ablate_vision_int4",
        "ablate_vlm_int4",
        "ablate_action_int4",
        "mixed_vit16_vlm4_act8",
        "fake_w8a8_all",
        "fake_w4a8_all",
    ]
    quant_rows = []
    ref_outputs = None
    for pname in audit_plans:
        bundle = load_lerobot_vla(model_key_or_repo=args.model, quant_plan_name=pname)
        outputs, lats, peak_vram = _time_inference_calls(
            lambda o: bundle.predict_action_chunk(o, convert_for_libero=False),
            samples=probe_samples,
            warmup=2,
            repeats=2,
            seed=args.seed,
        )
        if pname == "bf16":
            ref_outputs = outputs
        assert ref_outputs is not None
        err = compute_action_error_metrics(ref_outputs, outputs)
        lat_arr = np.asarray(lats, dtype=np.float64)
        qres = QuantSensitivityResult(
            plan_name=pname,
            description=PRESET_QUANT_PLANS[pname].description,
            weight_mb_before=bundle.quant_report.before_mb,
            weight_mb_after=bundle.quant_report.after_mb,
            compression_ratio=bundle.quant_report.compression_ratio,
            peak_vram_mb=round(peak_vram, 2),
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
            quant_report=bundle.quant_report.to_dict(),
        )
        quant_rows.append(qres.to_dict())
        print(
            f"  {pname:<24} | {qres.weight_mb_after:6.1f} MB | VRAM={qres.peak_vram_mb:6.1f} MB | "
            f"GPU={qres.mean_latency_ms:5.1f} ms | RMSE={qres.action_rmse:.5f} | Cos={qres.cosine_similarity:.5f}"
        )
        del bundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    (out_dir / "quant_audit.json").write_text(json.dumps(quant_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # =========================================================================
    # Pillar 3: MuJoCo / LIBERO Closed-Loop Edge Stress-Test Matrix
    # =========================================================================
    print(f"\n[3/3] Running MuJoCo / LIBERO Closed-Loop Stress Tests ({args.suite}, tasks={args.task_ids})...")
    mkey = args.model if args.model in models else "smolvla_libero"
    edge_rf_int4 = analyze_roofline(models[mkey], hws[args.edge_target], PRESET_PRECISIONS["int4_wo"])
    edge_lat_cfg = LatencyModelConfig.from_roofline(edge_rf_int4, safety_scale=1.5)
    fixed_200ms_cfg = LatencyModelConfig(
        name="lag_200ms_p99jitter",
        mean_ms=175.0,
        cpu_preprocess_ms=25.0,
        jitter_cv=0.16,
        spike_prob=0.08,
        spike_multiplier=1.65,
        control_freq_hz=20.0,
    )

    conditions = [
        # Axis A: Quantization closed-loop accuracy vs VRAM footprint (clean, 0 ms lag)
        ("bf16", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("int8_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("bnb_nf4_all", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("fake_w4a8_all", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        # Axis B: Edge latency & p99 tail jitter — Sync vs Async Naive vs Async RTC
        ("mixed_vit16_vlm4_act8", edge_lat_cfg, "sync", 10, "none"),
        ("mixed_vit16_vlm4_act8", fixed_200ms_cfg, "sync", 10, "none"),
        ("mixed_vit16_vlm4_act8", fixed_200ms_cfg, "async_naive", 10, "none"),
        ("mixed_vit16_vlm4_act8", fixed_200ms_cfg, "async_rtc", 10, "none"),
        # Axis C: Visual perturbation robustness — clean ViT (BF16) vs quantized ViT (INT4)
        ("bf16", LatencyModelConfig.fixed(0.0), "sync", 10, "medium"),
        ("int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, "medium"),
        ("mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 10, "medium"),
    ]

    sim_results = []
    loaded_cache_key = None
    loaded_bundle = None
    for qplan, lcfg, smode, horizon, pert in conditions:
        if loaded_cache_key != qplan:
            if loaded_bundle is not None:
                del loaded_bundle
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            loaded_bundle = load_lerobot_vla(model_key_or_repo=args.model, quant_plan_name=qplan)
            loaded_cache_key = qplan
        assert loaded_bundle is not None

        res = run_closed_loop_condition(
            bundle=loaded_bundle,
            suite_name=args.suite,
            task_ids=args.task_ids,
            episodes_per_task=args.episodes,
            latency_config=lcfg,
            scheduler_config=SchedulerConfig(mode=smode, execution_horizon=horizon, blend_steps=4),
            perturbation_name=pert,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=gif_dir,
        )
        sim_results.append(res)
        s = res["summary"]
        print(
            f"  {qplan:<22} | {lcfg.name:<26} | {smode:<11} | pert={pert:<6} "
            f"=> SR={s['success_rate']*100:5.1f}% | steps={s['mean_steps_all']:5.1f} | "
            f"jerk={s['mean_jerk']:.4f} | stalls={s['mean_stall_steps']:4.1f} | VRAM={s['peak_vram_mb']:.0f}MB"
        )

    if loaded_bundle is not None:
        del loaded_bundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out_dir / "sim_results.json").write_text(json.dumps(sim_results, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = build_html_report(
        output_path=out_dir / "report.html",
        roofline_data=roofline_rows,
        quant_data=quant_rows,
        sim_data=sim_results,
        title=f"EdgeVLA-Bench Report · {args.model} on {args.suite}",
    )
    print(f"\nDone! Interactive report generated at: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
