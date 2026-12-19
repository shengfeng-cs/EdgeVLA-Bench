"""Focused Pi0.5 (3.5B) quantization, visual perturbation, and Orin edge-latency ablation suite.

Runs 8 closed-loop MuJoCo/LIBERO conditions on RTX 4060 8GB:
  Axis A — Quantization precision ablation (clean, 0 ms lag):
    1. int8_wo_all           (all 458 linears INT8, ~4.5 GB VRAM)
    2. mixed_vit16_vlm4_act8 (QVLA mixed: ViT BF16 + VLM INT4 + Action INT8, ~4.1 GB VRAM)
    3. int4_wo_all           (uniform INT4 across Vision + VLM + Action, ~3.5 GB VRAM)
  Axis B — Visual perturbation robustness (medium lighting/noise/blur/JPEG):
    4. mixed_vit16_vlm4_act8 + pert=medium (ViT BF16 protected)
    5. int4_wo_all           + pert=medium (ViT quantized to INT4)
  Axis C — Jetson AGX Orin 64GB 1.5x Roofline latency + p99 tail jitter (~255 ms mean / ~328 ms p99):
    6. mixed_vit16_vlm4_act8 + Orin 1.5x lag + sync
    7. mixed_vit16_vlm4_act8 + Orin 1.5x lag + async_naive
    8. mixed_vit16_vlm4_act8 + Orin 1.5x lag + async_rtc (blend_steps=2)

Optionally merges SmolVLA-450M and Pi0.5-3.5B results into one unified HTML report.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import edgevla_bench  # noqa: F401  # Redirect runtime caches into project .cache/ before importing torch/HF

from edgevla_bench.profiler import PRESET_PRECISIONS, analyze_roofline, load_hardware_profiles, load_model_profiles
from edgevla_bench.report import build_html_report
from edgevla_bench.sim.latency_injector import LatencyModelConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pi0.5 (3.5B) quantization & edge-latency ablation on MuJoCo LIBERO.")
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=260)
    parser.add_argument("--edge-target", type=str, default="jetson_agx_orin_64g")
    parser.add_argument("--safety-scale", type=float, default=1.5)
    parser.add_argument("--out-dir", type=str, default="results/pi05_ablation")
    parser.add_argument("--smolvla-dir", type=str, default="results/full_run")
    parser.add_argument("--combined-html", type=str, default="results/combined_report.html")
    parser.add_argument("--only-quant", type=str, default=None, help="Internal: run only one quant_plan in an isolated process")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = out_dir / "rollouts"
    results_json = out_dir / "sim_results.json"

    models = load_model_profiles()
    hws = load_hardware_profiles()
    orin_rf = analyze_roofline(models["pi05_libero"], hws[args.edge_target], PRESET_PRECISIONS["int4_wo"])
    orin_lag_cfg = LatencyModelConfig.from_roofline(
        orin_rf,
        safety_scale=args.safety_scale,
        spike_prob=0.05,
        spike_multiplier=1.5,
    )

    all_conditions = [
        # (quant_plan, latency_cfg, scheduler_mode, horizon, blend_steps, perturbation)
        ("int8_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, 0, "none"),
        ("mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 10, 0, "none"),
        ("mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 10, 0, "medium"),
        ("mixed_vit16_vlm4_act8", orin_lag_cfg, "sync", 10, 0, "none"),
        ("mixed_vit16_vlm4_act8", orin_lag_cfg, "async_naive", 10, 0, "none"),
        ("mixed_vit16_vlm4_act8", orin_lag_cfg, "async_rtc", 10, 2, "none"),
        ("int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, 0, "none"),
        ("int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, 0, "medium"),
    ]

    def _cond_key(qplan: str, lat_name: str, smode: str, pert: str) -> tuple[str, str, str, str]:
        return (qplan, lat_name, smode, pert)

    def _load_existing() -> list[dict]:
        if results_json.is_file():
            return json.loads(results_json.read_text(encoding="utf-8"))
        return []

    # Parent coordinator: run each distinct quant_plan in an isolated subprocess so Windows
    # releases virtual memory commit cleanly between 3.5B model loads.
    if args.only_quant is None:
        print(
            f"Derived Pi0.5 edge latency model ({args.edge_target} x{args.safety_scale}): "
            f"gpu={orin_lag_cfg.mean_ms:.1f}ms + cpu={orin_lag_cfg.cpu_preprocess_ms:.1f}ms "
            f"(total mean={orin_lag_cfg.mean_ms + orin_lag_cfg.cpu_preprocess_ms:.1f}ms, cv={orin_lag_cfg.jitter_cv:.3f})",
            flush=True,
        )
        unique_qplans = list(dict.fromkeys(c[0] for c in all_conditions))
        for qplan in unique_qplans:
            existing = _load_existing()
            done_keys = {
                _cond_key(r["summary"]["quant_plan"], r["summary"]["latency_profile"], r["summary"]["scheduler_mode"], r["summary"]["perturbation"])
                for r in existing
            }
            needed = [c for c in all_conditions if c[0] == qplan and _cond_key(c[0], c[1].name, c[2], c[5]) not in done_keys]
            if not needed:
                print(f"[SKIP] All conditions for '{qplan}' already completed.", flush=True)
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--suite", args.suite,
                "--task-ids", *[str(t) for t in args.task_ids],
                "--episodes", str(args.episodes),
                "--max-steps", str(args.max_steps),
                "--edge-target", args.edge_target,
                "--safety-scale", str(args.safety_scale),
                "--out-dir", str(out_dir),
                "--smolvla-dir", args.smolvla_dir,
                "--combined-html", args.combined_html,
                "--seed", str(args.seed),
                "--only-quant", qplan,
            ]
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc

        sim_results = _load_existing()
        # Preserve canonical condition ordering in final JSON & report
        order_map = {_cond_key(c[0], c[1].name, c[2], c[5]): i for i, c in enumerate(all_conditions)}
        sim_results.sort(
            key=lambda r: order_map.get(
                _cond_key(r["summary"]["quant_plan"], r["summary"]["latency_profile"], r["summary"]["scheduler_mode"], r["summary"]["perturbation"]),
                999,
            )
        )
        results_json.write_text(json.dumps(sim_results, indent=2, ensure_ascii=False), encoding="utf-8")

        smol_dir = Path(args.smolvla_dir)
        roofline_path = smol_dir / "roofline.json"
        quant_path = smol_dir / "quant_audit.json"
        smol_sim_path = smol_dir / "sim_results.json"

        roofline_data = json.loads(roofline_path.read_text(encoding="utf-8")) if roofline_path.is_file() else None
        quant_data = json.loads(quant_path.read_text(encoding="utf-8")) if quant_path.is_file() else None
        smol_sim = json.loads(smol_sim_path.read_text(encoding="utf-8")) if smol_sim_path.is_file() else []

        pi05_html = build_html_report(
            output_path=out_dir / "report.html",
            roofline_data=roofline_data,
            quant_data=None,
            sim_data=sim_results,
            title="EdgeVLA-Bench · Pi0.5 (3.5B) Quantization & Edge-Latency Ablation Report",
        )
        print(f"\nGenerated Pi0.5 ablation report -> {pi05_html}", flush=True)

        combined_html = build_html_report(
            output_path=Path(args.combined_html),
            roofline_data=roofline_data,
            quant_data=quant_data,
            sim_data=list(smol_sim) + sim_results,
            title="EdgeVLA-Bench · SmolVLA (450M) vs Pi0.5 (3.5B) Unified Edge Evaluation Report",
        )
        print(f"Generated Unified Cross-Model report -> {combined_html}", flush=True)
        return 0

    # Child worker: run only conditions for `args.only_quant`
    sim_results = _load_existing()
    done_keys = {
        _cond_key(r["summary"]["quant_plan"], r["summary"]["latency_profile"], r["summary"]["scheduler_mode"], r["summary"]["perturbation"])
        for r in sim_results
    }
    target_conditions = [
        (i + 1, c)
        for i, c in enumerate(all_conditions)
        if c[0] == args.only_quant and _cond_key(c[0], c[1].name, c[2], c[5]) not in done_keys
    ]
    if not target_conditions:
        return 0

    import torch
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla
    from edgevla_bench.sim.runner import run_closed_loop_condition
    from edgevla_bench.sim.scheduler import SchedulerConfig

    print(f"\n[Worker Load] Loading Pi0.5 pre-quantized checkpoint '{args.only_quant}' onto RTX 4060...", flush=True)
    bundle = load_lerobot_vla(model_key_or_repo="pi05_libero", quant_plan_name=args.only_quant)

    for global_idx, (qplan, lcfg, smode, horizon, blend, pert) in target_conditions:
        res = run_closed_loop_condition(
            bundle=bundle,
            suite_name=args.suite,
            task_ids=args.task_ids,
            episodes_per_task=args.episodes,
            latency_config=lcfg,
            scheduler_config=SchedulerConfig(mode=smode, execution_horizon=horizon, blend_steps=blend),
            perturbation_name=pert,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=gif_dir,
        )
        sim_results.append(res)
        s = res["summary"]
        print(
            f"  [{global_idx}/{len(all_conditions)}] {qplan:<22} | {lcfg.name:<36} | {smode:<11} | pert={pert:<6} "
            f"=> SR={s['success_rate']*100:5.1f}% ({s['success_count']}/{s['episodes_total']}) | "
            f"steps={s['mean_steps_all']:5.1f} | jerk={s['mean_jerk']:.4f} | "
            f"stalls={s['mean_stall_steps']:4.1f} | GPU={s['mean_gpu_latency_ms']:5.0f}ms | VRAM={s['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        results_json.write_text(json.dumps(sim_results, indent=2, ensure_ascii=False), encoding="utf-8")

    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
