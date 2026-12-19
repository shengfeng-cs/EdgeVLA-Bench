"""Command-line interface for EdgeVLA-Bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from edgevla_bench.profiler import (
    PRESET_PRECISIONS,
    analyze_roofline,
    load_hardware_profiles,
    load_model_profiles,
)
from edgevla_bench.report import build_report_from_files


def _cmd_roofline(args: argparse.Namespace) -> int:
    models = load_model_profiles()
    hardwares = load_hardware_profiles()

    sel_models = args.models if args.models else list(models.keys())
    sel_hws = args.hardwares if args.hardwares else list(hardwares.keys())
    sel_precs = args.precisions if args.precisions else ["bf16", "int8_wo", "int4_wo", "mixed_vit16_vlm4_act8"]

    rows = []
    print(f"{'Model':<16} {'Hardware':<26} {'Prec':<21} {'Mean(ms)':>9} {'p99(ms)':>9} {'CPU%':>6} {'Mem(GB)':>13} {'Verdict'}")
    print("-" * 128)
    for mkey in sel_models:
        m = models[mkey]
        for hkey in sel_hws:
            hw = hardwares[hkey]
            for pkey in sel_precs:
                res = analyze_roofline(
                    m,
                    hw,
                    PRESET_PRECISIONS[pkey],
                    denoising_steps_override=args.denoising_steps,
                )
                rows.append(res.to_dict())
                mem_str = f"{res.total_memory_gb:.2f}/{res.usable_memory_gb:.2f}"
                print(
                    f"{mkey:<16} {hkey:<26} {pkey:<21} {res.mean_total_ms:9.1f} {res.p99_total_ms:9.1f} "
                    f"{res.cpu_share_pct:5.1f}% {mem_str:>13} {res.deployment_verdict}"
                )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved Roofline matrix ({len(rows)} entries) -> {out_path}")
    return 0


def _cmd_list_tasks(args: argparse.Namespace) -> int:
    from edgevla_bench.sim.libero_compat import list_libero_tasks

    tasks = list_libero_tasks(args.suite)
    print(f"LIBERO suite '{args.suite}' ({len(tasks)} tasks):")
    for t in tasks:
        print(f"  [{t['task_id']:02d}] {t['language']}  ({t['name']})")
    return 0


def _cmd_quant_audit(args: argparse.Namespace) -> int:
    import torch

    from edgevla_bench.quant.sensitivity import run_sensitivity_audit
    from edgevla_bench.sim.libero_compat import LiberoTaskEnv
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla

    # Collect real MuJoCo LIBERO probe observations so sensitivity reflects real visual/state distributions
    env = LiberoTaskEnv(suite_name=args.suite, task_id=args.task_id)
    samples = []
    try:
        for ep in range(args.num_samples):
            obs = env.reset(episode_idx=ep, seed=args.seed + ep)
            samples.append(obs)
    finally:
        env.close()

    def _model_factory():
        bundle = load_lerobot_vla(
            model_key_or_repo=args.model,
            quant_plan_name="bf16",
            policy_type=args.policy_type,
            vram_limit_gb=args.vram_limit_gb,
            denoising_steps=args.denoising_steps,
        )
        return bundle

    # Wrap bundle cleanly so apply_quantization operates on bundle.policy
    from edgevla_bench.quant.engine import apply_quantization
    from edgevla_bench.quant.schemes import PRESET_QUANT_PLANS
    from edgevla_bench.quant.sensitivity import QuantSensitivityResult, _time_inference_calls, compute_action_error_metrics
    import numpy as np

    plan_names = args.plans or [
        "bf16",
        "int8_wo_all",
        "int4_wo_all",
        "ablate_vision_int4",
        "ablate_vlm_int4",
        "ablate_action_int4",
        "mixed_vit16_vlm4_act8",
        "fake_w8a8_all",
        "fake_w4a8_all",
    ]
    if "bf16" not in plan_names:
        plan_names = ["bf16"] + list(plan_names)

    results: List[dict] = []
    ref_outputs = None
    print(f"{'Quant Plan':<24} {'Weight(MB)':>11} {'PeakVRAM':>10} {'Mean(ms)':>9} {'p99(ms)':>9} {'RMSE':>10} {'CosSim':>9}")
    print("-" * 92)
    for pname in plan_names:
        bundle = load_lerobot_vla(
            model_key_or_repo=args.model,
            quant_plan_name=pname,
            policy_type=args.policy_type,
            vram_limit_gb=args.vram_limit_gb,
            denoising_steps=args.denoising_steps,
        )
        outputs, latencies_ms, peak_vram_mb = _time_inference_calls(
            lambda o: bundle.predict_action_chunk(o, convert_for_libero=False),
            samples=samples,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
        )
        if pname == "bf16":
            ref_outputs = outputs
        assert ref_outputs is not None
        err = compute_action_error_metrics(ref_outputs, outputs)
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        res = QuantSensitivityResult(
            plan_name=pname,
            description=PRESET_QUANT_PLANS[pname].description,
            weight_mb_before=bundle.quant_report.before_mb,
            weight_mb_after=bundle.quant_report.after_mb,
            compression_ratio=bundle.quant_report.compression_ratio,
            peak_vram_mb=round(peak_vram_mb, 2),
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
        results.append(res.to_dict())
        print(
            f"{pname:<24} {res.weight_mb_after:10.1f} {res.peak_vram_mb:9.1f} "
            f"{res.mean_latency_ms:9.1f} {res.p99_latency_ms:9.1f} {res.action_rmse:10.5f} {res.cosine_similarity:9.5f}"
        )
        del bundle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved quantization sensitivity audit -> {out_path}")
    return 0


def _cmd_sim_bench(args: argparse.Namespace) -> int:
    import torch

    from edgevla_bench.sim.latency_injector import LatencyModelConfig
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla
    from edgevla_bench.sim.runner import run_aloha_closed_loop_condition, run_closed_loop_condition
    from edgevla_bench.sim.scheduler import SchedulerConfig

    is_aloha = args.env_type == "aloha"
    default_hz = 50.0 if is_aloha else 20.0
    ctrl_hz = float(args.control_hz) if args.control_hz is not None else default_hz

    # Resolve latency model: either fixed ms OR Roofline-derived target edge hardware!
    if args.edge_target:
        models = load_model_profiles()
        hardwares = load_hardware_profiles()
        mkey = args.model if args.model in models else ("act_aloha" if is_aloha else "smolvla_libero")
        prec_key = args.roofline_precision or ("int4_wo" if "4" in args.quant else "int8_wo" if "8" in args.quant else "bf16")
        analysis = analyze_roofline(models[mkey], hardwares[args.edge_target], PRESET_PRECISIONS[prec_key])
        lat_cfg = LatencyModelConfig.from_roofline(analysis, safety_scale=args.safety_scale)
    else:
        lat_cfg = LatencyModelConfig(
            name=f"fixed_{int(round(args.latency_ms))}ms_cv{args.jitter_cv:.2f}",
            mean_ms=float(args.latency_ms),
            cpu_preprocess_ms=float(args.cpu_preprocess_ms),
            jitter_cv=float(args.jitter_cv),
            spike_prob=float(args.spike_prob),
            control_freq_hz=ctrl_hz,
        )

    sched_cfg = SchedulerConfig(
        mode=args.scheduler,
        execution_horizon=args.horizon,
        blend_steps=args.blend_steps,
        hold_mode="repeat_last" if is_aloha else "zero_delta",
    )

    bundle = load_lerobot_vla(
        model_key_or_repo=args.model,
        quant_plan_name=args.quant,
        policy_type=args.policy_type,
        vram_limit_gb=args.vram_limit_gb,
        denoising_steps=args.denoising_steps,
    )

    if is_aloha:
        result = run_aloha_closed_loop_condition(
            bundle=bundle,
            task_name=args.aloha_task,
            episodes=args.episodes,
            latency_config=lat_cfg,
            scheduler_config=sched_cfg,
            perturbation_name=args.perturbation,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=Path(args.gif_dir) if args.gif_dir else None,
        )
    else:
        result = run_closed_loop_condition(
            bundle=bundle,
            suite_name=args.suite,
            task_ids=args.task_ids,
            episodes_per_task=args.episodes,
            latency_config=lat_cfg,
            scheduler_config=sched_cfg,
            perturbation_name=args.perturbation,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=Path(args.gif_dir) if args.gif_dir else None,
        )

    s = result["summary"]
    print("\n=== Closed-Loop MuJoCo / LIBERO Summary ===")
    print(f"Model / Quant   : {s['model_repo']} [{s['quant_plan']}] ({s['weight_mb']} MB, {s['compression_ratio']}x)")
    print(f"Suite / Tasks   : {s['suite_name']} tasks={s['task_ids']} ({s['episodes_total']} eps)")
    print(f"Edge Condition  : latency={s['latency_profile']} | scheduler={s['scheduler_mode']} (H={s['execution_horizon']}) | perturb={s['perturbation']}")
    print(f"Success Rate    : {s['success_rate']*100:.1f}% ({s['success_count']}/{s['episodes_total']})")
    print(f"Steps / Jerk    : mean_steps={s['mean_steps_all']} | jerk={s['mean_jerk']} | stalls={s['mean_stall_steps']} (underruns={s['total_underruns']})")
    print(f"Timing / VRAM   : eff_hz={s['mean_effective_hz']} Hz | real_gpu={s['mean_gpu_latency_ms']}/{s['p99_gpu_latency_ms']} ms | peak_vram={s['peak_vram_mb']} MB")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved closed-loop results -> {out_path}")

    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from edgevla_bench.profiler.calibrator import calibrate_policy_on_local_gpu, summarize_calibration

    pairs = []
    for item in args.targets:
        if ":" in item:
            mk, qp = item.split(":", 1)
        else:
            mk, qp = item, "bf16"
        pairs.append((mk, qp))

    entries = []
    print(f"{'Model':<19} {'Quant':<22} {'Meas Tot':>9} {'Pred Tot':>9} {'EagerX':>7} {'Meas VRAM':>10} {'Pred Mem':>9} {'VRAM Err':>9}")
    print("-" * 105)
    for mk, qp in pairs:
        e = calibrate_policy_on_local_gpu(
            model_key=mk,
            quant_plan=qp,
            hardware_key=args.hardware,
            warmup=args.warmup,
            iters=args.iters,
        )
        entries.append(e)
        print(
            f"{e.model_key:<19} {e.quant_plan:<22} {e.meas_total_mean_ms:7.1f}ms {e.pred_total_mean_ms:7.1f}ms "
            f"{e.eager_overhead_ratio:6.2f}x {e.meas_peak_vram_gb:8.3f}GB {e.pred_total_memory_gb:7.3f}GB {e.vram_abs_pct_err:7.1f}%"
        )

    payload = summarize_calibration(entries)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved Roofline Sim-to-Real calibration -> {out_path}")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    from edgevla_bench.profiler.recommender import recommend_edge_deployment

    res = recommend_edge_deployment(
        model_key=args.model,
        target_hz=args.freq,
        budget_usd=args.budget_usd,
        max_tdp_w=args.max_tdp,
        perturbation=args.perturbation,
        denoising_steps=args.denoising_steps,
        safety_scale=args.safety_scale,
        include_pc_gpu=args.include_pc,
        top_k=args.top_k,
    )
    q = res["query"]
    budget_s = "Any" if q["budget_usd"] is None else f"${q['budget_usd']:.0f}"
    print(
        f"\n=== EdgeVLA-Bench Hardware & Deployment Recommender ===\n"
        f"Model: {q['model_name']} | Target: {q['target_hz']:.0f}Hz | K={q['denoising_steps']} | "
        f"Perturb: {q['perturbation']} | Budget: {budget_s} | Safety: {q['safety_scale']:.2f}x\n"
    )
    print(f"{'#':<3} {'Chip':<32} {'Price':>7} {'TDP':>5} {'Precision':<21} {'p99*SF':>8} {'Mem(GB)':>12} {'Scheduler':<16} {'Score':>6} {'Verdict'}")
    print("-" * 136)
    for r in res["recommendations"]:
        mem_s = f"{r['total_memory_gb']:.2f}/{r['usable_memory_gb']:.2f}"
        print(
            f"{r['rank']:<3} {r['hardware_name']:<32} ${r['est_price_usd']:>5.0f} {r['tdp_watts']:>4.0f}W "
            f"{r['precision_key']:<21} {r['effective_p99_with_safety_ms']:>6.1f}ms {mem_s:>12} "
            f"{r['recommended_scheduler']:<16} {r['score']:>5.1f} {r['verdict']}"
        )
        for w in r["warnings"]:
            print(f"      [!] {w}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved recommendation JSON -> {out_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    out_path = build_report_from_files(
        output_html=Path(args.out),
        roofline_json=Path(args.roofline) if args.roofline else None,
        quant_json=Path(args.quant) if args.quant else None,
        sim_jsons=[Path(p) for p in (args.sim or [])],
        calibration_json=Path(args.calibration) if args.calibration else None,
        pi05_quant_json=Path(args.pi05_quant) if args.pi05_quant else None,
        denoising_json=Path(args.denoising) if args.denoising else None,
        demos_json=Path(args.demos) if args.demos else None,
    )
    print(f"Generated interactive offline HTML report -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgevla",
        description="EdgeVLA-Bench: PC-side edge hardware modeling, quantization audit, and MuJoCo closed-loop evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. roofline
    p_rf = sub.add_parser("roofline", help="Run VLA-Perf analytical Roofline matrix across edge chips & precisions")
    p_rf.add_argument("--models", nargs="*", help="Model keys from configs/model_profiles.yaml")
    p_rf.add_argument("--hardwares", nargs="*", help="Hardware keys from configs/hardware_profiles.yaml")
    p_rf.add_argument("--precisions", nargs="*", help="Precision keys (bf16, fp8, int8_wo, int4_wo, fp4, mixed_vit16_vlm4_act8)")
    p_rf.add_argument("--denoising-steps", type=int, default=None)
    p_rf.add_argument("--out", type=str, default=None, help="Output JSON path")
    p_rf.set_defaults(func=_cmd_roofline)

    # 2. list-tasks
    p_lt = sub.add_parser("list-tasks", help="List tasks in a LIBERO MuJoCo suite")
    p_lt.add_argument("--suite", type=str, default="libero_spatial")
    p_lt.set_defaults(func=_cmd_list_tasks)

    # 3. quant-audit
    p_qa = sub.add_parser("quant-audit", help="Run QVLA-style per-module quantization sensitivity & VRAM/latency audit")
    p_qa.add_argument("--model", type=str, default="smolvla_libero")
    p_qa.add_argument("--policy-type", type=str, default=None)
    p_qa.add_argument("--suite", type=str, default="libero_spatial")
    p_qa.add_argument("--task-id", type=int, default=0)
    p_qa.add_argument("--num-samples", type=int, default=4)
    p_qa.add_argument("--plans", nargs="*", default=None)
    p_qa.add_argument("--warmup", type=int, default=2)
    p_qa.add_argument("--repeats", type=int, default=2)
    p_qa.add_argument("--vram-limit-gb", type=float, default=None)
    p_qa.add_argument("--denoising-steps", type=int, default=None)
    p_qa.add_argument("--seed", type=int, default=42)
    p_qa.add_argument("--out", type=str, default=None)
    p_qa.set_defaults(func=_cmd_quant_audit)

    # 4. sim-bench
    p_sb = sub.add_parser("sim-bench", help="Run closed-loop MuJoCo (LIBERO or ALOHA) edge stress test")
    p_sb.add_argument("--env-type", choices=["libero", "aloha"], default="libero")
    p_sb.add_argument("--aloha-task", choices=["transfer_cube", "insertion"], default="transfer_cube")
    p_sb.add_argument("--model", type=str, default="smolvla_libero")
    p_sb.add_argument("--policy-type", type=str, default=None)
    p_sb.add_argument("--quant", type=str, default="bf16")
    p_sb.add_argument("--suite", type=str, default="libero_spatial")
    p_sb.add_argument("--task-ids", nargs="+", type=int, default=[0])
    p_sb.add_argument("--episodes", type=int, default=3)
    p_sb.add_argument("--scheduler", choices=["sync", "async_naive", "async_rtc"], default="sync")
    p_sb.add_argument("--horizon", type=int, default=10)
    p_sb.add_argument("--blend-steps", type=int, default=4)
    p_sb.add_argument("--perturbation", choices=["none", "light", "medium", "heavy"], default="none")
    p_sb.add_argument("--latency-ms", type=float, default=0.0)
    p_sb.add_argument("--cpu-preprocess-ms", type=float, default=0.0)
    p_sb.add_argument("--jitter-cv", type=float, default=0.0)
    p_sb.add_argument("--spike-prob", type=float, default=0.0)
    p_sb.add_argument("--control-hz", type=float, default=None)
    p_sb.add_argument("--edge-target", type=str, default=None, help="Derive latency+jitter from Roofline hardware profile")
    p_sb.add_argument("--roofline-precision", type=str, default=None)
    p_sb.add_argument("--safety-scale", type=float, default=1.0)
    p_sb.add_argument("--vram-limit-gb", type=float, default=None)
    p_sb.add_argument("--denoising-steps", type=int, default=None)
    p_sb.add_argument("--max-steps", type=int, default=None)
    p_sb.add_argument("--seed", type=int, default=42)
    p_sb.add_argument("--gif-dir", type=str, default=None)
    p_sb.add_argument("--out", type=str, default=None)
    p_sb.set_defaults(func=_cmd_sim_bench)

    # 5. calibrate
    p_cal = sub.add_parser("calibrate", help="Calibrate analytical Roofline model against local RTX GPU stage timings & VRAM")
    p_cal.add_argument(
        "--targets",
        nargs="+",
        default=["act_aloha_transfer:bf16", "smolvla_libero:bf16", "smolvla_libero:mixed_vit16_vlm4_act8"],
        help="List of model_key:quant_plan targets to benchmark on local CUDA GPU",
    )
    p_cal.add_argument("--hardware", type=str, default="rtx_4060_laptop_8g")
    p_cal.add_argument("--warmup", type=int, default=3)
    p_cal.add_argument("--iters", type=int, default=12)
    p_cal.add_argument("--out", type=str, default="results/calibration/roofline_calibration.json")
    p_cal.set_defaults(func=_cmd_calibrate)

    # 6. recommend
    p_rec = sub.add_parser("recommend", help="Recommend optimal edge chip, quantization plan, and scheduler for a VLA target")
    p_rec.add_argument("--model", type=str, default="pi05_libero")
    p_rec.add_argument("--freq", type=float, default=None, help="Target control frequency (Hz)")
    p_rec.add_argument("--budget-usd", type=float, default=None, help="Maximum hardware budget (USD)")
    p_rec.add_argument("--max-tdp", type=float, default=None, help="Maximum TDP power budget (Watts)")
    p_rec.add_argument("--perturbation", choices=["none", "light", "medium", "heavy"], default="medium")
    p_rec.add_argument("--denoising-steps", type=int, default=None)
    p_rec.add_argument("--safety-scale", type=float, default=1.25)
    p_rec.add_argument("--include-pc", action="store_true", help="Include desktop/laptop RTX 4060 in rankings")
    p_rec.add_argument("--top-k", type=int, default=6)
    p_rec.add_argument("--out", type=str, default=None)
    p_rec.set_defaults(func=_cmd_recommend)

    # 7. report
    p_rp = sub.add_parser("report", help="Generate offline HTML benchmark report from JSON outputs")
    p_rp.add_argument("--roofline", type=str, default=None)
    p_rp.add_argument("--quant", type=str, default=None)
    p_rp.add_argument("--pi05-quant", type=str, default=None)
    p_rp.add_argument("--calibration", type=str, default=None)
    p_rp.add_argument("--denoising", type=str, default=None)
    p_rp.add_argument("--demos", type=str, default=None)
    p_rp.add_argument("--sim", nargs="*", default=None)
    p_rp.add_argument("--out", type=str, default="results/report.html")
    p_rp.set_defaults(func=_cmd_report)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
