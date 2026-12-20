"""P0-2 High-Sample-Size (50 eps/cond LIBERO-Long + 30 eps/cond ALOHA) + Pi0.5 BF16 Closed-Loop Suite for RTX 4090D.

Upgrades statistical rigor with 95% Wilson confidence intervals across ALL 10 tasks of LIBERO-Long
(10 tasks x 5 episodes = 50 eps/condition), unlocks full BF16 closed-loop baselines for 3.5B Pi0.5,
tests native Ada FP8 + SmoothQuant W8A8 vs naive W4A8, and runs resumable isolated workers.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import edgevla_bench  # noqa: F401
from edgevla_bench.profiler import PRESET_PRECISIONS, analyze_roofline, load_hardware_profiles, load_model_profiles
from edgevla_bench.sim.latency_injector import LatencyModelConfig


def wilson_ci95(successes: int, total: int, z: float = 1.95996) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binary success rate."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def build_libero10_conditions(models, hws):
    smol_orin = LatencyModelConfig.from_roofline(
        analyze_roofline(models["smolvla_libero"], hws["jetson_orin_nano_super_8g"], PRESET_PRECISIONS["int4_wo"]),
        safety_scale=1.5,
        spike_prob=0.05,
        spike_multiplier=1.5,
    )
    pi05_orin = LatencyModelConfig.from_roofline(
        analyze_roofline(models["pi05_libero"], hws["jetson_agx_orin_64g"], PRESET_PRECISIONS["int4_wo"]),
        safety_scale=1.5,
        spike_prob=0.05,
        spike_multiplier=1.5,
    )
    # (tag, model_key, quant_plan, denoising_k, lat_cfg, sched_mode, horizon, pert, compile_mode)
    return [
        # --- Pi0.5-3.5B Full BF16 + Quantization + FP8 + Denoising K on ALL 10 LIBERO-Long tasks ---
        ("pi05_bf16_clean", "pi05_libero", "bf16", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "none", "reduce-overhead"),
        ("pi05_bf16_heavy", "pi05_libero", "bf16", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "heavy", "reduce-overhead"),
        ("pi05_fp8_clean", "pi05_libero", "torchao_fp8_all", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "none", "reduce-overhead"),
        ("pi05_fp8_heavy", "pi05_libero", "torchao_fp8_all", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "heavy", "reduce-overhead"),
        ("pi05_mixed_k10_clean", "pi05_libero", "mixed_vit16_vlm4_act8", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "none", None),
        ("pi05_mixed_k10_heavy", "pi05_libero", "mixed_vit16_vlm4_act8", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "heavy", None),
        ("pi05_mixed_k3_clean", "pi05_libero", "mixed_vit16_vlm4_act8", 3, LatencyModelConfig.fixed(0.0), "sync", 15, "none", None),
        ("pi05_mixed_k1_clean", "pi05_libero", "mixed_vit16_vlm4_act8", 1, LatencyModelConfig.fixed(0.0), "sync", 15, "none", None),
        ("pi05_mixed_orin_async", "pi05_libero", "mixed_vit16_vlm4_act8", 3, pi05_orin, "async_naive", 15, "none", None),
        ("pi05_int4_clean", "pi05_libero", "int4_wo_all", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "none", None),
        ("pi05_int4_heavy", "pi05_libero", "int4_wo_all", 10, LatencyModelConfig.fixed(0.0), "sync", 15, "heavy", None),
        # --- SmolVLA-450M Full 50-ep Matrix including SmoothQuant W8A8 vs Naive W4A8 vs Native FP8 ---
        ("smol_bf16_clean", "smolvla_libero", "bf16", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "none", "reduce-overhead"),
        ("smol_fp8_clean", "smolvla_libero", "torchao_fp8_all", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "none", "reduce-overhead"),
        ("smol_smooth_w8a8", "smolvla_libero", "smooth_w8a8_all", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "none", None),
        ("smol_fake_w4a8", "smolvla_libero", "fake_w4a8_all", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "none", None),
        ("smol_mixed_k10_clean", "smolvla_libero", "mixed_vit16_vlm4_act8", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "none", None),
        ("smol_mixed_k10_heavy", "smolvla_libero", "mixed_vit16_vlm4_act8", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "heavy", None),
        ("smol_mixed_k3_clean", "smolvla_libero", "mixed_vit16_vlm4_act8", 3, LatencyModelConfig.fixed(0.0), "sync", 10, "none", None),
        ("smol_mixed_k1_clean", "smolvla_libero", "mixed_vit16_vlm4_act8", 1, LatencyModelConfig.fixed(0.0), "sync", 10, "none", None),
        ("smol_int4_heavy", "smolvla_libero", "int4_wo_all", 10, LatencyModelConfig.fixed(0.0), "sync", 10, "heavy", None),
        ("smol_mixed_orin_sync", "smolvla_libero", "mixed_vit16_vlm4_act8", 3, smol_orin, "sync", 10, "none", None),
        ("smol_mixed_orin_async", "smolvla_libero", "mixed_vit16_vlm4_act8", 3, smol_orin, "async_naive", 10, "none", None),
    ]


def build_aloha_conditions():
    lag_120ms = LatencyModelConfig(
        name="aloha_50hz_lag120ms_p99",
        mean_ms=105.0,
        cpu_preprocess_ms=15.0,
        jitter_cv=0.14,
        spike_prob=0.06,
        spike_multiplier=1.6,
        control_freq_hz=50.0,
    )
    # (tag, task, model_key, quant_plan, lat_cfg, sched_mode, blend, pert)
    return [
        ("aloha_tc_bf16", "transfer_cube", "act_aloha_transfer", "bf16", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("aloha_tc_int8", "transfer_cube", "act_aloha_transfer", "int8_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("aloha_tc_int4", "transfer_cube", "act_aloha_transfer", "int4_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("aloha_tc_w4a8", "transfer_cube", "act_aloha_transfer", "fake_w4a8_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("aloha_tc_smooth_w8a8", "transfer_cube", "act_aloha_transfer", "smooth_w8a8_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("aloha_tc_heavy", "transfer_cube", "act_aloha_transfer", "int8_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "heavy"),
        ("aloha_tc_lag_sync", "transfer_cube", "act_aloha_transfer", "int8_wo_all", lag_120ms, "sync", 0, "none"),
        ("aloha_tc_lag_async", "transfer_cube", "act_aloha_transfer", "int8_wo_all", lag_120ms, "async_naive", 0, "none"),
        ("aloha_tc_lag_rtc", "transfer_cube", "act_aloha_transfer", "int8_wo_all", lag_120ms, "async_rtc", 4, "none"),
        ("aloha_ins_bf16", "insertion", "act_aloha_insertion", "bf16", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("aloha_ins_lag_sync", "insertion", "act_aloha_insertion", "int8_wo_all", lag_120ms, "sync", 0, "none"),
        ("aloha_ins_lag_rtc", "insertion", "act_aloha_insertion", "int8_wo_all", lag_120ms, "async_rtc", 4, "none"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="High-sample-size 4090D closed-loop benchmark with 95% Wilson CIs.")
    parser.add_argument("--suite", choices=["libero_10", "aloha", "both"], default="both")
    parser.add_argument("--libero-tasks", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--libero-eps", type=int, default=5, help="Episodes per task (10 tasks x 5 = 50 eps/cond)")
    parser.add_argument("--aloha-eps", type=int, default=30, help="Episodes per ALOHA condition")
    parser.add_argument("--max-steps", type=int, default=440)
    parser.add_argument("--out-dir", type=str, default="results/rtx4090d_large_scale")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker-tag", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = out_dir / "rollouts"

    models = load_model_profiles()
    hws = load_hardware_profiles()
    l10_conds = build_libero10_conditions(models, hws) if args.suite in ("libero_10", "both") else []
    aloha_conds = build_aloha_conditions() if args.suite in ("aloha", "both") else []

    if args.worker_tag is None:
        all_tags = [c[0] for c in l10_conds] + [c[0] for c in aloha_conds]
        rows: List[Dict[str, Any]] = []
        for idx, tag in enumerate(all_tags, start=1):
            pfile = parts_dir / f"{tag}.json"
            if pfile.is_file():
                print(f"[SKIP] [{idx:02d}/{len(all_tags)}] {tag}", flush=True)
                rows.append(json.loads(pfile.read_text(encoding="utf-8")))
                continue
            rc = subprocess.call(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--suite", args.suite,
                    "--libero-tasks", *[str(t) for t in args.libero_tasks],
                    "--libero-eps", str(args.libero_eps),
                    "--aloha-eps", str(args.aloha_eps),
                    "--max-steps", str(args.max_steps),
                    "--out-dir", str(out_dir),
                    "--seed", str(args.seed),
                    "--worker-tag", tag,
                ]
            )
            if rc != 0:
                print(f"[WARN] {tag} exited with code {rc}; continuing.", flush=True)
                continue
            rows.append(json.loads(pfile.read_text(encoding="utf-8")))
            time.sleep(1.0)

        out_json = out_dir / "large_scale_sim_results.json"
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nLarge-scale 4090D suite complete ({len(rows)} conditions) -> {out_json}", flush=True)
        return 0

    import torch
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla
    from edgevla_bench.sim.runner import run_aloha_closed_loop_condition, run_closed_loop_condition
    from edgevla_bench.sim.scheduler import SchedulerConfig

    tag = args.worker_tag
    pfile = parts_dir / f"{tag}.json"

    l10_match = next((c for c in l10_conds if c[0] == tag), None)
    if l10_match is not None:
        _t, mk, qp, k_steps, lcfg, smode, horizon, pert, cmode = l10_match
        bundle = load_lerobot_vla(mk, qp, denoising_steps=k_steps, compile_mode=cmode)
        res = run_closed_loop_condition(
            bundle=bundle,
            suite_name="libero_10",
            task_ids=args.libero_tasks,
            episodes_per_task=args.libero_eps,
            latency_config=lcfg,
            scheduler_config=SchedulerConfig(mode=smode, execution_horizon=horizon, blend_steps=2),
            perturbation_name=pert,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=gif_dir / tag,
            gif_stride=12,
        )
        s = res["summary"]
        lo, hi = wilson_ci95(int(s["success_count"]), int(s["episodes_total"]))
        s["tag"] = tag
        s["denoising_steps"] = k_steps
        s["compile_mode"] = cmode or "eager"
        s["sr_ci95_low"] = lo
        s["sr_ci95_high"] = hi
        pfile.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [L10-50] {tag:<24} | SR={s['success_rate']*100:5.1f}% [{lo*100:4.1f}%, {hi*100:5.1f}%] "
            f"({s['success_count']}/{s['episodes_total']}) | steps={s['mean_steps_all']:5.1f} | "
            f"jerk={s['mean_jerk']:.4f} | GPU={s['mean_gpu_latency_ms']:5.1f}ms | VRAM={s['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        del bundle
    else:
        al_match = next((c for c in aloha_conds if c[0] == tag), None)
        if al_match is None:
            raise ValueError(f"Unknown worker tag: {tag}")
        _t, task_name, mk, qp, lcfg, smode, blend, pert = al_match
        bundle = load_lerobot_vla(mk, qp)
        res = run_aloha_closed_loop_condition(
            bundle=bundle,
            task_name=task_name,
            episodes=args.aloha_eps,
            latency_config=lcfg,
            scheduler_config=SchedulerConfig(mode=smode, execution_horizon=50, blend_steps=blend, hold_mode="repeat_last"),
            perturbation_name=pert,
            max_steps_override=400,
            seed=args.seed,
            save_gif_dir=gif_dir / tag,
            gif_stride=12,
        )
        s = res["summary"]
        lo, hi = wilson_ci95(int(s["success_count"]), int(s["episodes_total"]))
        s["tag"] = tag
        s["sr_ci95_low"] = lo
        s["sr_ci95_high"] = hi
        pfile.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [ALH-30] {tag:<24} | SR={s['success_rate']*100:5.1f}% [{lo*100:4.1f}%, {hi*100:5.1f}%] "
            f"({s['success_count']}/{s['episodes_total']}) | maxR={s['mean_max_reward']:.2f}/4 | "
            f"jerk={s['mean_jerk']:.4f} | stalls={s['mean_stall_steps']:4.1f} | VRAM={s['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        del bundle

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
