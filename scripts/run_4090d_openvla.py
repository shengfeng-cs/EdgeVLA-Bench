"""P1 Cloud RTX 4090D Benchmark: OpenVLA-7B (Autoregressive) vs Flow-Matching VLAs on LIBERO-Long.

Evaluates `openvla/openvla-7b-finetuned-libero-10` under:
  1. `bf16` clean (exact 15GB AR baseline)
  2. `bf16` heavy visual perturbation
  3. `bnb_nf4_all` clean (~4.8 GB VRAM)
  4. `bnb_nf4_all` heavy visual perturbation
  5. `mixed_vit16_vlm4_act8` clean (Vision DINOv2+SigLIP BF16 + Llama-2 7B INT4)
  6. `mixed_vit16_vlm4_act8` heavy visual perturbation
  7. `bnb_nf4_all` + AGX Orin 1.5x edge lag (`sync`, H=1 — proves why AR single-step stalls catastrophically vs FM chunking!)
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
from typing import Any, Dict, List, Tuple

import edgevla_bench  # noqa: F401
from edgevla_bench.profiler import PRESET_PRECISIONS, analyze_roofline, load_hardware_profiles, load_model_profiles
from edgevla_bench.sim.latency_injector import LatencyModelConfig


def wilson_ci95(successes: int, total: int, z: float = 1.95996) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def build_conditions(models, hws):
    ovla_orin = LatencyModelConfig.from_roofline(
        analyze_roofline(models["openvla_7b"], hws["jetson_agx_orin_64g"], PRESET_PRECISIONS["int4_wo"]),
        safety_scale=1.25,
        spike_prob=0.05,
        spike_multiplier=1.4,
    )
    # (tag, quant_plan, lat_cfg, sched_mode, pert)
    return [
        ("openvla_bf16_clean", "bf16", LatencyModelConfig.fixed(0.0), "sync", "none"),
        ("openvla_bf16_heavy", "bf16", LatencyModelConfig.fixed(0.0), "sync", "heavy"),
        ("openvla_nf4_clean", "bnb_nf4_all", LatencyModelConfig.fixed(0.0), "sync", "none"),
        ("openvla_nf4_heavy", "bnb_nf4_all", LatencyModelConfig.fixed(0.0), "sync", "heavy"),
        ("openvla_mixed_clean", "mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", "none"),
        ("openvla_mixed_heavy", "mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", "heavy"),
        ("openvla_nf4_orin_sync", "bnb_nf4_all", ovla_orin, "sync", "none"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenVLA-7B (Autoregressive) LIBERO-Long benchmark on 4090D.")
    parser.add_argument("--model", type=str, default="openvla_libero_10")
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--episodes", type=int, default=2, help="Episodes per task (10 tasks x 2 = 20 eps/cond)")
    parser.add_argument("--max-steps", type=int, default=440)
    parser.add_argument("--out-dir", type=str, default="results/rtx4090d_openvla")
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
    conds = build_conditions(models, hws)

    if args.worker_tag is None:
        rows: List[Dict[str, Any]] = []
        for idx, (tag, *_rest) in enumerate(conds, start=1):
            pfile = parts_dir / f"{tag}.json"
            if pfile.is_file():
                print(f"[SKIP] [{idx}/{len(conds)}] {tag}", flush=True)
                rows.append(json.loads(pfile.read_text(encoding="utf-8")))
                continue
            rc = subprocess.call(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--model", args.model,
                    "--suite", args.suite,
                    "--task-ids", *[str(t) for t in args.task_ids],
                    "--episodes", str(args.episodes),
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
            time.sleep(1.5)

        out_json = out_dir / "openvla_sim_results.json"
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nOpenVLA-7B suite complete ({len(rows)} conditions) -> {out_json}", flush=True)
        return 0

    import torch
    from edgevla_bench.sim.openvla_adapter import load_openvla
    from edgevla_bench.sim.runner import run_closed_loop_condition
    from edgevla_bench.sim.scheduler import SchedulerConfig

    tag = args.worker_tag
    pfile = parts_dir / f"{tag}.json"
    _t, qp, lcfg, smode, pert = next(c for c in conds if c[0] == tag)
    bundle = load_openvla(args.model, quant_plan_name=qp)
    res = run_closed_loop_condition(
        bundle=bundle,
        suite_name=args.suite,
        task_ids=args.task_ids,
        episodes_per_task=args.episodes,
        latency_config=lcfg,
        scheduler_config=SchedulerConfig(mode=smode, execution_horizon=1, blend_steps=0),
        perturbation_name=pert,
        max_steps_override=args.max_steps,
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
        f"  [OpenVLA-7B] {tag:<22} | SR={s['success_rate']*100:5.1f}% [{lo*100:4.1f}%, {hi*100:5.1f}%] "
        f"({s['success_count']}/{s['episodes_total']}) | steps={s['mean_steps_all']:5.1f} | "
        f"jerk={s['mean_jerk']:.4f} | stalls={s['mean_stall_steps']:5.1f} | "
        f"GPU={s['mean_gpu_latency_ms']:5.1f}ms | effHz={s['mean_effective_hz']:4.1f}Hz | VRAM={s['peak_vram_mb']:.0f}MB",
        flush=True,
    )
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
