"""LIBERO-Long (libero_10, 5 multi-stage tasks x 2 eps = 10 eps/cond) stress test for SmolVLA & Pi0.5.

Breaks the short-horizon 100% ceiling on libero_spatial by testing long-horizon (up to 450-step)
chained manipulation under INT8/INT4/mixed quantization, heavy visual perturbation, and edge lag.
Uses per-(model, quant_plan) subprocess isolation and automatic resume from `sim_results.json`.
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
from edgevla_bench.sim.latency_injector import LatencyModelConfig


def build_conditions(models, hws):
    smol_orin_nano = LatencyModelConfig.from_roofline(
        analyze_roofline(models["smolvla_libero"], hws["jetson_orin_nano_super_8g"], PRESET_PRECISIONS["int4_wo"]),
        safety_scale=1.5,
        spike_prob=0.05,
        spike_multiplier=1.5,
    )
    pi05_agx_orin = LatencyModelConfig.from_roofline(
        analyze_roofline(models["pi05_libero"], hws["jetson_agx_orin_64g"], PRESET_PRECISIONS["int4_wo"]),
        safety_scale=1.5,
        spike_prob=0.05,
        spike_multiplier=1.5,
    )
    return [
        # (model_key, quant_plan, latency_cfg, scheduler_mode, horizon, perturbation)
        ("smolvla_libero", "bf16", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("smolvla_libero", "int8_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("smolvla_libero", "mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("smolvla_libero", "mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 10, "heavy"),
        ("smolvla_libero", "mixed_vit16_vlm4_act8", smol_orin_nano, "sync", 10, "none"),
        ("smolvla_libero", "mixed_vit16_vlm4_act8", smol_orin_nano, "async_naive", 10, "none"),
        ("smolvla_libero", "int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, "none"),
        ("smolvla_libero", "int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 10, "heavy"),
        # Pi0.5 (3.5B) on LIBERO-Long (H=15, well inside trained n_action_steps=50)
        ("pi05_libero", "int8_wo_all", LatencyModelConfig.fixed(0.0), "sync", 15, "none"),
        ("pi05_libero", "mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 15, "none"),
        ("pi05_libero", "mixed_vit16_vlm4_act8", LatencyModelConfig.fixed(0.0), "sync", 15, "heavy"),
        ("pi05_libero", "mixed_vit16_vlm4_act8", pi05_agx_orin, "async_naive", 15, "none"),
        ("pi05_libero", "int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 15, "none"),
        ("pi05_libero", "int4_wo_all", LatencyModelConfig.fixed(0.0), "sync", 15, "heavy"),
    ]


def _short_key(model_str: str) -> str:
    low = model_str.lower()
    if "pi05" in low:
        return "pi05_libero"
    if "smolvla" in low:
        return "smolvla_libero"
    return model_str


def _cond_key(mkey: str, qplan: str, lat_name: str, smode: str, pert: str) -> tuple[str, str, str, str, str]:
    return (_short_key(mkey), qplan, lat_name, smode, pert)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LIBERO-Long (libero_10) stress tests across SmolVLA and Pi0.5.")
    parser.add_argument("--task-ids", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=440)
    parser.add_argument("--out-dir", type=str, default="results/libero10_stress")
    parser.add_argument("--only-group", type=str, default=None, help="Internal worker: 'model_key::quant_plan'")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = out_dir / "rollouts"
    results_json = out_dir / "sim_results.json"

    models = load_model_profiles()
    hws = load_hardware_profiles()
    all_conditions = build_conditions(models, hws)

    def _load_existing() -> list[dict]:
        return json.loads(results_json.read_text(encoding="utf-8")) if results_json.is_file() else []

    if args.only_group is None:
        groups = list(dict.fromkeys((c[0], c[1]) for c in all_conditions))
        for mkey, qplan in groups:
            existing = _load_existing()
            done = {
                _cond_key(
                    r["summary"]["model_repo"],
                    r["summary"]["quant_plan"],
                    r["summary"]["latency_profile"],
                    r["summary"]["scheduler_mode"],
                    r["summary"]["perturbation"],
                )
                for r in existing
            }
            needed = [
                c
                for c in all_conditions
                if c[0] == mkey and c[1] == qplan and _cond_key(c[0], c[1], c[2].name, c[3], c[5]) not in done
            ]
            if not needed:
                print(f"[SKIP] {mkey}::{qplan} already completed.", flush=True)
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--task-ids", *[str(t) for t in args.task_ids],
                "--episodes", str(args.episodes),
                "--max-steps", str(args.max_steps),
                "--out-dir", str(out_dir),
                "--seed", str(args.seed),
                "--only-group", f"{mkey}::{qplan}",
            ]
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc
            import time

            time.sleep(3.0)  # Let Windows WDDM/CUDA reclaim GPU memory before next 3.5B worker

        final_rows = _load_existing()
        order = {_cond_key(c[0], c[1], c[2].name, c[3], c[5]): i for i, c in enumerate(all_conditions)}
        final_rows.sort(
            key=lambda r: order.get(
                _cond_key(
                    r["summary"]["model_repo"],
                    r["summary"]["quant_plan"],
                    r["summary"]["latency_profile"],
                    r["summary"]["scheduler_mode"],
                    r["summary"]["perturbation"],
                ),
                999,
            )
        )
        results_json.write_text(json.dumps(final_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nLIBERO-10 stress suite complete! Saved {len(final_rows)} conditions -> {results_json}", flush=True)
        return 0

    mkey, qplan = args.only_group.split("::", 1)
    sim_results = _load_existing()
    done = {
        _cond_key(
            r["summary"]["model_repo"],
            r["summary"]["quant_plan"],
            r["summary"]["latency_profile"],
            r["summary"]["scheduler_mode"],
            r["summary"]["perturbation"],
        )
        for r in sim_results
    }
    targets = [
        (i + 1, c)
        for i, c in enumerate(all_conditions)
        if c[0] == mkey and c[1] == qplan and _cond_key(c[0], c[1], c[2].name, c[3], c[5]) not in done
    ]
    if not targets:
        return 0

    import torch
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla
    from edgevla_bench.sim.runner import run_closed_loop_condition
    from edgevla_bench.sim.scheduler import SchedulerConfig

    print(f"\n[Worker] Loading {mkey} [{qplan}] onto RTX 4060...", flush=True)
    bundle = load_lerobot_vla(model_key_or_repo=mkey, quant_plan_name=qplan)
    for idx, (_m, _q, lcfg, smode, horizon, pert) in targets:
        res = run_closed_loop_condition(
            bundle=bundle,
            suite_name="libero_10",
            task_ids=args.task_ids,
            episodes_per_task=args.episodes,
            latency_config=lcfg,
            scheduler_config=SchedulerConfig(mode=smode, execution_horizon=horizon, blend_steps=2),
            perturbation_name=pert,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=gif_dir,
            gif_stride=8,
        )
        sim_results.append(res)
        s = res["summary"]
        print(
            f"  [{idx:02d}/{len(all_conditions)}] {mkey:<14} | {qplan:<22} | {lcfg.name:<38} | {smode:<11} | pert={pert:<6} "
            f"=> SR={s['success_rate']*100:5.1f}% ({s['success_count']}/{s['episodes_total']}) | "
            f"steps={s['mean_steps_all']:5.1f} | jerk={s['mean_jerk']:.4f} | stalls={s['mean_stall_steps']:4.1f} | VRAM={s['peak_vram_mb']:.0f}MB",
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
