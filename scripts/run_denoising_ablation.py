"""Flow-Matching Denoising Steps (K = 10 -> 5 -> 3 -> 2 -> 1) Pareto Ablation on LIBERO-Long (libero_10).

Evaluates both SmolVLA-450M [mixed_vit16_vlm4_act8] and Pi0.5-3.5B [mixed_vit16_vlm4_act8] across
5 multi-stage long-horizon tasks x 2 episodes = 10 episodes per K, measuring real GPU latency speedup,
Roofline-projected Orin/Thor speedup, closed-loop Success Rate, mean steps, and trajectory jerk.
Reuses already-completed K=10 baselines from `results/libero10_stress/sim_results.json` if present.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import edgevla_bench  # noqa: F401  # Redirect runtime caches into project .cache/ before importing torch

from edgevla_bench.profiler import PRESET_PRECISIONS, analyze_roofline, load_hardware_profiles, load_model_profiles


MODEL_CONFIGS = [
    # (model_key, quant_plan, horizon)
    ("smolvla_libero", "mixed_vit16_vlm4_act8", 10),
    ("pi05_libero", "mixed_vit16_vlm4_act8", 15),
]
DEFAULT_K_LIST = [10, 5, 3, 2, 1]


def _short_key(model_str: str) -> str:
    low = model_str.lower()
    if "pi05" in low:
        return "pi05_libero"
    if "smolvla" in low:
        return "smolvla_libero"
    return model_str


def _seed_k10_from_libero10(out_rows: list[dict], baseline_path: Path) -> list[dict]:
    if not baseline_path.is_file():
        return out_rows
    existing_keys = {(r["model_key"], int(r["denoising_steps"])) for r in out_rows}
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    models = load_model_profiles()
    hws = load_hardware_profiles()
    prec = PRESET_PRECISIONS["mixed_vit16_vlm4_act8"]
    for cond in base:
        s = cond["summary"]
        mk = _short_key(s["model_repo"])
        if (
            s["quant_plan"] == "mixed_vit16_vlm4_act8"
            and s["latency_profile"] == "fixed_0ms"
            and s["scheduler_mode"] == "sync"
            and s["perturbation"] == "none"
            and (mk, 10) not in existing_keys
        ):
            r_4060 = analyze_roofline(models[mk], hws["rtx_4060_laptop_8g"], prec, denoising_steps_override=10)
            r_orin = analyze_roofline(models[mk], hws["jetson_agx_orin_64g"], prec, denoising_steps_override=10)
            r_thor = analyze_roofline(models[mk], hws["jetson_agx_thor_t4000"], prec, denoising_steps_override=10)
            out_rows.append(
                {
                    "model_key": mk,
                    "quant_plan": "mixed_vit16_vlm4_act8",
                    "suite_name": "libero_10",
                    "denoising_steps": 10,
                    "horizon": int(s["execution_horizon"]),
                    "episodes_total": int(s["episodes_total"]),
                    "success_count": int(s["success_count"]),
                    "success_rate": float(s["success_rate"]),
                    "mean_steps_all": float(s["mean_steps_all"]),
                    "mean_jerk": float(s["mean_jerk"]),
                    "mean_gpu_latency_ms": float(s["mean_gpu_latency_ms"]),
                    "p99_gpu_latency_ms": float(s["p99_gpu_latency_ms"]),
                    "peak_vram_mb": float(s["peak_vram_mb"]),
                    "pred_rtx4060_ms": r_4060.mean_total_ms,
                    "pred_agx_orin_ms": r_orin.mean_total_ms,
                    "pred_thor_t4000_ms": r_thor.mean_total_ms,
                    "source": "reused_from_libero10_stress",
                }
            )
            existing_keys.add((mk, 10))
    return out_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Flow-Matching Denoising Steps (K) Pareto Ablation on libero_10.")
    parser.add_argument("--task-ids", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=440)
    parser.add_argument("--k-steps", nargs="+", type=int, default=DEFAULT_K_LIST)
    parser.add_argument("--out-dir", type=str, default="results/denoising_ablation")
    parser.add_argument("--baseline-json", type=str, default="results/libero10_stress/sim_results.json")
    parser.add_argument("--only-model", type=str, default=None, help="Internal worker: model_key")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = out_dir / "rollouts"
    out_json = out_dir / "denoising_results.json"

    def _load_rows() -> list[dict]:
        return json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else []

    if args.only_model is None:
        rows = _seed_k10_from_libero10(_load_rows(), Path(args.baseline_json))
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

        for mk, _qp, _h in MODEL_CONFIGS:
            rows = _load_rows()
            done_k = {int(r["denoising_steps"]) for r in rows if r["model_key"] == mk}
            needed = [k for k in args.k_steps if k not in done_k]
            if not needed:
                print(f"[SKIP] {mk} all K={args.k_steps} already complete.", flush=True)
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--task-ids", *[str(t) for t in args.task_ids],
                "--episodes", str(args.episodes),
                "--max-steps", str(args.max_steps),
                "--k-steps", *[str(k) for k in needed],
                "--out-dir", str(out_dir),
                "--seed", str(args.seed),
                "--only-model", mk,
            ]
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc
            time.sleep(2.5)

        final_rows = _load_rows()
        # Sort cleanly by model order then descending K (10, 5, 3, 2, 1) and add speedup vs K=10
        model_order = {mk: i for i, (mk, _, _) in enumerate(MODEL_CONFIGS)}
        final_rows.sort(key=lambda r: (model_order.get(r["model_key"], 99), -int(r["denoising_steps"])))
        k10_gpu = {
            r["model_key"]: float(r["mean_gpu_latency_ms"])
            for r in final_rows
            if int(r["denoising_steps"]) == 10
        }
        k10_orin = {
            r["model_key"]: float(r["pred_agx_orin_ms"])
            for r in final_rows
            if int(r["denoising_steps"]) == 10
        }
        for r in final_rows:
            base_g = k10_gpu.get(r["model_key"], float(r["mean_gpu_latency_ms"]))
            base_o = k10_orin.get(r["model_key"], float(r["pred_agx_orin_ms"]))
            r["gpu_speedup_vs_k10"] = round(base_g / max(1e-3, float(r["mean_gpu_latency_ms"])), 2)
            r["orin_speedup_vs_k10"] = round(base_o / max(1e-3, float(r["pred_agx_orin_ms"])), 2)
        out_json.write_text(json.dumps(final_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFlow-Matching Denoising Steps ablation complete ({len(final_rows)} rows) -> {out_json}", flush=True)
        return 0

    # Isolated worker for one model: load ONCE, sweep K dynamically on policy.config!
    import torch
    from edgevla_bench.sim.latency_injector import LatencyModelConfig
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla
    from edgevla_bench.sim.runner import run_closed_loop_condition
    from edgevla_bench.sim.scheduler import SchedulerConfig

    mk = args.only_model
    qp, horizon = next((q, h) for m, q, h in MODEL_CONFIGS if m == mk)
    models = load_model_profiles()
    hws = load_hardware_profiles()
    prec = PRESET_PRECISIONS["mixed_vit16_vlm4_act8"]

    print(f"\n[Worker] Loading {mk} [{qp}] once for K={args.k_steps} sweep...", flush=True)
    bundle = load_lerobot_vla(model_key_or_repo=mk, quant_plan_name=qp)

    rows = _load_rows()
    for k in args.k_steps:
        if hasattr(bundle.policy.config, "num_inference_steps"):
            bundle.policy.config.num_inference_steps = int(k)
        if hasattr(bundle.policy.config, "num_steps"):
            bundle.policy.config.num_steps = int(k)
        if hasattr(getattr(bundle.policy, "model", None), "config"):
            mcfg = bundle.policy.model.config
            if hasattr(mcfg, "num_inference_steps"):
                mcfg.num_inference_steps = int(k)
            if hasattr(mcfg, "num_steps"):
                mcfg.num_steps = int(k)

        res = run_closed_loop_condition(
            bundle=bundle,
            suite_name="libero_10",
            task_ids=args.task_ids,
            episodes_per_task=args.episodes,
            latency_config=LatencyModelConfig.fixed(0.0),
            scheduler_config=SchedulerConfig(mode="sync", execution_horizon=horizon),
            perturbation_name="none",
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=gif_dir / f"{mk}_k{k}",
            gif_stride=8,
        )
        s = res["summary"]
        r_4060 = analyze_roofline(models[mk], hws["rtx_4060_laptop_8g"], prec, denoising_steps_override=k)
        r_orin = analyze_roofline(models[mk], hws["jetson_agx_orin_64g"], prec, denoising_steps_override=k)
        r_thor = analyze_roofline(models[mk], hws["jetson_agx_thor_t4000"], prec, denoising_steps_override=k)
        row = {
            "model_key": mk,
            "quant_plan": qp,
            "suite_name": "libero_10",
            "denoising_steps": int(k),
            "horizon": int(horizon),
            "episodes_total": int(s["episodes_total"]),
            "success_count": int(s["success_count"]),
            "success_rate": float(s["success_rate"]),
            "mean_steps_all": float(s["mean_steps_all"]),
            "mean_jerk": float(s["mean_jerk"]),
            "mean_gpu_latency_ms": float(s["mean_gpu_latency_ms"]),
            "p99_gpu_latency_ms": float(s["p99_gpu_latency_ms"]),
            "peak_vram_mb": float(s["peak_vram_mb"]),
            "pred_rtx4060_ms": r_4060.mean_total_ms,
            "pred_agx_orin_ms": r_orin.mean_total_ms,
            "pred_thor_t4000_ms": r_thor.mean_total_ms,
            "rep_gif": next((e["gif_path"] for e in res["episodes"] if e.get("gif_path")), None),
            "source": "measured_ablation",
        }
        rows.append(row)
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [K={k:2d}] {mk:<14} | SR={s['success_rate']*100:5.1f}% ({s['success_count']}/{s['episodes_total']}) | "
            f"steps={s['mean_steps_all']:5.1f} | jerk={s['mean_jerk']:.4f} | "
            f"GPU={s['mean_gpu_latency_ms']:5.1f}ms (p99={s['p99_gpu_latency_ms']:5.1f}ms) | "
            f"OrinPred={r_orin.mean_total_ms:5.1f}ms | ThorPred={r_thor.mean_total_ms:4.1f}ms",
            flush=True,
        )

    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
