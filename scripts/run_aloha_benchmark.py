"""ALOHA Bimanual 14-DoF (50 Hz) closed-loop quantization, high-frequency latency, and perturbation benchmark.

Evaluates official LeRobot ACT policies across two bimanual MuJoCo tasks:
  - AlohaTransferCube-v0 (cube handover between two 7-DoF ViperX arms)
  - AlohaInsertion-v0    (high-precision bimanual peg-in-hole assembly)
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import edgevla_bench  # noqa: F401  # Redirect runtime caches into project .cache/ before importing torch/HF
import torch

from edgevla_bench.sim.latency_injector import LatencyModelConfig
from edgevla_bench.sim.policy_adapter import load_lerobot_vla
from edgevla_bench.sim.runner import run_aloha_closed_loop_condition
from edgevla_bench.sim.scheduler import SchedulerConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ALOHA Bimanual 50Hz MuJoCo closed-loop benchmark.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=50, help="Chunk execution horizon at 50 Hz (1.0 s)")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--out-dir", type=str, default="results/aloha_bench")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = out_dir / "rollouts"
    results_json = out_dir / "sim_results.json"

    # At 50 Hz (20 ms/step), 120 ms edge latency = 6 steps (realistic Orin Nano/NX high-freq bottleneck)
    lag_120ms = LatencyModelConfig(
        name="aloha_50hz_lag120ms_p99",
        mean_ms=105.0,
        cpu_preprocess_ms=15.0,
        jitter_cv=0.14,
        spike_prob=0.06,
        spike_multiplier=1.6,
        control_freq_hz=50.0,
    )

    # (task_name, model_key, quant_plan, lat_cfg, scheduler_mode, blend_steps, perturbation)
    conditions = [
        # --- Task 1: Bimanual TransferCube (14-DoF, 50 Hz) ---
        ("transfer_cube", "act_aloha_transfer", "bf16", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("transfer_cube", "act_aloha_transfer", "int8_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("transfer_cube", "act_aloha_transfer", "int4_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("transfer_cube", "act_aloha_transfer", "fake_w4a8_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("transfer_cube", "act_aloha_transfer", "int8_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "heavy"),
        ("transfer_cube", "act_aloha_transfer", "int8_wo_all", lag_120ms, "sync", 0, "none"),
        ("transfer_cube", "act_aloha_transfer", "int8_wo_all", lag_120ms, "async_naive", 0, "none"),
        ("transfer_cube", "act_aloha_transfer", "int8_wo_all", lag_120ms, "async_rtc", 4, "none"),
        # --- Task 2: Bimanual Peg Insertion (millimeter precision, 14-DoF, 50 Hz) ---
        ("insertion", "act_aloha_insertion", "bf16", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("insertion", "act_aloha_insertion", "int8_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("insertion", "act_aloha_insertion", "int4_wo_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("insertion", "act_aloha_insertion", "fake_w4a8_all", LatencyModelConfig.fixed(0.0, 50.0), "sync", 0, "none"),
        ("insertion", "act_aloha_insertion", "int8_wo_all", lag_120ms, "sync", 0, "none"),
        ("insertion", "act_aloha_insertion", "int8_wo_all", lag_120ms, "async_rtc", 4, "none"),
    ]

    sim_results = []
    cache_key = None
    bundle = None
    for idx, (task_name, mkey, qplan, lcfg, smode, blend, pert) in enumerate(conditions, start=1):
        if cache_key != (mkey, qplan):
            if bundle is not None:
                del bundle
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            bundle = load_lerobot_vla(model_key_or_repo=mkey, quant_plan_name=qplan)
            cache_key = (mkey, qplan)
        assert bundle is not None

        res = run_aloha_closed_loop_condition(
            bundle=bundle,
            task_name=task_name,
            episodes=args.episodes,
            latency_config=lcfg,
            scheduler_config=SchedulerConfig(
                mode=smode,
                execution_horizon=args.horizon,
                blend_steps=blend,
                hold_mode="repeat_last",
            ),
            perturbation_name=pert,
            max_steps_override=args.max_steps,
            seed=args.seed,
            save_gif_dir=gif_dir,
        )
        sim_results.append(res)
        s = res["summary"]
        print(
            f"  [{idx:02d}/{len(conditions)}] aloha_{task_name:<13} | {qplan:<14} | {lcfg.name:<24} | {smode:<11} | pert={pert:<5} "
            f"=> SR={s['success_rate']*100:5.1f}% ({s['success_count']}/{s['episodes_total']}) | "
            f"maxR={s['mean_max_reward']:.2f}/4 | jerk={s['mean_jerk']:.4f} | stalls={s['mean_stall_steps']:4.1f} | "
            f"GPU={s['mean_gpu_latency_ms']:4.1f}ms | VRAM={s['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        results_json.write_text(json.dumps(sim_results, indent=2, ensure_ascii=False), encoding="utf-8")

    if bundle is not None:
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nALOHA bimanual 50Hz benchmark complete! Saved {len(sim_results)} conditions -> {results_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
