"""P0-1 Cloud RTX 4090D Fused Kernel & torch.compile Roofline Convergence Benchmark.

Directly compares PyTorch Eager vs `torch.compile` (CUDA Graph / Triton) vs real fused backends
(`torchao_int8_all`, `torchao_int4_all` TinyGEMM, `torchao_fp8_all` native Ada FP8,
`mixed_vit16_vlm_ao4_act_ao8`, `bnb_nf4_all`) vs software-packed INT4 (`int4_wo_all`) across:
  - ACT-52M (`act_aloha_transfer`)
  - SmolVLA-450M (`smolvla_libero`)
  - Pi0.5-3.5B (`pi05_libero`)

Measures true GPU speedup, Roofline convergence ratio (Eager -> Compiled+Fused), Peak VRAM,
and open-loop Action RMSE vs BF16 reference with matched Flow-Matching RNG seeds!
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import edgevla_bench  # noqa: F401


# (model_key, quant_plan, compile_mode, label)
DEFAULT_BENCH_MATRIX: List[Tuple[str, str, Optional[str], str]] = [
    # --- ACT-52M (50 Hz) ---
    ("act_aloha_transfer", "bf16", None, "ACT BF16 (Eager)"),
    ("act_aloha_transfer", "bf16", "reduce-overhead", "ACT BF16 (torch.compile)"),
    ("act_aloha_transfer", "torchao_int8_all", "reduce-overhead", "ACT TorchAO INT8 (compiled)"),
    ("act_aloha_transfer", "torchao_fp8_all", "reduce-overhead", "ACT Native FP8 (compiled)"),
    # --- SmolVLA-450M (20 Hz Flow Matching) ---
    ("smolvla_libero", "bf16", None, "SmolVLA BF16 (Eager)"),
    ("smolvla_libero", "bf16", "reduce-overhead", "SmolVLA BF16 (torch.compile)"),
    ("smolvla_libero", "int4_wo_all", None, "SmolVLA Soft Packed INT4 (Eager)"),
    ("smolvla_libero", "bnb_nf4_all", None, "SmolVLA bnb NF4 (Eager)"),
    ("smolvla_libero", "torchao_int8_all", "reduce-overhead", "SmolVLA TorchAO INT8 (compiled)"),
    ("smolvla_libero", "torchao_int4_all", "reduce-overhead", "SmolVLA TorchAO INT4 TinyGEMM (compiled)"),
    ("smolvla_libero", "torchao_fp8_all", "reduce-overhead", "SmolVLA Native FP8 (compiled)"),
    ("smolvla_libero", "mixed_vit16_vlm_ao4_act_ao8", "reduce-overhead", "SmolVLA Fused Mixed QVLA (compiled)"),
    # --- Pi0.5-3.5B (20 Hz Flow Matching) ---
    ("pi05_libero", "bf16", None, "Pi0.5 BF16 (Eager)"),
    ("pi05_libero", "bf16", "reduce-overhead", "Pi0.5 BF16 (torch.compile)"),
    ("pi05_libero", "int4_wo_all", None, "Pi0.5 Soft Packed INT4 (Eager)"),
    ("pi05_libero", "bnb_nf4_all", None, "Pi0.5 bnb NF4 (Eager)"),
    ("pi05_libero", "torchao_int8_all", "reduce-overhead", "Pi0.5 TorchAO INT8 (compiled)"),
    ("pi05_libero", "torchao_int4_all", "reduce-overhead", "Pi0.5 TorchAO INT4 TinyGEMM (compiled)"),
    ("pi05_libero", "torchao_fp8_all", "reduce-overhead", "Pi0.5 Native FP8 (compiled)"),
    ("pi05_libero", "mixed_vit16_vlm_ao4_act_ao8", "reduce-overhead", "Pi0.5 Fused Mixed QVLA (compiled)"),
]


def _make_deterministic_obs(model_key: str):
    from edgevla_bench.sim.aloha_compat import FormattedAlohaObs
    from edgevla_bench.sim.libero_compat import FormattedLiberoObs

    rng = np.random.default_rng(12345)
    if model_key.startswith("act_aloha"):
        return FormattedAlohaObs(
            top_rgb=rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8),
            state=np.zeros(14, dtype=np.float32),
            task_description="bimanual transfer red cube from right arm to left arm",
            raw_obs={},
        )
    return FormattedLiberoObs(
        agentview_rgb=rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8),
        wrist_rgb=rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8),
        state=np.zeros(8, dtype=np.float32),
        task_description="put both the alphabet soup and the tomato sauce in the basket",
        raw_obs={},
    )


def _run_worker(
    model_key: str,
    quant_plan: str,
    compile_mode: Optional[str],
    label: str,
    hardware_key: str,
    warmup: int,
    iters: int,
    out_dir: Path,
    part_path: Path,
) -> int:
    import torch
    from edgevla_bench.profiler.calibrator import calibrate_policy_on_local_gpu
    from edgevla_bench.quant.sensitivity import compute_action_error_metrics
    from edgevla_bench.sim.policy_adapter import load_lerobot_vla

    obs = _make_deterministic_obs(model_key)

    # 1. Stage-calibrated Roofline alignment (with optional torch.compile)
    cal = calibrate_policy_on_local_gpu(
        model_key=model_key,
        quant_plan=quant_plan,
        hardware_key=hardware_key,
        warmup=warmup,
        iters=iters,
        obs=obs,
        compile_mode=compile_mode,
    )

    # 2. Deterministic open-loop action chunk comparison vs Eager BF16 reference
    ref_file = out_dir / f"_ref_{model_key}.npy"
    bundle = load_lerobot_vla(model_key, quant_plan, compile_mode=compile_mode)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    chunk = bundle.predict_action_chunk(obs, convert_for_libero=not model_key.startswith("act_aloha"))
    eff_modes = bundle.quant_report.effective_modes
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if quant_plan == "bf16" and compile_mode is None:
        np.save(ref_file, chunk)
        rmse, mae, cos = 0.0, 0.0, 1.0
    elif ref_file.is_file():
        ref = np.load(ref_file)
        err = compute_action_error_metrics([ref], [chunk])
        rmse, mae, cos = round(err["rmse"], 6), round(err["mae"], 6), round(err["cos_sim"], 6)
    else:
        rmse, mae, cos = -1.0, -1.0, -1.0

    row = cal.to_dict()
    row["label"] = label
    row["compile_mode"] = compile_mode or "eager"
    row["effective_modes"] = eff_modes
    row["action_rmse_vs_bf16"] = rmse
    row["action_mae_vs_bf16"] = mae
    row["cosine_sim_vs_bf16"] = cos
    part_path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [4090D] {label:<44} | GPU={row['meas_gpu_mean_ms']:6.1f}ms (p99={row['meas_gpu_p99_ms']:6.1f}ms) | "
        f"Pred={row['pred_gpu_mean_ms']:5.1f}ms | Ratio={row['eager_overhead_ratio']:4.2f}x | "
        f"VRAM={row['meas_peak_vram_gb']:.2f}GB | RMSE={rmse:.5f} | Cos={cos:.5f}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 4090D Fused Kernel & torch.compile Benchmark Suite.")
    parser.add_argument("--hardware", type=str, default="rtx_4090d_24g")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="results/rtx4090d_backends")
    parser.add_argument("--worker-idx", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "backend_benchmark.json"

    if args.worker_idx is None:
        rows: List[Dict[str, Any]] = []
        for idx, (mk, qp, cm, lbl) in enumerate(DEFAULT_BENCH_MATRIX):
            pfile = parts_dir / f"{idx:02d}_{mk}_{qp}_{cm or 'eager'}.json"
            if pfile.is_file():
                print(f"[SKIP] #{idx:02d} {lbl}", flush=True)
                rows.append(json.loads(pfile.read_text(encoding="utf-8")))
                continue
            rc = subprocess.call(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--hardware", args.hardware,
                    "--warmup", str(args.warmup),
                    "--iters", str(args.iters),
                    "--out-dir", str(out_dir),
                    "--worker-idx", str(idx),
                ]
            )
            if rc != 0:
                print(f"[WARN] #{idx:02d} {lbl} failed (rc={rc}); continuing remaining backends.", flush=True)
                continue
            rows.append(json.loads(pfile.read_text(encoding="utf-8")))
            time.sleep(1.0)

        # Compute exact speedup vs Eager BF16 per model
        eager_base = {
            r["model_key"]: float(r["meas_gpu_mean_ms"])
            for r in rows
            if r["quant_plan"] == "bf16" and r["compile_mode"] == "eager"
        }
        for r in rows:
            b = eager_base.get(r["model_key"], float(r["meas_gpu_mean_ms"]))
            r["speedup_vs_eager_bf16"] = round(b / max(1e-3, float(r["meas_gpu_mean_ms"])), 2)

        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n4090D Fused Backend Benchmark complete ({len(rows)} rows) -> {out_json}", flush=True)
        return 0

    mk, qp, cm, lbl = DEFAULT_BENCH_MATRIX[args.worker_idx]
    pfile = parts_dir / f"{args.worker_idx:02d}_{mk}_{qp}_{cm or 'eager'}.json"
    return _run_worker(mk, qp, cm, lbl, args.hardware, args.warmup, args.iters, out_dir, pfile)


if __name__ == "__main__":
    raise SystemExit(main())
