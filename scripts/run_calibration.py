"""Run isolated-subprocess Roofline Sim-to-Real calibration on local RTX 4060 across all 3 VLA/ACT families.

Measures per-stage CUDA timings (CPU preprocess, Vision, VLM, Action Expert + per-denoising-step slope)
and peak VRAM, comparing against analytical Roofline predictions for:
  - act_aloha_transfer (bf16, int8_wo_all)
  - smolvla_libero     (bf16, mixed_vit16_vlm4_act8, int4_wo_all)
  - pi05_libero        (int8_wo_all, mixed_vit16_vlm4_act8, int4_wo_all)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import edgevla_bench  # noqa: F401  # Redirect runtime caches into project .cache/ before importing torch


DEFAULT_TARGETS = [
    ("act_aloha_transfer", "bf16"),
    ("act_aloha_transfer", "int8_wo_all"),
    ("smolvla_libero", "bf16"),
    ("smolvla_libero", "mixed_vit16_vlm4_act8"),
    ("smolvla_libero", "int4_wo_all"),
    ("pi05_libero", "int8_wo_all"),
    ("pi05_libero", "mixed_vit16_vlm4_act8"),
    ("pi05_libero", "int4_wo_all"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated RTX 4060 Roofline Sim-to-Real calibration runner.")
    parser.add_argument("--hardware", type=str, default="rtx_4060_laptop_8g")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--out", type=str, default="results/calibration/roofline_calibration.json")
    parser.add_argument("--only-target", type=str, default=None, help="Internal worker: model_key::quant_plan")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / "_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.only_target is None:
        entries_raw = []
        for idx, (mk, qp) in enumerate(DEFAULT_TARGETS, start=1):
            part_file = tmp_dir / f"{idx:02d}_{mk}_{qp}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--hardware", args.hardware,
                "--warmup", str(args.warmup),
                "--iters", str(args.iters),
                "--out", str(part_file),
                "--only-target", f"{mk}::{qp}",
            ]
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc
            entries_raw.append(json.loads(part_file.read_text(encoding="utf-8")))
            if "pi05" in mk:
                time.sleep(2.0)

        from edgevla_bench.profiler.calibrator import CalibrationEntry, summarize_calibration

        objs = [CalibrationEntry(**d) for d in entries_raw]
        payload = summarize_calibration(objs)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nCalibration suite complete ({len(objs)} configs) -> {out_path}", flush=True)
        print(json.dumps(payload["summary"], indent=2, ensure_ascii=False), flush=True)
        return 0

    mk, qp = args.only_target.split("::", 1)
    from edgevla_bench.profiler.calibrator import calibrate_policy_on_local_gpu

    e = calibrate_policy_on_local_gpu(
        model_key=mk,
        quant_plan=qp,
        hardware_key=args.hardware,
        warmup=args.warmup,
        iters=args.iters,
    )
    out_path.write_text(json.dumps(e.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [CAL] {e.model_key:<19} | {e.quant_plan:<22} | "
        f"Meas(CPU={e.meas_cpu_preprocess_ms:4.1f}, ViT={e.meas_vision_ms:5.1f}, VLM={e.meas_vlm_ms:5.1f}, Act={e.meas_action_head_ms:5.1f}, "
        f"step={e.meas_per_denoise_step_ms:4.1f}ms, Tot={e.meas_total_mean_ms:5.1f}ms, p99={e.meas_total_p99_ms:5.1f}ms) | "
        f"Pred(Tot={e.pred_total_mean_ms:5.1f}ms) | Eager={e.eager_overhead_ratio:4.2f}x | "
        f"VRAM={e.meas_peak_vram_gb:.2f}GB vs Pred={e.pred_total_memory_gb:.2f}GB (err={e.vram_abs_pct_err:.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
