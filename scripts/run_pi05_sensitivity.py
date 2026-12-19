"""QVLA-style per-module quantization sensitivity audit for 3.5B Pi0.5 on 8GB RTX 4060 (zero-RAM spike).

Uses `torch.device("meta")` + tensor-by-tensor safetensors streaming directly to CUDA (while keeping
unused `lm_head` weights off GPU, reclaiming 1.58 GB BF16 VRAM) so even full BF16 reference AND
single-module ablations (`vision_only_int4`, `vlm_only_int4`, `action_only_int4`, `action_only_int8`)
plus full compressed plans (`int8_wo_all`, `mixed_vit16_vlm4_act8`, `int4_wo_all`) run cleanly inside
8GB VRAM with < 1.5 GB CPU RAM and zero OS pagefile expansion.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

import edgevla_bench  # noqa: F401  # Redirect runtime caches into project .cache/ before importing torch


AUDIT_PLANS = [
    "bf16",
    "int8_wo_all",
    "mixed_vit16_vlm4_act8",
    "int4_wo_all",
    "ablate_vision_int4",
    "ablate_vlm_int4",
    "ablate_action_int4",
    "fake_w4a8_all",
]


def _capture_real_libero10_samples(cache_path: Path, num_samples: int = 4) -> None:
    from edgevla_bench.sim.libero_compat import LiberoTaskEnv

    agents, wrists, states, tasks = [], [], [], []
    for tid in range(num_samples):
        env = LiberoTaskEnv("libero_10", task_id=tid)
        try:
            obs = env.reset(episode_idx=0, seed=42)
            agents.append(obs.agentview_rgb)
            wrists.append(obs.wrist_rgb)
            states.append(obs.state)
            tasks.append(obs.task_description)
        finally:
            env.close()
    np.savez_compressed(
        cache_path,
        agents=np.stack(agents, axis=0),
        wrists=np.stack(wrists, axis=0),
        states=np.stack(states, axis=0),
        tasks=np.array(tasks, dtype=object),
    )


def _load_cached_samples(cache_path: Path):
    from edgevla_bench.sim.libero_compat import FormattedLiberoObs

    d = np.load(cache_path, allow_pickle=True)
    samples = []
    for i in range(len(d["tasks"])):
        samples.append(
            FormattedLiberoObs(
                agentview_rgb=d["agents"][i],
                wrist_rgb=d["wrists"][i],
                state=d["states"][i].astype(np.float32),
                task_description=str(d["tasks"][i]),
                raw_obs={},
            )
        )
    return samples


def _load_pi05_streaming_to_cuda(plan_name: str, device_str: str = "cuda"):
    """Load 3.5B Pi0.5 either via meta+mmap prequantized ckpt or streaming safetensors directly to CUDA."""
    import torch
    import torch.nn as nn
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors import safe_open

    from edgevla_bench.profiler.model_spec import classify_vla_module_name, inspect_torch_vla
    from edgevla_bench.quant.engine import (
        QuantizationReport,
        _convert_linear,
        _materialize_remaining_meta_buffers,
        _module_tensor_bytes,
    )
    from edgevla_bench.quant.schemes import PRESET_QUANT_PLANS
    from edgevla_bench.sim.policy_adapter import LoadedPolicyBundle, _select_image_keys, load_lerobot_vla

    # Fast path: reuse existing compact meta+mmap checkpoints if available
    ckpt_root = Path(__file__).resolve().parents[1] / "checkpoints"
    pq_dir = ckpt_root / f"pi05_libero_{plan_name}"
    if pq_dir.is_dir() and (pq_dir / "quantized_state.pt").is_file():
        return load_lerobot_vla("pi05_libero", plan_name, device_str=device_str)

    # Streaming safetensors path (for bf16 reference & single-module ablations!)
    raw_dir = ckpt_root / "pi05_libero"
    st_path = raw_dir / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Raw Pi0.5 safetensors not found: {st_path}")

    device = torch.device(device_str)
    compute_dtype = torch.bfloat16
    plan = PRESET_QUANT_PLANS[plan_name]

    cfg = PreTrainedConfig.from_pretrained(str(raw_dir))
    if hasattr(cfg, "load_vlm_weights"):
        cfg.load_vlm_weights = False
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False
    cfg.device = "meta"

    with torch.device("meta"):
        policy = PI05Policy(cfg)

    # Record theoretical BF16 weight footprint before quantization (excluding unused lm_head on GPU)
    before_bytes_total = sum(
        p.numel() * 2 for n, p in policy.named_parameters() if ".lm_head." not in n
    )
    # Build lookup from state_dict key -> (parent_mod, attr, is_param)
    state_keys = set(policy.state_dict().keys())

    # Identify linear layers we will quantize immediately after their tensors stream in
    quant_targets: Dict[str, tuple[nn.Module, str, str, Any]] = {}
    for full_name, mod in policy.named_modules():
        if type(mod) is not nn.Linear:
            continue
        if full_name.endswith(".lm_head") or full_name == "lm_head":
            continue
        if mod.weight.numel() < 1024:
            continue
        grp = classify_vla_module_name(full_name)
        rule = plan.rule_for(grp)
        if rule.mode != "bf16":
            parts = full_name.rsplit(".", 1)
            parent = policy.get_submodule(parts[0]) if len(parts) == 2 else policy
            attr = parts[1] if len(parts) == 2 else parts[0]
            quant_targets[full_name] = (parent, attr, grp, rule)

    # Stream tensors one-by-one from safetensors -> materialize on CPU/CUDA -> quantize target linears on the fly
    pending_linears: Dict[str, Dict[str, torch.Tensor]] = {}
    layers_quantized = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}
    modes_seen: Dict[str, set[str]] = {g: set() for g in layers_quantized}

    tied_sources = {
        "model.paligemma_with_expert.paligemma.lm_head.weight": (
            "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens",
            "weight",
        ),
        "model.paligemma_with_expert.gemma_expert.lm_head.weight": (
            "model.paligemma_with_expert.gemma_expert.model.embed_tokens",
            "weight",
        ),
    }

    def _assign_tensor(full_key: str, tensor: torch.Tensor, target_dev: torch.device) -> None:
        mod_path, leaf = full_key.rsplit(".", 1)
        mod = policy.get_submodule(mod_path)
        if leaf in mod._parameters and mod._parameters[leaf] is not None:
            dst_dtype = mod._parameters[leaf].dtype
            t_moved = tensor.to(device=target_dev, dtype=dst_dtype)
            mod._parameters[leaf] = nn.Parameter(t_moved, requires_grad=False)
        elif leaf in mod._buffers and mod._buffers[leaf] is not None:
            dst_dtype = mod._buffers[leaf].dtype
            mod._buffers[leaf] = tensor.to(device=target_dev, dtype=dst_dtype)

    with torch.no_grad():
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            for raw_k in all_keys:
                tk = raw_k if raw_k in state_keys else (f"model.{raw_k}" if f"model.{raw_k}" in state_keys else None)
                if tk is None:
                    continue
                t = f.get_tensor(raw_k)

                # Restore tied embed_tokens onto CUDA (when present) and keep unused lm_head off GPU (saves 1.58 GB!)
                if tk in tied_sources:
                    emb_mod_path, emb_leaf = tied_sources[tk]
                    emb_full = f"{emb_mod_path}.{emb_leaf}"
                    if emb_full in state_keys:
                        _assign_tensor(emb_full, t, device)
                    # Replace lm_head weight with a 0-element CPU placeholder so zero meta tensors & zero VRAM used
                    lm_mod_path, lm_leaf = tk.rsplit(".", 1)
                    lm_mod = policy.get_submodule(lm_mod_path)
                    lm_mod._parameters[lm_leaf] = nn.Parameter(torch.empty(0, dtype=compute_dtype, device="cpu"), requires_grad=False)
                    del t
                    continue

                mod_path, leaf = tk.rsplit(".", 1)
                if mod_path in quant_targets:
                    buf = pending_linears.setdefault(mod_path, {})
                    orig_lin = policy.get_submodule(mod_path)
                    lin_dtype = orig_lin.weight.dtype
                    buf[leaf] = t.to(dtype=lin_dtype)
                    need_bias = orig_lin.bias is not None
                    if "weight" in buf and (not need_bias or "bias" in buf):
                        parent, attr, grp, rule = quant_targets[mod_path]
                        tmp_lin = nn.Linear(orig_lin.in_features, orig_lin.out_features, bias=need_bias, device="cpu", dtype=lin_dtype)
                        tmp_lin.weight = nn.Parameter(buf["weight"], requires_grad=False)
                        if need_bias:
                            tmp_lin.bias = nn.Parameter(buf["bias"], requires_grad=False)
                        new_mod, eff_mode = _convert_linear(tmp_lin, rule, lin_dtype)
                        setattr(parent, attr, new_mod.to(device))
                        layers_quantized[grp] += 1
                        modes_seen[grp].add(eff_mode)
                        del pending_linears[mod_path], buf, tmp_lin
                else:
                    _assign_tensor(tk, t, device)
                del t

    _materialize_remaining_meta_buffers(policy, device=device)
    cfg.device = str(device)
    policy.eval()

    # Check zero meta tensors remain
    leftover_meta = [n for n, p in policy.named_parameters() if p.device.type == "meta"] + [
        n for n, b in policy.named_buffers() if b.device.type == "meta"
    ]
    if leftover_meta:
        raise RuntimeError(f"Leftover meta tensors after streaming load: {leftover_meta[:5]}")

    after_bytes = _module_tensor_bytes(policy)
    before_mb = before_bytes_total / (1024 ** 2)
    after_mb = sum(after_bytes.values()) / (1024 ** 2)
    qreport = QuantizationReport(
        plan_name=plan.name,
        description=plan.description,
        before_mb=round(before_mb, 2),
        after_mb=round(after_mb, 2),
        compression_ratio=round(before_mb / max(1e-6, after_mb), 3),
        by_group_before_mb={},
        by_group_after_mb={k: round(v / (1024 ** 2), 2) for k, v in after_bytes.items()},
        layers_quantized=layers_quantized,
        effective_modes={k: sorted(v) for k, v in modes_seen.items()},
    )

    # Use local offline preprocessor from checkpoints/pi05_libero_int8_wo_all (ASCII-safe tokenizer path)
    prep_dir = ckpt_root / "pi05_libero_int8_wo_all"
    prep_src = str(prep_dir) if prep_dir.is_dir() else str(raw_dir)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        pretrained_path=prep_src,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    in_feats = getattr(policy.config, "input_features", {}) or {}
    agent_key, wrist_key = _select_image_keys(in_feats)
    state_candidates = [k for k in in_feats.keys() if "state" in k.lower()]
    state_key = state_candidates[0] if state_candidates else "observation.state"

    gc.collect()
    torch.cuda.empty_cache()
    return LoadedPolicyBundle(
        repo_id=str(raw_dir),
        policy_type="pi05",
        policy=policy,
        preprocess=preprocess,
        postprocess=postprocess,
        device=device,
        compute_dtype=compute_dtype,
        agent_image_key=agent_key,
        wrist_image_key=wrist_key,
        state_key=state_key,
        invert_gripper=False,
        quant_report=qreport,
        model_inspection=inspect_torch_vla(policy),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-RAM-spike 3.5B Pi0.5 QVLA per-module sensitivity audit.")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--plans", nargs="+", default=AUDIT_PLANS)
    parser.add_argument("--out-dir", type=str, default="results/pi05_sensitivity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", type=str, default=None, help="Internal: 'capture' or plan name")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_cache = out_dir / "libero10_samples.npz"
    ref_npy = out_dir / "ref_bf16.npy"
    parts_dir = out_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "pi05_quant_audit.json"

    if args.worker is None:
        if not obs_cache.is_file():
            rc = subprocess.call(
                [sys.executable, str(Path(__file__).resolve()), "--num-samples", str(args.num_samples), "--out-dir", str(out_dir), "--worker", "capture"]
            )
            if rc != 0:
                return rc

        rows: List[Dict[str, Any]] = []
        for idx, plan_name in enumerate(args.plans, start=1):
            pfile = parts_dir / f"{idx:02d}_{plan_name}.json"
            if pfile.is_file() and (plan_name != "bf16" or ref_npy.is_file()):
                print(f"[SKIP] {plan_name} already audited.", flush=True)
                rows.append(json.loads(pfile.read_text(encoding="utf-8")))
                continue
            rc = subprocess.call(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--num-samples", str(args.num_samples),
                    "--out-dir", str(out_dir),
                    "--seed", str(args.seed),
                    "--worker", plan_name,
                ]
            )
            if rc != 0:
                return rc
            rows.append(json.loads(pfile.read_text(encoding="utf-8")))
            time.sleep(2.5)

        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nPi0.5 (3.5B) QVLA sensitivity audit complete ({len(rows)} plans) -> {out_json}", flush=True)
        return 0

    if args.worker == "capture":
        _capture_real_libero10_samples(obs_cache, num_samples=args.num_samples)
        print(f"Captured {args.num_samples} real LIBERO-10 observations -> {obs_cache}", flush=True)
        return 0

    plan_name = args.worker
    import torch
    from edgevla_bench.quant.sensitivity import QuantSensitivityResult, _time_inference_calls, compute_action_error_metrics

    samples = _load_cached_samples(obs_cache)
    bundle = _load_pi05_streaming_to_cuda(plan_name)
    outputs, latencies_ms, peak_vram_mb = _time_inference_calls(
        lambda o: bundle.predict_action_chunk(o, convert_for_libero=True),
        samples,
        warmup=2,
        repeats=1,
        seed=args.seed,
    )
    arr = np.stack(outputs, axis=0)
    if plan_name == "bf16":
        np.save(ref_npy, arr)
        ref_list = outputs
    else:
        ref_arr = np.load(ref_npy)
        ref_list = [ref_arr[i] for i in range(len(ref_arr))]

    err = compute_action_error_metrics(ref_list, outputs)
    lat = np.asarray(latencies_ms, dtype=np.float64)
    qr = bundle.quant_report
    res = QuantSensitivityResult(
        plan_name=plan_name,
        description=qr.description,
        weight_mb_before=qr.before_mb,
        weight_mb_after=qr.after_mb,
        compression_ratio=qr.compression_ratio,
        peak_vram_mb=round(peak_vram_mb, 2),
        mean_latency_ms=round(float(np.mean(lat)), 2),
        p50_latency_ms=round(float(np.percentile(lat, 50)), 2),
        p95_latency_ms=round(float(np.percentile(lat, 95)), 2),
        p99_latency_ms=round(float(np.percentile(lat, 99)), 2),
        action_mse=round(err["mse"], 6),
        action_rmse=round(err["rmse"], 6),
        action_mae=round(err["mae"], 6),
        action_max_abs_err=round(err["max_abs"], 6),
        first_step_mae=round(err["first_step_mae"], 6),
        cosine_similarity=round(err["cos_sim"], 6),
        quant_report=qr.to_dict(),
    )
    idx = AUDIT_PLANS.index(plan_name) + 1 if plan_name in AUDIT_PLANS else 99
    pfile = parts_dir / f"{idx:02d}_{plan_name}.json"
    pfile.write_text(json.dumps(res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [Pi0.5 Audit] {plan_name:<22} | Wt={qr.after_mb:6.1f}MB ({qr.compression_ratio:.2f}x) | "
        f"VRAM={peak_vram_mb:6.1f}MB | GPU={res.mean_latency_ms:6.1f}ms | "
        f"RMSE={res.action_rmse:.5f} | MAE={res.action_mae:.5f} | Cos={res.cosine_similarity:.5f}",
        flush=True,
    )
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
