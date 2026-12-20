"""Unified LeRobot VLA policy adapter (SmolVLA, Pi0.5, Pi0) with VRAM capping and per-module quantization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from edgevla_bench.profiler.model_spec import inspect_torch_vla
from edgevla_bench.quant.engine import QuantizationReport, apply_quantization, load_prequantized_weights
from edgevla_bench.quant.schemes import PRESET_QUANT_PLANS, QuantizationPlan
from edgevla_bench.sim.aloha_compat import FormattedAlohaObs
from edgevla_bench.sim.libero_compat import FormattedLiberoObs, convert_lerobot_action_to_libero


SUPPORTED_PRESET_MODELS: Dict[str, Dict[str, Any]] = {
    "smolvla_libero": {
        "repo_id": "lerobot/smolvla_libero",
        "policy_type": "smolvla",
        "invert_gripper": False,
        "load_on_cpu_first": False,
    },
    "pi05_libero": {
        "repo_id": "lerobot/pi05_libero_finetuned",
        "policy_type": "pi05",
        "invert_gripper": False,
        "load_on_cpu_first": True,  # 3.5B BF16 (~7GB) -> quantize on CPU before moving to 8GB GPU!
    },
    "pi0_libero": {
        "repo_id": "lerobot/pi0_libero_finetuned",
        "policy_type": "pi0",
        "invert_gripper": False,
        "load_on_cpu_first": True,
    },
    "act_aloha_transfer": {
        "repo_id": "lerobot/act_aloha_sim_transfer_cube_human",
        "policy_type": "act",
        "invert_gripper": False,
        "load_on_cpu_first": False,
    },
    "act_aloha_insertion": {
        "repo_id": "lerobot/act_aloha_sim_insertion_human",
        "policy_type": "act",
        "invert_gripper": False,
        "load_on_cpu_first": False,
    },
}


def enforce_vram_limit(vram_limit_gb: Optional[float]) -> Optional[float]:
    """Optionally cap per-process CUDA memory fraction to emulate constrained edge devices (e.g. Orin Nano)."""
    if vram_limit_gb is None or not torch.cuda.is_available():
        return None
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    frac = min(1.0, max(0.1, vram_limit_gb / total_gb))
    torch.cuda.set_per_process_memory_fraction(frac, device=0)
    return round(frac * total_gb, 2)


def _select_image_keys(input_features: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Map agentview and wrist RGB frames onto the policy's exact expected visual keys."""
    vis_keys = [
        k for k in input_features.keys()
        if "image" in k.lower() and "empty" not in k.lower()
    ]
    if not vis_keys:
        return None, None
    agent_key = None
    wrist_key = None
    for k in vis_keys:
        low = k.lower()
        if any(tag in low for tag in ("wrist", "hand", "image2", "camera2", "cam_wrist")):
            wrist_key = k
        elif any(tag in low for tag in ("front", "agent", "top", "exterior", "camera1", "image")):
            if agent_key is None:
                agent_key = k
    # Deterministic fallback by sorted order
    remaining = [k for k in vis_keys if k not in (agent_key, wrist_key)]
    if agent_key is None and remaining:
        agent_key = remaining.pop(0)
    if wrist_key is None and remaining:
        wrist_key = remaining.pop(0)
    return agent_key, wrist_key


def _hwc_uint8_to_chw_float_tensor(img: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    # [H, W, C] -> [1, C, H, W]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device=device, dtype=torch.float32)


@dataclass
class LoadedPolicyBundle:
    repo_id: str
    policy_type: str
    policy: Any
    preprocess: Any
    postprocess: Any
    device: torch.device
    compute_dtype: torch.dtype
    agent_image_key: Optional[str]
    wrist_image_key: Optional[str]
    state_key: str
    invert_gripper: bool
    quant_report: QuantizationReport
    model_inspection: Dict[str, Any]

    def build_raw_batch(self, obs: Any) -> Dict[str, Any]:
        if isinstance(obs, FormattedAlohaObs):
            batch: Dict[str, Any] = {
                self.state_key: torch.from_numpy(obs.state).unsqueeze(0).to(device=self.device, dtype=torch.float32),
            }
            if self.agent_image_key is not None:
                batch[self.agent_image_key] = _hwc_uint8_to_chw_float_tensor(obs.top_rgb, self.device)
            return batch

        batch = {
            "task": [obs.task_description],
            self.state_key: torch.from_numpy(obs.state).unsqueeze(0).to(device=self.device, dtype=torch.float32),
        }
        if self.agent_image_key is not None:
            batch[self.agent_image_key] = _hwc_uint8_to_chw_float_tensor(obs.agentview_rgb, self.device)
        if self.wrist_image_key is not None:
            batch[self.wrist_image_key] = _hwc_uint8_to_chw_float_tensor(obs.wrist_rgb, self.device)
        return batch

    @torch.inference_mode()
    def predict_action_chunk(self, obs: FormattedLiberoObs, convert_for_libero: bool = True) -> np.ndarray:
        """Predict an entire action chunk `(chunk_size, action_dim)` for Sync/Async/RTC scheduling."""
        raw_batch = self.build_raw_batch(obs)
        proc_batch = self.preprocess(raw_batch) if self.preprocess is not None else raw_batch

        # PI0 / PI0.5 internally manage float32 image preprocessing + bfloat16 backbone;
        # wrapping them in autocast breaks resize_with_pad_torch's strict float32/uint8 check.
        use_autocast = (self.device.type == "cuda") and (self.policy_type == "smolvla")
        if hasattr(self.policy, "predict_action_chunk"):
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.compute_dtype,
                enabled=use_autocast,
            ):
                chunk_t = self.policy.predict_action_chunk(proc_batch)
        else:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.compute_dtype,
                enabled=use_autocast,
            ):
                chunk_t = self.policy.select_action(proc_batch)

        if self.postprocess is not None:
            # LeRobot postprocessor accepts either dict or tensor depending on version; handle both cleanly
            if isinstance(chunk_t, torch.Tensor):
                try:
                    out = self.postprocess(chunk_t)
                    if isinstance(out, dict) and "action" in out:
                        chunk_t = out["action"]
                    elif isinstance(out, torch.Tensor):
                        chunk_t = out
                except Exception:
                    out = self.postprocess({"action": chunk_t})
                    chunk_t = out["action"] if isinstance(out, dict) else out

        chunk_np = chunk_t.detach().float().cpu().numpy()
        if chunk_np.ndim == 3:
            chunk_np = chunk_np[0]
        elif chunk_np.ndim == 1:
            chunk_np = chunk_np[None, :]

        if convert_for_libero:
            chunk_np = np.stack(
                [convert_lerobot_action_to_libero(a, invert_gripper=self.invert_gripper) for a in chunk_np],
                axis=0,
            )
        return chunk_np.astype(np.float32)

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()


def load_pi05_safetensors_streaming(policy: Any, safetensors_path: Path) -> Dict[str, Any]:
    """Stream-load Pi0.5/Pi0 safetensors directly into CPU model parameters without doubling RAM.

    Also fixes LeRobot's strict=True failure on weight-tied `embed_tokens.weight` (safetensors only
    serializes `lm_head.weight` when tied, causing `PI05Policy.from_pretrained` to silently catch and
    return uninitialized weights).
    """
    from safetensors import safe_open

    # Use state_dict() so non-persistent buffers (e.g., RoPE inv_freq) are excluded automatically.
    target_map = policy.state_dict()

    loaded_keys: set[str] = set()
    unexpected_keys: list[str] = []

    with torch.no_grad():
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                target_key = key if key in target_map else (f"model.{key}" if f"model.{key}" in target_map else None)
                if target_key is None:
                    unexpected_keys.append(key)
                    continue
                tensor = f.get_tensor(key)
                dst = target_map[target_key]
                if dst.shape != tensor.shape:
                    raise ValueError(f"Shape mismatch for {target_key}: model={tuple(dst.shape)} vs file={tuple(tensor.shape)}")
                dst.copy_(tensor.to(dtype=dst.dtype))
                loaded_keys.add(target_key)

        # Explicitly materialize tied embed_tokens <- lm_head weights (omitted by safetensors)
        tied_pairs = [
            (
                "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
                "model.paligemma_with_expert.paligemma.lm_head.weight",
            ),
            (
                "model.paligemma_with_expert.gemma_expert.model.embed_tokens.weight",
                "model.paligemma_with_expert.gemma_expert.lm_head.weight",
            ),
        ]
        tied_restored: list[str] = []
        for dst_k, src_k in tied_pairs:
            if dst_k in target_map and dst_k not in loaded_keys and src_k in loaded_keys:
                if target_map[dst_k].data_ptr() != target_map[src_k].data_ptr():
                    target_map[dst_k].copy_(target_map[src_k])
                loaded_keys.add(dst_k)
                tied_restored.append(dst_k)

    missing_keys = [k for k in target_map.keys() if k not in loaded_keys]
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Pi0.5 state_dict verification failed! missing={missing_keys[:5]} ({len(missing_keys)}), "
            f"unexpected={unexpected_keys[:5]} ({len(unexpected_keys)})"
        )
    return {
        "loaded_tensors": len(loaded_keys),
        "tied_restored": tied_restored,
    }


def _resolve_policy_class(policy_type: str):
    if policy_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # type: ignore

        return SmolVLAPolicy
    if policy_type == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # type: ignore

        return PI05Policy
    if policy_type == "pi0":
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy  # type: ignore

        return PI0Policy
    if policy_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy  # type: ignore

        return ACTPolicy
    raise ValueError(f"Unsupported policy_type '{policy_type}'. Use 'smolvla', 'pi05', 'pi0', or 'act'.")


def load_lerobot_vla(
    model_key_or_repo: str = "smolvla_libero",
    quant_plan_name: str = "bf16",
    policy_type: Optional[str] = None,
    device_str: Optional[str] = None,
    vram_limit_gb: Optional[float] = None,
    denoising_steps: Optional[int] = None,
    invert_gripper: bool = False,
    compile_mode: Optional[str] = None,
) -> LoadedPolicyBundle:
    """Load a LeRobot VLA policy, apply per-module quantization (CPU-first when needed), and move to CUDA."""
    from lerobot.policies.factory import make_pre_post_processors  # type: ignore

    enforce_vram_limit(vram_limit_gb)

    preset = SUPPORTED_PRESET_MODELS.get(model_key_or_repo)
    prequant_dir: Optional[Path] = None
    if preset is not None:
        ckpt_root = Path(__file__).resolve().parents[2] / "checkpoints"
        # 1. Fastest path: check for pre-quantized compact checkpoint (e.g. checkpoints/pi05_libero_int8_wo_all)
        cand_pq = ckpt_root / f"{model_key_or_repo}_{quant_plan_name}"
        if cand_pq.is_dir() and (cand_pq / "quantized_state.pt").is_file():
            prequant_dir = cand_pq
            repo_id = str(cand_pq)
        # 2. Otherwise check for local raw safetensors checkpoint
        elif (ckpt_root / model_key_or_repo / "model.safetensors").is_file():
            repo_id = str(ckpt_root / model_key_or_repo)
        else:
            repo_id = preset["repo_id"]
        ptype = policy_type or preset["policy_type"]
        inv_grip = preset["invert_gripper"]
        cpu_first = preset["load_on_cpu_first"]
    else:
        cand_path = Path(model_key_or_repo)
        if cand_path.is_dir() and (cand_path / "quantized_state.pt").is_file():
            prequant_dir = cand_path
        repo_id = model_key_or_repo
        if policy_type is None:
            low = repo_id.lower()
            if "smolvla" in low:
                ptype = "smolvla"
            elif "pi05" in low:
                ptype = "pi05"
            elif "pi0" in low:
                ptype = "pi0"
            elif "act" in low:
                ptype = "act"
            else:
                raise ValueError("Specify --policy-type (smolvla | pi05 | pi0 | act) for custom HF repo_id.")
        else:
            ptype = policy_type
        inv_grip = invert_gripper
        cpu_first = ptype in ("pi05", "pi0")

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if ptype == "act" or device.type == "cpu":
        # ACT uses ResNet18 BatchNorm2d + standard MultiheadAttention; keep float32 compute while quantizing linears.
        compute_dtype = torch.float32
    else:
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    from lerobot.configs.policies import PreTrainedConfig  # type: ignore

    policy_cls = _resolve_policy_class(ptype)
    plan: QuantizationPlan = PRESET_QUANT_PLANS[quant_plan_name]

    cfg = PreTrainedConfig.from_pretrained(repo_id)
    # Pretrained VLA checkpoints already contain the trained VLM weights inside model.safetensors;
    # skipping the redundant base-VLM download avoids ~1-5 GB unnecessary traffic and speeds up reload.
    if hasattr(cfg, "load_vlm_weights"):
        cfg.load_vlm_weights = False
    # For ACT checkpoints, full ResNet backbone weights are already inside model.safetensors;
    # clearing pretrained_backbone_weights avoids offline torchvision ImageNet download failures.
    if hasattr(cfg, "pretrained_backbone_weights"):
        cfg.pretrained_backbone_weights = None
    # Disable torch.compile on Windows (no Triton backend) and during quantized eager inference.
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False
    if denoising_steps is not None:
        if hasattr(cfg, "num_inference_steps"):
            cfg.num_inference_steps = int(denoising_steps)
        elif hasattr(cfg, "num_steps"):
            cfg.num_steps = int(denoising_steps)

    if prequant_dir is not None:
        # Zero-RAM meta skeleton + mmap loading: drops peak CPU/pagefile commit from ~16 GB to < 0.8 GB!
        try:
            cfg.device = "meta"
            with torch.device("meta"):
                policy = policy_cls(cfg)
            qreport = load_prequantized_weights(
                policy,
                plan=plan,
                save_dir=prequant_dir,
                device=device,
                compute_dtype=compute_dtype,
            )
            cfg.device = str(device)
        except Exception:
            cfg.device = "cpu"
            policy = policy_cls(cfg)
            qreport = load_prequantized_weights(
                policy,
                plan=plan,
                save_dir=prequant_dir,
                device=device,
                compute_dtype=compute_dtype,
            )
            cfg.device = str(device)
    else:
        # On 8GB GPUs keep 3.5B+ models on CPU during initial load so INT4/INT8 quantization
        # runs before moving to CUDA. On 16GB+ GPUs (e.g. RTX 4090D 24GB), load directly onto CUDA
        # so native GPU quantization backends (TorchAO INT4 TinyGEMM, FP8, bitsandbytes NF4) run natively!
        gpu_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if device.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )
        effective_cpu_first = cpu_first and (gpu_gb < 15.0)
        cfg.device = "cpu" if effective_cpu_first else str(device)
        local_st = Path(repo_id) / "model.safetensors"
        if ptype in ("pi05", "pi0") and local_st.is_file():
            policy = policy_cls(cfg)
            load_pi05_safetensors_streaming(policy, local_st)
        else:
            policy = policy_cls.from_pretrained(repo_id, config=cfg)

        if device.type == "cuda" and ptype not in ("pi05", "pi0"):
            policy = policy.to(dtype=compute_dtype)

        if not effective_cpu_first:
            policy = policy.to(device)
            qreport = apply_quantization(policy, plan, compute_dtype=compute_dtype)
        else:
            qreport = apply_quantization(policy, plan, compute_dtype=compute_dtype)
            policy = policy.to(device)

    # Edge VRAM optimization for 8GB GPUs on Pi0 / Pi0.5: Flow-Matching inference never calls
    # `lm_head`, so on constrained GPUs (< 15 GB) move untied non-TorchAO `lm_head` to CPU
    # to reclaim ~400-750 MB VRAM. Skip on 16GB+ GPUs (e.g. RTX 4090D) and never move tied
    # `embed_tokens` weights or TorchAO tensor subclasses off CUDA!
    gpu_gb_now = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    if ptype in ("pi05", "pi0") and device.type == "cuda" and gpu_gb_now < 15.0:
        pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
        if pwe is not None:
            for sub in (getattr(pwe, "paligemma", None), getattr(pwe, "gemma_expert", None)):
                lm_head = getattr(sub, "lm_head", None)
                if lm_head is None:
                    continue
                # Never offload if tied to active embed_tokens (would move embed_tokens to CPU!)
                emb = getattr(getattr(sub, "model", None), "embed_tokens", None) or getattr(
                    getattr(getattr(sub, "model", None), "language_model", None), "embed_tokens", None
                )
                lm_w = getattr(lm_head, "weight", None)
                emb_w = getattr(emb, "weight", None) if emb is not None else None
                if (
                    isinstance(lm_w, torch.Tensor)
                    and isinstance(emb_w, torch.Tensor)
                    and lm_w.data_ptr() == emb_w.data_ptr()
                ):
                    continue
                try:
                    lm_head.to("cpu")
                except Exception:
                    pass
            torch.cuda.empty_cache()

    policy.eval()

    # Optional Linux Triton / CUDA-Graph compilation for true fused-kernel inference acceleration
    if compile_mode and device.type == "cuda":
        try:
            inner_model = getattr(policy, "model", None)
            if inner_model is not None and hasattr(inner_model, "denoise_step"):
                # PyTorch 2.12 Inductor fuses Pi0/Pi0.5 eager attention into memory-efficient SDPA,
                # which requires attention bias dtype == query dtype (bfloat16). LeRobot's
                # `_prepare_attention_masks_4d` emits float32 (-2.38e38), which safely converts to
                # bfloat16 (identical 8-bit exponent range) so fused SDPA + CUDA Graphs succeed!
                if compute_dtype == torch.bfloat16 and hasattr(inner_model, "_prepare_attention_masks_4d"):
                    _orig_prep_mask = inner_model._prepare_attention_masks_4d

                    def _bf16_prep_mask(att_2d_masks):
                        return _orig_prep_mask(att_2d_masks).to(dtype=torch.bfloat16)

                    inner_model._prepare_attention_masks_4d = _bf16_prep_mask
                inner_model.denoise_step = torch.compile(inner_model.denoise_step, mode=compile_mode)
            elif inner_model is not None:
                policy.model = torch.compile(inner_model, mode=compile_mode)
        except Exception as exc:
            print(f"[WARN] torch.compile(mode={compile_mode}) skipped: {exc}", flush=True)

    try:
        preprocess, postprocess = make_pre_post_processors(
            policy.config,
            pretrained_path=repo_id,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
    except TypeError:
        preprocess, postprocess = make_pre_post_processors(policy.config, pretrained_path=repo_id)

    in_feats = getattr(policy.config, "input_features", {}) or {}
    agent_key, wrist_key = _select_image_keys(in_feats)
    state_candidates = [k for k in in_feats.keys() if "state" in k.lower()]
    state_key = state_candidates[0] if state_candidates else "observation.state"

    inspection = inspect_torch_vla(policy)
    return LoadedPolicyBundle(
        repo_id=repo_id,
        policy_type=ptype,
        policy=policy,
        preprocess=preprocess,
        postprocess=postprocess,
        device=device,
        compute_dtype=compute_dtype,
        agent_image_key=agent_key,
        wrist_image_key=wrist_key,
        state_key=state_key,
        invert_gripper=inv_grip,
        quant_report=qreport,
        model_inspection=inspection,
    )
