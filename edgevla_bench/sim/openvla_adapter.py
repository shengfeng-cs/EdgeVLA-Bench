"""OpenVLA-7B (Autoregressive Vision-Language-Action) adapter for EdgeVLA-Bench on 24GB+ GPUs.

Enables direct apples-to-apples closed-loop comparison of the 7B Autoregressive paradigm
(`openvla/openvla-7b-finetuned-libero-10` / `libero-spatial`) against Flow-Matching VLAs
(SmolVLA-450M, Pi0.5-3.5B) and non-VLM ACT-52M under identical MuJoCo/LIBERO stress tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image
import torch

from edgevla_bench.profiler.model_spec import inspect_torch_vla
from edgevla_bench.quant.engine import QuantizationReport, apply_quantization
from edgevla_bench.quant.schemes import PRESET_QUANT_PLANS
from edgevla_bench.sim.libero_compat import FormattedLiberoObs, convert_lerobot_action_to_libero


SUPPORTED_OPENVLA_REPOS: Dict[str, Dict[str, str]] = {
    "openvla_libero_10": {
        "repo_id": "openvla/openvla-7b-finetuned-libero-10",
        "unnorm_key": "libero_10",
    },
    "openvla_libero_spatial": {
        "repo_id": "openvla/openvla-7b-finetuned-libero-spatial",
        "unnorm_key": "libero_spatial",
    },
}


@dataclass
class LoadedOpenVLABundle:
    repo_id: str
    policy_type: str
    model: Any
    processor: Any
    device: torch.device
    compute_dtype: torch.dtype
    unnorm_key: str
    quant_report: QuantizationReport
    model_inspection: Dict[str, Any]

    @torch.inference_mode()
    def predict_action_chunk(self, obs: FormattedLiberoObs, convert_for_libero: bool = True) -> np.ndarray:
        """Autoregressively decode a single 7-DoF action `(1, 7)` matching official OpenVLA LIBERO eval."""
        img = Image.fromarray(obs.agentview_rgb)
        # Official OpenVLA LIBERO checkpoints were trained with random crop (area=0.9),
        # so official evaluation applies a central area=0.9 crop before 224x224 resize.
        w, h = img.size
        crop_side = float(0.9 ** 0.5)
        cw, ch = int(round(w * crop_side)), int(round(h * crop_side))
        left, top = (w - cw) // 2, (h - ch) // 2
        img = img.crop((left, top, left + cw, top + ch)).resize((224, 224), Image.Resampling.BILINEAR)
        prompt = f"In: What action should the robot take to {obs.task_description.lower()}?\nOut:"
        inputs = self.processor(prompt, img).to(self.device, dtype=self.compute_dtype)
        action = self.model.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        act_np = np.asarray(action, dtype=np.float32).reshape(-1)[:7]
        if convert_for_libero:
            act_np = convert_lerobot_action_to_libero(act_np, invert_gripper=True).astype(np.float32)
        return act_np[None, :]

    def reset(self) -> None:
        return None


def load_openvla(
    model_key_or_repo: str = "openvla_libero_10",
    quant_plan_name: str = "bf16",
    unnorm_key: Optional[str] = None,
    device_str: Optional[str] = None,
) -> LoadedOpenVLABundle:
    """Load OpenVLA-7B (local checkpoint or HF repo) and apply optional quantization plan."""
    from transformers import AutoModelForVision2Seq, AutoProcessor  # type: ignore

    preset = SUPPORTED_OPENVLA_REPOS.get(model_key_or_repo)
    ckpt_root = Path(__file__).resolve().parents[2] / "checkpoints"
    if preset is not None:
        local_dir = ckpt_root / model_key_or_repo
        repo_id = str(local_dir) if (local_dir / "config.json").is_file() else preset["repo_id"]
        ukey = unnorm_key or preset["unnorm_key"]
    else:
        repo_id = model_key_or_repo
        ukey = unnorm_key or ("libero_10" if "10" in repo_id else "libero_spatial")

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    compute_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    plan = PRESET_QUANT_PLANS[quant_plan_name]

    processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)

    # Support native bitsandbytes 4-bit NF4 loading via HF BitsAndBytesConfig:
    # - `bnb_nf4_all`: quantizes vision + projector + LLM to 4-bit NF4
    # - `mixed_vit16_vlm4_act8`: QVLA heterogeneous precision — keeps vision_backbone (DINOv2+SigLIP),
    #   projector, and discrete action lm_head in BF16 while quantizing all 32 Llama-2 7B layers to NF4.
    if quant_plan_name in ("bnb_nf4_all", "mixed_vit16_vlm4_act8") and device.type == "cuda":
        from transformers import BitsAndBytesConfig  # type: ignore

        skip_mods = (
            ["vision_backbone", "projector", "lm_head"]
            if quant_plan_name == "mixed_vit16_vlm4_act8"
            else ["lm_head"]
        )
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip_mods,
        )
        model = AutoModelForVision2Seq.from_pretrained(
            repo_id,
            torch_dtype=compute_dtype,
            quantization_config=bnb_cfg,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        after_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
        qreport = QuantizationReport(
            plan_name=quant_plan_name,
            description=(
                "QVLA Heterogeneous BF16 Vision+Projector+Head / CUDA NF4 Llama-2 7B (OpenVLA-7B)"
                if quant_plan_name == "mixed_vit16_vlm4_act8"
                else "Uniform bitsandbytes NF4 4-bit quantization (OpenVLA-7B)"
            ),
            before_mb=14300.0,
            after_mb=round(after_mb, 2),
            compression_ratio=round(14300.0 / max(1.0, after_mb), 3),
            by_group_before_mb={},
            by_group_after_mb={},
            layers_quantized={"vlm": 224},
            effective_modes={
                "vision": ["bf16"] if quant_plan_name == "mixed_vit16_vlm4_act8" else ["bnb_nf4"],
                "vlm": ["bnb_nf4"],
                "action_expert": ["bf16"],
            },
        )
    else:
        model = AutoModelForVision2Seq.from_pretrained(
            repo_id,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        # Keep unnorm key valid (handle `_no_noops` naming convention used in OpenVLA LIBERO checkpoints)
        model = model.to(device)
        qreport = apply_quantization(model, plan, compute_dtype=compute_dtype)

    # Resolve exact dataset norm_stats key (OpenVLA LIBERO checkpoints often append `_no_noops`)
    norm_stats = getattr(model, "norm_stats", {}) or {}
    if ukey not in norm_stats and f"{ukey}_no_noops" in norm_stats:
        ukey = f"{ukey}_no_noops"
    elif ukey not in norm_stats and norm_stats:
        ukey = next(iter(norm_stats.keys()))

    model.eval()
    return LoadedOpenVLABundle(
        repo_id=repo_id,
        policy_type="openvla_ar",
        model=model,
        processor=processor,
        device=device,
        compute_dtype=compute_dtype,
        unnorm_key=ukey,
        quant_report=qreport,
        model_inspection=inspect_torch_vla(model),
    )
