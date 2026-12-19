"""VLA architecture specifications and live PyTorch model parameter inspector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_MODEL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "model_profiles.yaml"


@dataclass(frozen=True)
class VisionSpec:
    name: str
    params_m: float
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    patch_size: int
    tokens_per_image: int
    projected_tokens_per_image: int


@dataclass(frozen=True)
class VLMSpec:
    name: str
    params_m: float
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int


@dataclass(frozen=True)
class ActionExpertSpec:
    name: str
    params_m: float
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int


@dataclass(frozen=True)
class VLAModelSpec:
    key: str
    display_name: str
    hf_repo_id: str
    action_head_type: str  # "flow_matching" | "autoregressive"
    num_cameras: int
    image_size: int
    prompt_tokens: int
    control_freq_hz: float
    chunk_size: int
    action_dim: int
    denoising_steps: int
    vision: VisionSpec
    vlm: VLMSpec
    action_expert: ActionExpertSpec

    @property
    def total_params_m(self) -> float:
        return self.vision.params_m + self.vlm.params_m + self.action_expert.params_m

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_params_m"] = round(self.total_params_m, 2)
        return d


def load_model_profiles(config_path: Path | str | None = None) -> Dict[str, VLAModelSpec]:
    path = Path(config_path) if config_path else DEFAULT_MODEL_CONFIG
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    models: Dict[str, VLAModelSpec] = {}
    for key, cfg in raw["models"].items():
        models[key] = VLAModelSpec(
            key=key,
            display_name=cfg["display_name"],
            hf_repo_id=cfg["hf_repo_id"],
            action_head_type=cfg["action_head_type"],
            num_cameras=cfg["num_cameras"],
            image_size=cfg["image_size"],
            prompt_tokens=cfg["prompt_tokens"],
            control_freq_hz=cfg["control_freq_hz"],
            chunk_size=cfg["chunk_size"],
            action_dim=cfg["action_dim"],
            denoising_steps=cfg["denoising_steps"],
            vision=VisionSpec(**cfg["vision"]),
            vlm=VLMSpec(**cfg["vlm"]),
            action_expert=ActionExpertSpec(**cfg["action_expert"]),
        )
    return models


def classify_vla_module_name(name: str) -> str:
    """Classify a PyTorch module/parameter path into vision, vlm, action_expert, or other."""
    low = name.lower()
    if any(k in low for k in ("vision_model", "vision_tower", "visual", "siglip", "vit", "connector", "multi_modal_projector", "backbone", "encoder_img_feat")):
        return "vision"
    if any(k in low for k in ("action_expert", "lm_expert", "gemma_expert", "action_in_proj", "action_out_proj", "action_time", "action_head", "state_proj", "time_mlp", "decoder")):
        return "action_expert"
    if any(k in low for k in ("text_model", "language_model", "vlm", "paligemma", "lm_head", "embed_tokens", "encoder", "vae", "layers")):
        return "vlm"
    return "other"


def inspect_torch_vla(model: Any) -> Dict[str, Any]:
    """Inspect a live PyTorch VLA policy and report per-component parameter counts and memory."""
    group_params: Dict[str, int] = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}
    group_bytes: Dict[str, int] = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}
    group_linears: Dict[str, int] = {"vision": 0, "vlm": 0, "action_expert": 0, "other": 0}

    for name, param in model.named_parameters():
        group = classify_vla_module_name(name)
        n = param.numel()
        b = param.numel() * param.element_size()
        group_params[group] += n
        group_bytes[group] += b

    for name, mod in model.named_modules():
        cls_name = mod.__class__.__name__.lower()
        if "linear" in cls_name:
            group = classify_vla_module_name(name)
            group_linears[group] += 1

    total_params = sum(group_params.values())
    total_bytes = sum(group_bytes.values())
    return {
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
        "total_weight_mb": round(total_bytes / (1024 ** 2), 2),
        "by_group": {
            g: {
                "params_m": round(group_params[g] / 1e6, 2),
                "weight_mb": round(group_bytes[g] / (1024 ** 2), 2),
                "linear_layers": group_linears[g],
                "share_pct": round(100.0 * group_params[g] / max(1, total_params), 1),
            }
            for g in ("vision", "vlm", "action_expert", "other")
        },
    }
