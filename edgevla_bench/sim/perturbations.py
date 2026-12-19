"""Visual perturbation pipeline to expose ViT quantization fragility on clean MuJoCo renders."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
from typing import Dict, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class VisualPerturbationConfig:
    name: str
    brightness_jitter: float = 0.0   # fractional +/- delta around 1.0
    contrast_jitter: float = 0.0     # fractional +/- delta around 1.0
    color_tint: float = 0.0          # fractional per-channel RGB gain +/- delta
    gaussian_noise_std: float = 0.0  # pixel std in [0, 255]
    blur_radius: float = 0.0         # PIL GaussianBlur radius
    jpeg_quality: Optional[int] = None  # simulate compressed edge camera stream

    def to_dict(self) -> dict:
        return asdict(self)


PRESET_PERTURBATIONS: Dict[str, VisualPerturbationConfig] = {
    "none": VisualPerturbationConfig("none"),
    "light": VisualPerturbationConfig(
        name="light",
        brightness_jitter=0.12,
        contrast_jitter=0.10,
        color_tint=0.05,
        gaussian_noise_std=6.0,
        blur_radius=0.0,
        jpeg_quality=None,
    ),
    "medium": VisualPerturbationConfig(
        name="medium",
        brightness_jitter=0.22,
        contrast_jitter=0.18,
        color_tint=0.10,
        gaussian_noise_std=12.0,
        blur_radius=1.0,
        jpeg_quality=70,
    ),
    "heavy": VisualPerturbationConfig(
        name="heavy",
        brightness_jitter=0.32,
        contrast_jitter=0.25,
        color_tint=0.15,
        gaussian_noise_std=18.0,
        blur_radius=1.5,
        jpeg_quality=45,
    ),
}


class VisualPerturber:
    """Applies reproducible domain perturbations to MuJoCo uint8 HWC RGB frames."""

    def __init__(self, config: VisualPerturbationConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        # Episode-level lighting/tint drift stays consistent within an episode, while sensor noise varies per frame.
        self._ep_brightness = 1.0
        self._ep_contrast = 1.0
        self._ep_rgb_gain = np.ones(3, dtype=np.float32)
        self.reset_episode()

    def reset_episode(self, episode_seed: Optional[int] = None) -> None:
        if episode_seed is not None:
            self.rng = np.random.default_rng(episode_seed)
        c = self.config
        self._ep_brightness = float(1.0 + self.rng.uniform(-c.brightness_jitter, c.brightness_jitter))
        self._ep_contrast = float(1.0 + self.rng.uniform(-c.contrast_jitter, c.contrast_jitter))
        if c.color_tint > 0:
            self._ep_rgb_gain = (1.0 + self.rng.uniform(-c.color_tint, c.color_tint, size=3)).astype(np.float32)
        else:
            self._ep_rgb_gain = np.ones(3, dtype=np.float32)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if self.config.name == "none":
            return image
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)

        pil_img = Image.fromarray(arr)
        if self.config.brightness_jitter > 0:
            pil_img = ImageEnhance.Brightness(pil_img).enhance(self._ep_brightness)
        if self.config.contrast_jitter > 0:
            pil_img = ImageEnhance.Contrast(pil_img).enhance(self._ep_contrast)
        if self.config.blur_radius > 0:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=self.config.blur_radius))
        if self.config.jpeg_quality is not None:
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=int(self.config.jpeg_quality))
            buf.seek(0)
            pil_img = Image.open(buf).convert("RGB")

        out = np.asarray(pil_img, dtype=np.float32)
        if self.config.color_tint > 0:
            out = out * self._ep_rgb_gain[None, None, :]
        if self.config.gaussian_noise_std > 0:
            out = out + self.rng.normal(0.0, self.config.gaussian_noise_std, size=out.shape).astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)
