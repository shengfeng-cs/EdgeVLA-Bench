"""Windows-compatible MuJoCo + dm_control + gym-aloha (Bimanual 14-DoF, 50 Hz) environment adapter.

Handles Windows-specific dm_control/MuJoCo quirks cleanly:
  - Uses native Windows GLFW/WGL OpenGL rendering (never Linux-only EGL)
  - Patches `mujoco.MjModel.from_xml_path` on Windows so XML/STL/PNG assets stored under Unicode
    (CJK) directory paths load seamlessly via MuJoCo's in-memory `assets` VFS.
  - Exposes a clean observation & step API matching our unified EdgeVLA-Bench runner.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import numpy as np


ALOHA_TASKS: Dict[str, Dict[str, Any]] = {
    "transfer_cube": {
        "gym_id": "gym_aloha/AlohaTransferCube-v0",
        "description": "bimanual transfer red cube from right arm to left arm",
        "max_steps": 400,
        "control_freq_hz": 50.0,
        "default_model": "act_aloha_transfer",
    },
    "insertion": {
        "gym_id": "gym_aloha/AlohaInsertion-v0",
        "description": "bimanual precision peg insertion into socket",
        "max_steps": 400,
        "control_freq_hz": 50.0,
        "default_model": "act_aloha_insertion",
    },
}


def prepare_windows_dm_control_env() -> None:
    """Configure GLFW backend and Unicode-safe `mujoco.MjModel.from_xml_path` on Windows."""
    if sys.platform == "win32":
        if os.environ.get("MUJOCO_GL", "").lower() in ("egl", "osmesa"):
            os.environ["MUJOCO_GL"] = "glfw"
        os.environ.setdefault("MUJOCO_GL", "glfw")

        import mujoco

        if not getattr(mujoco.MjModel.from_xml_path, "_edgevla_unicode_path_patched", False):
            _orig_from_xml_path = mujoco.MjModel.from_xml_path
            _orig_from_xml_str = mujoco.MjModel.from_xml_string

            def _unicode_safe_from_xml_path(filename: str, assets=None):
                path_str = str(filename)
                if path_str.isascii():
                    return _orig_from_xml_path(path_str, assets) if assets is not None else _orig_from_xml_path(path_str)

                xml_file = Path(path_str)
                base_dir = xml_file.parent
                merged_assets = dict(assets) if assets is not None else {}
                # Preload all sibling/nested XML, mesh, and texture files into MuJoCo's in-memory VFS
                # keyed by relative POSIX path and basename so `<include>` and `<mesh>` resolve cleanly.
                for fpath in base_dir.rglob("*"):
                    if not fpath.is_file():
                        continue
                    rel_posix = fpath.relative_to(base_dir).as_posix()
                    data = fpath.read_bytes()
                    merged_assets.setdefault(rel_posix, data)
                    merged_assets.setdefault(fpath.name, data)
                xml_text = xml_file.read_text(encoding="utf-8")
                return _orig_from_xml_str(xml_text, merged_assets)

            _unicode_safe_from_xml_path._edgevla_unicode_path_patched = True  # type: ignore[attr-defined]
            mujoco.MjModel.from_xml_path = _unicode_safe_from_xml_path  # type: ignore[assignment]
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")


@dataclass
class FormattedAlohaObs:
    top_rgb: np.ndarray        # (480, 640, 3) uint8
    state: np.ndarray          # (14,) float32 bimanual joint positions
    task_description: str
    raw_obs: Dict[str, Any]


class AlohaTaskEnv:
    """Clean single-task gym-aloha (Bimanual 14-DoF, 50 Hz) MuJoCo wrapper."""

    def __init__(
        self,
        task_name: str = "transfer_cube",
        obs_type: str = "pixels_agent_pos",
    ) -> None:
        if task_name not in ALOHA_TASKS:
            raise ValueError(f"Unknown ALOHA task '{task_name}'. Available: {sorted(ALOHA_TASKS.keys())}")
        prepare_windows_dm_control_env()

        import gymnasium as gym
        import gym_aloha  # noqa: F401

        spec = ALOHA_TASKS[task_name]
        self.task_name = task_name
        self.gym_id = spec["gym_id"]
        self.task_description = spec["description"]
        self.max_steps = int(spec["max_steps"])
        self.control_freq_hz = float(spec["control_freq_hz"])
        self._env = gym.make(
            self.gym_id,
            obs_type=obs_type,
            render_mode="rgb_array",
            max_episode_steps=self.max_steps,
        )

    def _format(self, raw_obs: Dict[str, Any]) -> FormattedAlohaObs:
        pixels = raw_obs["pixels"]
        top_img = pixels["top"] if isinstance(pixels, dict) else pixels
        state = np.asarray(raw_obs["agent_pos"], dtype=np.float32)
        return FormattedAlohaObs(
            top_rgb=np.ascontiguousarray(top_img, dtype=np.uint8),
            state=state,
            task_description=self.task_description,
            raw_obs=raw_obs,
        )

    def reset(self, episode_idx: int = 0, seed: int = 0) -> FormattedAlohaObs:
        raw_obs, _info = self._env.reset(seed=int(seed + episode_idx))
        return self._format(raw_obs)

    def step(self, action: np.ndarray) -> Tuple[FormattedAlohaObs, float, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).reshape(-1)[:14]
        raw_obs, reward, terminated, truncated, info = self._env.step(act)
        info = dict(info or {})
        success = bool(info.get("is_success", False) or float(reward) >= 4.0)
        info["success"] = success
        done = bool(terminated or truncated or success)
        return self._format(raw_obs), float(reward), done, info

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass
