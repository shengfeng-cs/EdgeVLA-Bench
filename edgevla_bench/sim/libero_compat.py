"""Windows-compatible MuJoCo + LIBERO environment adapter for LeRobot VLA policies.

Handles Windows-specific LIBERO pitfalls automatically:
  - Prevents interactive stdin hang on first LIBERO import by pre-writing ~/.libero/config.yaml
  - Uses native Windows GLFW/WGL offscreen rendering instead of Linux-only EGL
  - Applies PyTorch 2.6+ weights_only=False compatibility context when loading LIBERO .pruned_init states
  - Formats observations into canonical LeRobot LIBERO layout:
      * 180-degree rotated RGB frames (matching HuggingFaceVLA/lerobot LIBERO convention)
      * 8D state = [eef_pos(3), quat2axisangle(eef_quat)(3), gripper_qpos(2)]
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml


LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")

# Standard LIBERO wait steps for objects to settle after reset
DEFAULT_NUM_SETTLE_STEPS = 10

# Canonical max horizon per suite (matching LeRobot / OpenVLA LIBERO eval)
SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] quaternion (robosuite convention) to 3D axis-angle vector."""
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0, abs_tol=1e-10):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def prepare_windows_mujoco_env() -> None:
    """Configure MuJoCo OpenGL backend and robosuite Windows logging shim cleanly."""
    if sys.platform == "win32":
        # EGL is Linux-only; let MuJoCo/robosuite use native Windows GLFW/WGL context.
        if os.environ.get("MUJOCO_GL", "").lower() in ("egl", "osmesa"):
            os.environ["MUJOCO_GL"] = "glfw"
        os.environ.setdefault("MUJOCO_GL", "glfw")

        # robosuite 1.4.0 on Windows has two upstream bugs:
        #   1) log_utils.py hardcodes FileHandler("/tmp/robosuite.log"), failing on drives without \tmp
        #   2) binding_utils.py forces MUJOCO_GL="egl" when MUJOCO_GPU_RENDERING=True (even on Windows)
        #      and looks for mujoco.dll inside robosuite/utils/ instead of mujoco/.
        # Patch both cleanly at import time without modifying site-packages.
        if "robosuite.macros_private" not in sys.modules:
            import importlib.util
            import types

            shim = types.ModuleType("robosuite.macros_private")
            shim.FILE_LOGGING_LEVEL = None  # type: ignore[attr-defined]
            shim.CONSOLE_LOGGING_LEVEL = "WARNING"  # type: ignore[attr-defined]
            shim.MUJOCO_GPU_RENDERING = False  # type: ignore[attr-defined]
            sys.modules["robosuite.macros_private"] = shim

            # Pre-register robosuite.macros directly from file (without triggering robosuite/__init__.py)
            # so binding_utils.py and log_utils.py read Windows-safe flags immediately.
            rs_spec = importlib.util.find_spec("robosuite")
            if rs_spec and rs_spec.submodule_search_locations:
                macros_file = Path(list(rs_spec.submodule_search_locations)[0]) / "macros.py"
                if macros_file.exists():
                    m_spec = importlib.util.spec_from_file_location("robosuite.macros", str(macros_file))
                    if m_spec and m_spec.loader:
                        m_mod = importlib.util.module_from_spec(m_spec)
                        m_spec.loader.exec_module(m_mod)
                        m_mod.FILE_LOGGING_LEVEL = None  # type: ignore[attr-defined]
                        m_mod.CONSOLE_LOGGING_LEVEL = "WARNING"  # type: ignore[attr-defined]
                        m_mod.MUJOCO_GPU_RENDERING = False  # type: ignore[attr-defined]
                        sys.modules["robosuite.macros"] = m_mod

        import ctypes
        import mujoco

        if not getattr(ctypes.WinDLL, "_edgevla_mujoco_patched", False):
            _orig_windll = ctypes.WinDLL
            _real_mujoco_dll = os.path.join(os.path.dirname(mujoco.__file__), "mujoco.dll")

            def _patched_windll(name, *args, **kwargs):
                if isinstance(name, str) and name.replace("/", "\\").lower().endswith("robosuite\\utils\\mujoco.dll"):
                    if not os.path.exists(name) and os.path.exists(_real_mujoco_dll):
                        name = _real_mujoco_dll
                return _orig_windll(name, *args, **kwargs)

            _patched_windll._edgevla_mujoco_patched = True  # type: ignore[attr-defined]
            ctypes.WinDLL = _patched_windll  # type: ignore[assignment]

        # MuJoCo's Windows C++ fopen() cannot open UTF-8 paths containing non-ASCII / CJK characters.
        # Intercept MjModel.from_xml_string on Windows and preload any non-ASCII file="..." attributes
        # via Python's Unicode I/O into MuJoCo's native in-memory `assets` dict so XML loading works
        # under any Unicode directory.
        if not getattr(mujoco.MjModel.from_xml_string, "_edgevla_unicode_patched", False):
            import re

            _orig_from_xml = mujoco.MjModel.from_xml_string
            _file_attr_re = re.compile(r'file="([^"]+)"')

            def _unicode_safe_from_xml(xml: str, assets=None):
                merged_assets = dict(assets) if assets is not None else {}
                modified_xml = xml
                # Collect every referenced file path in XML
                replacements: Dict[str, str] = {}
                for idx, raw_path in enumerate(dict.fromkeys(_file_attr_re.findall(xml))):
                    if raw_path in merged_assets:
                        continue
                    # Only intercept paths containing non-ASCII characters
                    if raw_path.isascii():
                        continue
                    norm_path = Path(raw_path)
                    if norm_path.is_file():
                        # Use a clean ASCII virtual key with the same extension so MuJoCo's
                        # file-type detector (.stl / .obj / .png / .msh) works seamlessly.
                        ext = norm_path.suffix.lower()
                        vfs_key = f"edgevla_asset_{idx}_{abs(hash(raw_path)) & 0xFFFFFF:06x}{ext}"
                        merged_assets[vfs_key] = norm_path.read_bytes()
                        replacements[raw_path] = vfs_key
                for old_p, new_k in replacements.items():
                    modified_xml = modified_xml.replace(f'file="{old_p}"', f'file="{new_k}"')
                return _orig_from_xml(modified_xml, merged_assets if merged_assets else None)

            _unicode_safe_from_xml._edgevla_unicode_patched = True  # type: ignore[attr-defined]
            mujoco.MjModel.from_xml_string = _unicode_safe_from_xml  # type: ignore[assignment]
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")


def ensure_libero_config_yaml() -> Optional[Path]:
    """Pre-create LIBERO config.yaml so importing `libero` never blocks on stdin or Windows os.link()."""
    default_dir = Path(__file__).resolve().parents[2] / ".libero"
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", str(default_dir)))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    config_file = config_dir / "config.yaml"
    if config_file.exists():
        return config_file

    # Locate installed libero package root without triggering libero.libero.__init__ side effects
    import importlib.util

    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        return None
    pkg_root = Path(list(spec.submodule_search_locations)[0])
    inner_root = pkg_root / "libero"
    if not inner_root.exists():
        inner_root = pkg_root

    project_root = Path(__file__).resolve().parents[2]
    local_cached_assets = project_root / ".cache" / "libero" / "assets"
    home_cached_assets = Path.home() / ".cache" / "libero" / "assets"
    if local_cached_assets.exists():
        assets_dir = local_cached_assets
    elif home_cached_assets.exists():
        assets_dir = home_cached_assets
    else:
        assets_dir = inner_root / "assets"
    cfg = {
        "benchmark_root": str(inner_root),
        "bddl_files": str(inner_root / "bddl_files"),
        "init_states": str(inner_root / "init_files"),
        "datasets": str(config_dir / "datasets"),
        "assets": str(assets_dir),
    }
    config_dir.mkdir(parents=True, exist_ok=True)
    with config_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return config_file


def _bind_local_libero_assets() -> None:
    """Point hf-libero's internal `_assets_path_cache` to `<repo>/.cache/libero/assets` (off C:)."""
    import libero.libero as libero_pkg  # type: ignore

    local_cached_assets = Path(__file__).resolve().parents[2] / ".cache" / "libero" / "assets"
    if local_cached_assets.exists():
        libero_pkg._assets_path_cache = str(local_cached_assets)  # type: ignore[attr-defined]


@contextmanager
def _torch_load_allow_pickle():
    """Temporarily set torch.load(..., weights_only=False) for LIBERO init_state files on PyTorch >=2.6."""
    import torch

    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _patched_load  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.load = orig_load  # type: ignore[assignment]


@dataclass
class FormattedLiberoObs:
    agentview_rgb: np.ndarray   # (H, W, 3) uint8, 180-deg rotated
    wrist_rgb: np.ndarray       # (H, W, 3) uint8, 180-deg rotated
    state: np.ndarray           # (8,) float32: [eef_pos(3), axis_angle(3), gripper_qpos(2)]
    task_description: str
    raw_obs: Dict[str, Any]


def format_libero_obs(raw_obs: Dict[str, Any], task_description: str) -> FormattedLiberoObs:
    """Convert raw robosuite/LIBERO obs dict to canonical LeRobot LIBERO format."""
    # Rotate 180 degrees to match LeRobot / OpenVLA LIBERO datasets
    agentview = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1])
    eef_pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32)
    eef_aa = quat2axisangle(raw_obs["robot0_eef_quat"])
    gripper = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32)
    state = np.concatenate([eef_pos, eef_aa, gripper], axis=0).astype(np.float32)
    return FormattedLiberoObs(
        agentview_rgb=agentview,
        wrist_rgb=wrist,
        state=state,
        task_description=task_description,
        raw_obs=raw_obs,
    )


def convert_lerobot_action_to_libero(action: np.ndarray, invert_gripper: bool = False) -> np.ndarray:
    """Normalize policy action to robosuite OSC_POSE [-1, 1] contract.

    LeRobot LIBERO checkpoints (e.g., lerobot/smolvla_libero, lerobot/pi05_libero_finetuned)
    already output actions in robosuite's native [-1, 1] convention (identity env postprocessor),
    so `invert_gripper` defaults to False. Set True only for OpenVLA-style [0, 1] checkpoints.
    """
    act = np.asarray(action, dtype=np.float64).copy()
    if act.shape[-1] > 7:
        act = act[:7]
    act[:7] = np.clip(act[:7], -1.0, 1.0)
    if invert_gripper:
        g = float(act[6])
        if 0.0 <= g <= 1.0:
            g = 2.0 * g - 1.0
        act[6] = -(-1.0 if g < 0.0 else 1.0)
    return act


class LiberoTaskEnv:
    """Clean single-task LIBERO MuJoCo wrapper with deterministic init states and Windows safety."""

    def __init__(
        self,
        suite_name: str = "libero_spatial",
        task_id: int = 0,
        camera_height: int = 256,
        camera_width: int = 256,
        settle_steps: int = DEFAULT_NUM_SETTLE_STEPS,
    ) -> None:
        prepare_windows_mujoco_env()
        ensure_libero_config_yaml()
        _bind_local_libero_assets()

        from libero.libero import benchmark, get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore

        self.suite_name = suite_name
        self.task_id = task_id
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.settle_steps = settle_steps
        self.max_steps = SUITE_MAX_STEPS.get(suite_name, 300)

        bench_dict = benchmark.get_benchmark_dict()
        if suite_name not in bench_dict:
            raise ValueError(f"Unknown LIBERO suite '{suite_name}'. Available: {sorted(bench_dict.keys())}")
        self.task_suite = bench_dict[suite_name]()
        self.task = self.task_suite.get_task(task_id)
        self.task_name = self.task.name
        self.task_description = self.task.language
        with _torch_load_allow_pickle():
            self.init_states = self.task_suite.get_task_init_states(task_id)

        bddl_path = os.path.join(
            get_libero_path("bddl_files"),
            self.task.problem_folder,
            self.task.bddl_file,
        )
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=camera_height,
            camera_widths=camera_width,
        )

    @property
    def num_init_states(self) -> int:
        return len(self.init_states)

    def reset(self, episode_idx: int = 0, seed: int = 0) -> FormattedLiberoObs:
        self._env.seed(seed + episode_idx)
        self._env.reset()
        init_state = self.init_states[episode_idx % len(self.init_states)]
        raw_obs = self._env.set_init_state(init_state)
        dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(self.settle_steps):
            raw_obs, _, _, _ = self._env.step(dummy_action)
        return format_libero_obs(raw_obs, self.task_description)

    def step(self, action: np.ndarray) -> Tuple[FormattedLiberoObs, float, bool, Dict[str, Any]]:
        raw_obs, reward, done, info = self._env.step(action)
        success = bool(self._env.check_success())
        info = dict(info or {})
        info["success"] = success
        if success:
            done = True
        return format_libero_obs(raw_obs, self.task_description), float(reward), bool(done), info

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass


def list_libero_tasks(suite_name: str = "libero_spatial") -> List[Dict[str, Any]]:
    """List task IDs and language prompts for a LIBERO suite."""
    prepare_windows_mujoco_env()
    ensure_libero_config_yaml()
    _bind_local_libero_assets()
    from libero.libero import benchmark  # type: ignore

    suite = benchmark.get_benchmark_dict()[suite_name]()
    tasks = []
    for i in range(suite.n_tasks):
        t = suite.get_task(i)
        tasks.append({"task_id": i, "name": t.name, "language": t.language})
    return tasks
