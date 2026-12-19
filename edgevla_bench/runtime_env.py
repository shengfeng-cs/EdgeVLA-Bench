"""Redirect all runtime caches and temp directories into the project workspace `.cache/` directory.

Prevents PyTorch/CUDA JIT, Numba, HuggingFace, Matplotlib, pip, and Python tempfile writes from
filling up the OS system drive.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / ".cache"


def configure_runtime_caches(cache_root: Path | None = None) -> Path:
    """Point all ML/simulation runtime caches and temp paths into `<repo>/.cache` on the project drive."""
    root = Path(cache_root) if cache_root is not None else CACHE_ROOT
    subdirs = {
        "tmp": root / "tmp",
        "hf": root / "huggingface",
        "hf_hub": root / "huggingface" / "hub",
        "torch": root / "torch",
        "cuda": root / "nv_compute",
        "numba": root / "numba",
        "mpl": root / "matplotlib",
        "pip": root / "pip",
        "libero_cfg": PROJECT_ROOT / ".libero",
    }
    for d in subdirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Override temp & cache env vars so subprocesses (workers, MuJoCo, CUDA, Numba) stay inside project .cache
    os.environ["TMP"] = str(subdirs["tmp"])
    os.environ["TEMP"] = str(subdirs["tmp"])
    os.environ["TMPDIR"] = str(subdirs["tmp"])
    tempfile.tempdir = str(subdirs["tmp"])

    os.environ["HF_HOME"] = str(subdirs["hf"])
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(subdirs["hf_hub"])
    os.environ["TORCH_HOME"] = str(subdirs["torch"])
    os.environ["CUDA_CACHE_PATH"] = str(subdirs["cuda"])
    os.environ["NUMBA_CACHE_DIR"] = str(subdirs["numba"])
    os.environ["MPLCONFIGDIR"] = str(subdirs["mpl"])
    os.environ["PIP_CACHE_DIR"] = str(subdirs["pip"])
    os.environ["LIBERO_CONFIG_PATH"] = str(subdirs["libero_cfg"])
    if sys.platform != "win32":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return root
