#!/usr/bin/env bash
# One-command Linux / AutoDL RTX 4090D setup for EdgeVLA-Bench.
# Preserves the server's pre-installed CUDA PyTorch and stores all caches/checkpoints on /root/autodl-tmp.
set -euo pipefail

# Enable AutoDL academic accelerator if present (speeds up GitHub & HuggingFace downloads)
if [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/5] Environment & GPU check ==="
python3 --version
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h / "$REPO_ROOT" || true

echo "=== [2/5] System EGL / OpenGL headless rendering libraries for MuJoCo ==="
if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq libegl1 libgl1 libgles2 libglew2.2 libosmesa6 libglfw3 patchelf git-lfs >/dev/null 2>&1 || true
fi

echo "=== [3/5] Configure caches inside workspace .cache (off / system disk) ==="
export CACHE_DIR="$REPO_ROOT/.cache"
mkdir -p "$CACHE_DIR"/{tmp,huggingface/hub,torch,nv_compute,numba,pip,libero}
export TMPDIR="$CACHE_DIR/tmp"
export HF_HOME="$CACHE_DIR/huggingface"
export HUGGINGFACE_HUB_CACHE="$CACHE_DIR/huggingface/hub"
export TORCH_HOME="$CACHE_DIR/torch"
export CUDA_CACHE_PATH="$CACHE_DIR/nv_compute"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export MUJOCO_GL=egl

echo "=== [4/5] Install EdgeVLA-Bench dependencies (preserving pre-installed PyTorch) ==="
# Freeze current torch/torchvision/triton so pip never downgrades or reinstalls the server CUDA stack
python3 - <<'PY' > /tmp/torch_pin.txt
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
cat /tmp/torch_pin.txt

pip install -q -c /tmp/torch_pin.txt \
  "mujoco>=3.2" "robosuite==1.4.0" "bddl==1.0.1" "hf-libero==0.1.6" \
  "dm-control>=1.0.23" "gym-aloha>=0.1.5" "imageio[ffmpeg]" \
  "lerobot==0.4.4" "sentencepiece>=0.2.0" "bitsandbytes>=0.45" "torchao" "pytest>=8.0"

# Install LeRobot's official OpenPi transformers branch (required for Pi0.5 AdaRMSNorm & SigLIP check)
python3 - <<'PY' || pip install -q --no-deps "git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"
from transformers.models.siglip.check import check_whether_transformers_replace_is_installed_correctly
assert check_whether_transformers_replace_is_installed_correctly()
print("OpenPi transformers patch already active!")
PY

pip install -q --no-deps -e .

echo "=== [5/5] Run unit tests & verify EGL MuJoCo rendering ==="
pytest -v tests
python3 - <<'PY'
import os
os.environ["MUJOCO_GL"] = "egl"
import edgevla_bench  # noqa: F401
from edgevla_bench.sim.aloha_compat import AlohaTaskEnv
env = AlohaTaskEnv("transfer_cube")
obs = env.reset(0, seed=42)
env.close()
print("Linux EGL MuJoCo OK! ALOHA obs shape:", obs.top_rgb.shape, "state:", obs.state.shape)
PY
echo "=== Cloud setup complete! ==="
