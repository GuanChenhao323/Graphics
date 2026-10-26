#!/usr/bin/env bash
# Create the two conda environments used by the project.
#
#   gps    : build environment for the CUDA renderer (CMake >= 3.27, CUDA toolkit 12.x, GCC <= 13)
#   gpsref : Python environment for the reference renderer and evaluation (torch + gsplat)
#
#   scripts/setup_envs.sh            # both
#   scripts/setup_envs.sh gps        # only the build env
#   scripts/setup_envs.sh gpsref     # only the Python env
#
# If the machine already has nvcc >= 12.0 and cmake >= 3.27 you can skip `gps`
# and build with the system toolchain (scripts/build_gps.sh checks for both).
set -euo pipefail
WHICH="${1:-all}"
command -v conda >/dev/null || { echo "conda not found (install miniforge first)"; exit 1; }
eval "$(conda shell.bash hook)"

if [ "$WHICH" = all ] || [ "$WHICH" = gps ]; then
  if ! conda env list | grep -qE '^gps\s'; then
    # conda-forge CUDA 12.6 toolchain (nvcc, cudart, cuBLAS, Thrust/CUB) + a GCC that nvcc 12.6 accepts
    conda create -y -n gps -c conda-forge \
      cuda-version=12.6 cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev cuda-profiler-api \
      "cmake>=3.27" ninja make "gxx_linux-64=12.*" "gcc_linux-64=12.*"
  fi
  echo "[gps] ready: conda activate gps"
fi

if [ "$WHICH" = all ] || [ "$WHICH" = gpsref ]; then
  if ! conda env list | grep -qE '^gpsref\s'; then
    conda create -y -n gpsref python=3.10
  fi
  conda activate gpsref
  # torch with CUDA 12.4 wheels works with any driver >= 550; adjust if the driver is older
  pip install --upgrade pip
  pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
  # prebuilt gsplat wheel matching torch 2.4 / cu124; falls back to the source package (JIT build)
  pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124 || pip install gsplat
  pip install numpy scipy matplotlib pyyaml scikit-image imageio pillow lpips flip-evaluator
  python - <<'PY'
import torch, gsplat
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("gsplat", gsplat.__version__)
PY
  echo "[gpsref] ready: conda activate gpsref"
fi
