#!/usr/bin/env bash
# Configure and build the patched GPS (headless renderer by default).
#
#   scripts/build_gps.sh                 # gps_headless only (no X11/OpenGL needed)
#   scripts/build_gps.sh --viewer        # also the interactive viewer (needs X11 + OpenGL dev libs)
#   scripts/build_gps.sh --uncompressed  # full-precision Gaussians (GPS_DOF_NO_COMPRESSION=ON)
#   CUDA_ARCHS="86;89" scripts/build_gps.sh   # override the detected GPU architectures
#
# Output: build/gps/build/gps_headless (and build/gps/build/GaussianPointSplatting with --viewer)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VIEWER=OFF
UNCOMP=OFF
for a in "$@"; do
  case "$a" in
    --viewer) VIEWER=ON;;
    --uncompressed) UNCOMP=ON;;
    *) echo "unknown option $a"; exit 1;;
  esac
done
[ -d "$ROOT/build/gps" ] || "$ROOT/scripts/apply_patches.sh"

command -v nvcc >/dev/null || { echo "nvcc not found: conda activate gps (scripts/setup_envs.sh gps) or load CUDA"; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found"; exit 1; }
nvcc --version | tail -n 2
cmake --version | head -n 1

if [ -z "${CUDA_ARCHS:-}" ]; then
  CUDA_ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '.' | sort -u | paste -sd';' -)
  [ -n "$CUDA_ARCHS" ] || CUDA_ARCHS="75;86;89"
fi
echo "CUDA architectures: $CUDA_ARCHS"
BUILD="$ROOT/build/gps/build"
GEN=()
command -v ninja >/dev/null && GEN=(-G Ninja)
EXTRA=()
# conda-forge CUDA lives in $CONDA_PREFIX/targets/...; point FindCUDAToolkit at it
if [ -n "${CONDA_PREFIX:-}" ] && [ "$(command -v nvcc)" = "$CONDA_PREFIX/bin/nvcc" ]; then
  EXTRA+=(-DCUDAToolkit_ROOT="$CONDA_PREFIX")
fi
cmake -S "$ROOT/build/gps" -B "$BUILD" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release \
  -DGPS_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DGPS_BUILD_VIEWER=$VIEWER -DGPS_BUILD_HEADLESS=ON \
  -DGPS_DOF_NO_COMPRESSION=$UNCOMP "${EXTRA[@]}"
cmake --build "$BUILD" -j "$(nproc)"
ls -la "$BUILD"/gps_headless
