#!/usr/bin/env bash
# Week-1 go/no-go tests T1-T4 on the GPU server (T3 is CPU-only, see scripts/check_cpu.sh).
#
# Prerequisites
#   conda activate gpsref                      (python env with torch + gsplat; scripts/setup_envs.sh)
#   build/gps/build/gps_headless exists        (scripts/build_gps.sh, in the `gps` env or with system CUDA)
#   data/models/bicycle                        (scripts/download_scenes.sh bicycle truck)
#
#   scripts/run_week1.sh            # T1, T2, T4 and the report
#   scripts/run_week1.sh t4         # a single test (t1 | t2 | t4 | report)
#
# GPUs are picked automatically (eval/gpu_pick.py: enough free memory, never more than 4).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"
BIN="$ROOT/build/gps/build/gps_headless"
[ -x "$BIN" ] || { echo "missing $BIN -> scripts/build_gps.sh"; exit 1; }
[ -d data/models/bicycle ] || { echo "missing data/models/bicycle -> scripts/download_scenes.sh bicycle truck"; exit 1; }
python -c "import gsplat, torch; assert torch.cuda.is_available()" || { echo "activate the gpsref env (torch+gsplat)"; exit 1; }

if [ "$WHAT" = all ] || [ "$WHAT" = t1 ]; then
  echo "=== T1: plain GPS timing on bicycle (1080p, 2x2 SS) + GPS vs gsplat pinhole ==="
  python eval/run_eval.py eval/configs/t1_bicycle_pinhole.yaml --no-lpips --no-flip
fi
if [ "$WHAT" = all ] || [ "$WHAT" = t2 ]; then
  echo "=== T2: reference convergence (N=64 vs N=256) ==="
  python eval/run_eval.py eval/configs/t2_reference_convergence.yaml --steps jobs,ref
fi
if [ "$WHAT" = all ] || [ "$WHAT" = t4 ]; then
  echo "=== T4: GPS depth of field vs reference, frame time vs pinhole ==="
  python eval/run_eval.py eval/configs/t4_dof_bicycle.yaml --parallel
fi
if [ "$WHAT" = all ] || [ "$WHAT" = report ]; then
  python eval/week1_report.py --out results/week1
fi
