#!/usr/bin/env bash
# Everything that runs without a GPU: unit tests, parity test, CUDA syntax check,
# prototype validation and the T3 bias experiment (quick mode unless --full).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FULL=0; [ "${1:-}" = "--full" ] && FULL=1
fail=0
run() { echo "== $*"; "$@" || { echo "!! FAILED: $*"; fail=1; }; }
[ -d build/gps ] || scripts/apply_patches.sh
run python3 tests/test_reference_cpu.py
run python3 tests/test_pipeline_cpu.py
run python3 tests/test_camera_effects_parity.py --gps-src build/gps/src
if command -v clang++ >/dev/null; then run tests/cuda_syntax/check.sh build/gps; else echo "(clang++ missing: skipping CUDA syntax check)"; fi
if [ $FULL = 1 ]; then
  run python3 prototype/test_gps_proto.py --spp 200000 --out results/proto
  run python3 prototype/test_bias.py --lens 2048 --out results/bias
else
  run python3 prototype/test_gps_proto.py --spp 20000 --out /tmp/gps_dof_proto
  run python3 prototype/test_bias.py --quick --lens 256 --out /tmp/gps_dof_bias
fi
[ $fail = 0 ] && echo "ALL CPU CHECKS PASSED" || echo "SOME CPU CHECKS FAILED"
exit $fail
