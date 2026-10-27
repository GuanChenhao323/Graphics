#!/usr/bin/env bash
# Plan v2 E8 (docs/plan_v2_interleaved.md Sec. 5.1) on the GPU server: the full baseline set,
# i.e. the report's main table (quality + speed). Config: eval/configs/e8_baselines.yaml.
#
# Prerequisites
#   gps_headless with patches 0001-0008 (scripts/apply_patches.sh && CUDA_ARCHS=80 scripts/build_gps.sh)
#   the gpsref env (torch + gsplat): docs/daily/2026-10-26.md Sec. 2
#   reference sources (nothing is re-rendered when they are found; quality part only):
#     E1_RUN (default runs/e1_interleave_bicycle), E3_RUN (runs/e3_multilayer_bias),
#     T4_RUN (runs/t4_dof_bicycle), MB_RUN (first of runs/mb_ablation_bicycle,
#     /dev/shm/gpsdof/{runs/,}mb_ablation_bicycle); E1/E3 runs hold symlinks to the same images
#   speed part: data/synthetic/bicycle_dc_x{1,4,9,16} (generated if missing, as in run_e3_e4.sh)
#   and data/models/truck
#
#   scripts/run_e8.sh                  # quality, speed, table
#   scripts/run_e8.sh --quality-only   # quality part + table (no GPS timing needed)
#   scripts/run_e8.sh --speed-only     # speed part + table (after the patch-0008 timing decision)
#   scripts/run_e8.sh --table-only     # rebuild results/e8 from existing runs
#
# Raw runs go to $RUNS (default runs/, git-ignored); small outputs to results/e8:
#   results/e8/main_table.md / .csv / main_figure.png      (eval/plots.py e8_table)
#   results/e8/quality/  metrics.csv, metrics_crops.csv, summary.md, ... of the quality run
#   results/e8/speed/<tag>/  metrics.csv + gps / gsplat_time run summaries per scene
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DO_Q=1; DO_S=1
case "${1:-}" in
  --quality-only) DO_S=0 ;;
  --speed-only) DO_Q=0 ;;
  --table-only) DO_Q=0; DO_S=0 ;;
  "") ;;
  *) echo "usage: $0 [--quality-only | --speed-only | --table-only]"; exit 2 ;;
esac

# --- environment (docs/daily/2026-10-26.md Sec. 2) --------------------------------------------
ENV_SH="${ENV_SH:-/data/guanchenhao/gps_dof/env.sh}"           # PATH, GPU_PICK_ALLOWED=4,5,6,7, torch ext cache
[ -f "$ENV_SH" ] && source "$ENV_SH"
if [ -z "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${GPSREF_ENV:-/data/guanchenhao/envs/gpsref}"
fi
export GPU_PICK_ALLOWED="${GPU_PICK_ALLOWED:-4,5,6,7}"          # never touch GPUs 0-3 on 0414
echo "GPU_PICK_ALLOWED=$GPU_PICK_ALLOWED  python=$(command -v python)"

CFG=eval/configs/e8_baselines.yaml
RUNS="${RUNS:-$ROOT/runs}"
OUT="${OUT:-results/e8}"
SPEED_TAGS="${SPEED_TAGS:-x1,x4,x9,x16,truck}"
BIN="$ROOT/build/gps/build/gps_headless"
if [ "$DO_Q" = 1 ] || [ "$DO_S" = 1 ]; then
  [ -x "$BIN" ] || { echo "missing $BIN -> scripts/build_gps.sh (patches 0001-0008)"; exit 1; }
  python -c "import gsplat, torch; assert torch.cuda.is_available()" || { echo "activate the gpsref env (torch+gsplat)"; exit 1; }
fi

check_echo() {  # the GPS JSON of an r2 job must echo method / frame_sampler (patches 0007 / 0008)
  local j; j="$(ls "$1"/gps/*_r2_f*.json 2>/dev/null | head -1 || true)"
  [ -n "$j" ] || { echo "no r2 GPS reports in $1/gps"; exit 1; }
  grep -q '"method"' "$j" || { echo "$j does not echo 'method': gps_headless lacks patch 0007"; exit 1; }
  grep -q '"frame_sampler"' "$j" || echo "WARNING: $j does not echo 'frame_sampler': gps_headless lacks patch 0008"
}

if [ "$DO_Q" = 1 ]; then
  echo "=== E8 quality: bicycle c000/c050/c100, dof16 + mbcam48, 64 frames, every row ==="
  E1_RUN="${E1_RUN:-$ROOT/runs/e1_interleave_bicycle}"
  E3_RUN="${E3_RUN:-$ROOT/runs/e3_multilayer_bias}"
  T4_RUN="${T4_RUN:-$ROOT/runs/t4_dof_bicycle}"
  if [ -z "${MB_RUN:-}" ]; then
    for c in "$ROOT/runs/mb_ablation_bicycle" /dev/shm/gpsdof/runs/mb_ablation_bicycle /dev/shm/gpsdof/mb_ablation_bicycle; do
      [ -f "$c/jobs_ref.json" ] && { MB_RUN="$c"; break; }
    done
  fi
  MB_RUN="${MB_RUN:-$ROOT/runs/mb_ablation_bicycle}"
  REF_FROM=""
  for r in "$E1_RUN" "$E3_RUN" "$T4_RUN" "$MB_RUN"; do
    if [ -f "$r/jobs_ref.json" ]; then REF_FROM="${REF_FROM:+$REF_FROM,}$r"; else echo "reference source $r not found, skipped"; fi
  done
  echo "reference_from: $REF_FROM"
  Q="$RUNS/e8_baselines_quality"
  python eval/run_eval.py "$CFG" --scene quality --out "$RUNS" --reference-from "$REF_FROM" --steps jobs
  n_ref=$(python -c "import json; print(len(json.load(open('$Q/jobs_ref.json'))['jobs']))")
  n_reused=$(python -c "import json, os; p='$Q/ref/reused.json'; print(len(json.load(open(p))) if os.path.exists(p) else 0)")
  echo "references: $n_reused of $n_ref reused"
  if [ "$n_reused" != "$n_ref" ] && [ "${ALLOW_REF_RENDER:-0}" != 1 ]; then
    echo "missing references would be rendered (~minutes each): set E1_RUN/E3_RUN/T4_RUN/MB_RUN or ALLOW_REF_RENDER=1"
    exit 1
  fi
  # ref (skipped when all reused), gps (64 frames x 3 cams x {pinhole, gps_pinhole, moment, r2, r4}),
  # baseline (dofgs_gsplat on dof16 + mbcam48, postprocess_dof on dof16 with the GPS pinhole colour),
  # metrics (+ crops), plots
  python eval/run_eval.py "$CFG" --scene quality --out "$RUNS" --reference-from "$REF_FROM" \
    --steps ref,gps,baseline,metrics,plots
  check_echo "$Q"
  mkdir -p "$OUT/quality"
  for f in metrics.csv metrics_crops.csv summary.md summary.json summary_crops.json resolved.json ref/reused.json; do
    [ -f "$Q/$f" ] && cp "$Q/$f" "$OUT/quality/"
  done
  [ -d "$Q/plots" ] && mkdir -p "$OUT/quality/plots" && cp "$Q"/plots/*.png "$OUT/quality/plots/" 2>/dev/null || true
  cp "$Q"/baseline_dofgs/dofgs_timings.json "$OUT/quality/" 2>/dev/null || true
  # crop triptychs of every row (columns = methods / baselines, rows = the single 64-frame image)
  python eval/tools/ghosting_grid.py "$Q" --auto --cols gps_pinhole moment r2 dofgs postdof ref --frames 64 \
    --out-dir "$OUT/quality/grids" || echo "ghosting_grid failed (optional)"
fi

if [ "$DO_S" = 1 ]; then
  echo "=== E8 speed: $SPEED_TAGS, 8 cameras, 32 frames, pinhole / dof16 / mbcam48 for every row ==="
  SYNTH="${SYNTH:-$ROOT/data/synthetic}"
  for n in 1 4 9 16; do
    case ",$SPEED_TAGS," in *",x$n,"*) ;; *) continue ;; esac
    d="$ROOT/data/synthetic/bicycle_dc_x$n"
    if [ ! -d "$d" ]; then
      case $n in 1) g="1 1";; 4) g="2 2";; 9) g="3 3";; 16) g="4 4";; esac
      mkdir -p "$SYNTH"
      [ "$SYNTH" != "$ROOT/data/synthetic" ] && [ ! -e "$ROOT/data/synthetic" ] && ln -s "$SYNTH" "$ROOT/data/synthetic"
      python eval/tools/replicate_scene.py data/models/bicycle --grid $g --drop-sh --out "data/synthetic/bicycle_dc_x$n"
    fi
  done
  case ",$SPEED_TAGS," in *",truck,"*) [ -d data/models/truck ] || { echo "missing data/models/truck"; exit 1; } ;; esac
  # one run per scene (runs/e8_baselines_<tag>): GPS rows (gps_headless), gsplat rows
  # (eval/tools/time_gsplat.py: 3DGS pinhole, accumulation buffer N=16/64, DOF-GS-style),
  # metrics = timing rows only (no reference). OOM is recorded per job, not fatal.
  python eval/run_eval.py "$CFG" --scene "$SPEED_TAGS" --out "$RUNS" --steps jobs,gps,gsplat_time,metrics
  IFS=, read -r -a TAGS <<< "$SPEED_TAGS"
  check_echo "$RUNS/e8_baselines_${TAGS[0]}"
  for t in "${TAGS[@]}"; do
    r="$RUNS/e8_baselines_$t"
    mkdir -p "$OUT/speed/$t"
    cp "$r/metrics.csv" "$OUT/speed/$t/" 2>/dev/null || echo "no metrics.csv in $r"
    cp "$r/gps/run_summary.json" "$OUT/speed/$t/gps_run_summary.json" 2>/dev/null || true
    cp "$r/gsplat_time/run_summary.json" "$OUT/speed/$t/gsplat_time_run_summary.json" 2>/dev/null || true
    grep -l '"OOM"' "$r"/gsplat_time/*.json 2>/dev/null | sed "s|^|OOM: |" | head -5 || true
  done
  echo "frame images are not needed for timing: rm -f $RUNS/e8_baselines_{${SPEED_TAGS}}/gps/*.pfm to free space"
fi

echo "=== E8 table ==="
QARG=()
[ -f "$RUNS/e8_baselines_quality/metrics.csv" ] && QARG=(--quality "$RUNS/e8_baselines_quality")
[ ${#QARG[@]} -eq 0 ] && [ -f "$OUT/quality/metrics.csv" ] && QARG=(--quality "$OUT/quality")
SARG=()
IFS=, read -r -a TAGS <<< "$SPEED_TAGS"
for t in "${TAGS[@]}"; do
  if [ -f "$RUNS/e8_baselines_$t/metrics.csv" ]; then SARG+=("$t=$RUNS/e8_baselines_$t")
  elif [ -f "$OUT/speed/$t/metrics.csv" ]; then SARG+=("$t=$OUT/speed/$t"); fi
done
python eval/plots.py e8_table "${QARG[@]}" ${SARG[@]:+--speed "${SARG[@]}"} --out "$OUT"
echo "done: $OUT/main_table.md, $OUT/main_table.csv, $OUT/main_figure.png"
