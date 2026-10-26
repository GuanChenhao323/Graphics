#!/usr/bin/env bash
# Build tree for the patched renderer.
#
# Creates build/gps as a git worktree of the pinned GPS submodule and applies
# patches/*.patch with `git am`. The submodule itself is never modified.
#
#   scripts/apply_patches.sh            # create build/gps (fails if it exists)
#   scripts/apply_patches.sh --force    # recreate build/gps (discards local edits there!)
#
# Editing workflow: change files in build/gps, commit there, then run
# scripts/export_patches.sh to regenerate patches/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SUB="$ROOT/third_party/gaussian-point-splatting"
DEST="$ROOT/build/gps"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

git -C "$ROOT" submodule update --init third_party/gaussian-point-splatting
BASE="$(git -C "$ROOT" ls-tree HEAD third_party/gaussian-point-splatting | awk '{print $3}')"
[ -n "$BASE" ] || BASE="$(git -C "$SUB" rev-parse HEAD)"
echo "GPS base commit: $BASE"

if [ -e "$DEST" ]; then
  if [ "$FORCE" = 1 ]; then
    git -C "$SUB" worktree remove --force "$DEST" 2>/dev/null || rm -rf "$DEST"
    git -C "$SUB" worktree prune
  else
    echo "$DEST exists. Use --force to recreate it (local edits there will be lost)." >&2
    exit 1
  fi
fi
mkdir -p "$ROOT/build"
git -C "$SUB" worktree add --detach "$DEST" "$BASE"
git -C "$DEST" -c user.name="gps-dof" -c user.email="gps-dof@localhost" am --3way "$ROOT"/patches/*.patch
git -C "$DEST" checkout -q -B gps-dof-patched
echo "Patched sources ready in $DEST ($(ls "$ROOT"/patches/*.patch | wc -l) patches)."
