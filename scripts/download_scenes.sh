#!/usr/bin/env bash
# Download the pretrained 3DGS models (Kerbl et al. 2023) and extract the scenes we use.
#
#   scripts/download_scenes.sh [scene ...]      default: bicycle truck
#
# Result: data/models/<scene>/{cameras.json, cfg_args, point_cloud/iteration_*/point_cloud.ply}
# The archive (~14 GB) is kept in data/downloads so other scenes can be extracted later.
#
# The large scenes of the GPS paper (Opole campus 25M, St. Sebastian church 30M,
# Jastrzebia Gora 106M) are NOT part of this archive; the GPS README only links videos
# (data by Teleportour). If they cannot be obtained, use eval/tools/replicate_scene.py
# to build 25M-100M Gaussian scenes from bicycle for the scaling study.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip"
DL="$ROOT/data/downloads"
mkdir -p "$DL" "$ROOT/data/models"
SCENES=("$@")
[ ${#SCENES[@]} -eq 0 ] && SCENES=(bicycle truck)

if [ ! -f "$DL/models.zip" ]; then
  echo "downloading $URL"
  wget -c -O "$DL/models.zip.part" "$URL"
  mv "$DL/models.zip.part" "$DL/models.zip"
fi
for s in "${SCENES[@]}"; do
  if [ -d "$ROOT/data/models/$s/point_cloud" ]; then echo "$s: already extracted"; continue; fi
  # find the folder prefix of the scene inside the archive (e.g. "bicycle/" or "models/bicycle/")
  prefix=$(unzip -Z1 "$DL/models.zip" | grep -E "(^|/)$s/cameras.json$" | head -n1 | sed 's#cameras.json$##')
  if [ -z "$prefix" ]; then echo "scene $s not found in archive"; continue; fi
  tmp=$(mktemp -d)
  unzip -q "$DL/models.zip" "${prefix}*" -d "$tmp"
  mv "$tmp/$prefix" "$ROOT/data/models/$s"
  rm -rf "$tmp"
  n=$(head -c 2000 "$ROOT"/data/models/$s/point_cloud/iteration_*/point_cloud.ply | grep -a "element vertex" | awk '{print $3}')
  echo "$s: $n Gaussians"
done
