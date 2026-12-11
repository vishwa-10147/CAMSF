#!/usr/bin/env bash
# Download the 9 KITTI Raw drives CAMSF uses (Linux / Raspberry Pi).
# Keeps only image_02 (camera) and oxts; LiDAR and other cameras are skipped to save space.
# Safe to re-run: drives already extracted are skipped.
#   bash tools/download_kitti_drives.sh [target_dir]   (default: datasets/KITTI)
set -euo pipefail

TARGET="${1:-datasets/KITTI}"
BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
DRIVES="0001 0002 0005 0009 0011 0015 0018 0020 0022"

mkdir -p "$TARGET"
cd "$TARGET"
for n in $DRIVES; do
  drive="2011_09_26_drive_${n}_sync"
  if [ -d "2011_09_26/$drive/image_02/data" ] && [ -d "2011_09_26/$drive/oxts/data" ]; then
    echo "[skip] $drive already present"
    continue
  fi
  zip="${drive}.zip"
  echo "[get ] $drive"
  wget -c -q --show-progress "$BASE/2011_09_26_drive_${n}/$zip"
  unzip -q -o "$zip" "*/image_02/*" "*/oxts/*"
  rm -f "$zip"
done
echo "Done. Disk use:"
du -sh 2011_09_26
