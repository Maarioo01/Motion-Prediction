#!/bin/bash
# Writable V2X-Seq-TFD tree for Co-MTP (run inside the co-mtp service). Co-MTP's preprocessing
# writes its outputs next to the release data (map_files/, cooperative-vehicle-infrastructure/
# tfd_car, tfd_road, process_v2x_for_prediction, process_road_for_v2x), so the read-only release
# is linked into ./dataset/V2X-Seq-TFD (= /raid/scratch/comtp_data/V2X-Seq-TFD) folder by folder.
set -e
SRC=${1:-/data/v2x-seq-tfd}
DST=${2:-/workspace/dataset/V2X-Seq-TFD}
mkdir -p "$DST/cooperative-vehicle-infrastructure"
ln -sfn "$SRC/maps" "$DST/maps"
for d in vehicle-trajectories infrastructure-trajectories cooperative-trajectories traffic-light; do
  ln -sfn "$SRC/cooperative-vehicle-infrastructure/$d" "$DST/cooperative-vehicle-infrastructure/$d"
done
ls -la "$DST" "$DST/cooperative-vehicle-infrastructure"
