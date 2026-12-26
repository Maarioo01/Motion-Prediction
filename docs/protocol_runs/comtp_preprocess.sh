#!/bin/bash
# Co-MTP preprocessing (README order, its own scripts, patch 0001), CPU only, after the HiVT roadside
# processing has released the HDD. Output: /raid/scratch/comtp_data/V2X-Seq-TFD/cooperative-vehicle-infrastructure/{tfd_car,tfd_road,process_v2x_for_prediction,process_road_for_v2x}
log() { echo "$(date '+%F %T') $*"; }
while docker ps --format '{{.Names}}' | grep -q '^hivt-proc-road$'; do sleep 60; done
cd /home/baco/dockers/MOTION_PREDICTION
log "start"
docker run --rm --name comtp-preprocess -u 1000:1000 --ipc=host -e MPLCONFIGDIR=/tmp \
  -v $PWD/repos/Co-MTP:/workspace -v /raid/datasets/V2X-Seq-TFD/V2X-Seq-TFD:/data/v2x-seq-tfd:ro \
  -v /raid/scratch/comtp_data:/workspace/dataset -w /workspace/preprocess motion-prediction/co-mtp:latest bash -c '
  D=/workspace/dataset/V2X-Seq-TFD; set -e
  python maps_merge.py --data_root $D
  for s in val train; do python fusion_for_prediction.py --data_root $D --split $s > /dev/null; echo "fusion $s done"; done
  for s in val train; do python preprocess_v2x.py --data_root $D --split $s; echo "v2x $s done"; done
  for s in val train; do python preprocess_road.py --data_root $D --split $s; echo "road $s done"; done' 2>&1 | grep -v "Warning" | tail -200
log "exit ${PIPESTATUS[0]}"
