#!/bin/bash
# Move V2INet's TFD train graph files (58 GB) to the NVMe (Mario, 2026-12-26: prune approved to make room).
# Runs when no V2INet container is running; the HDD folder is kept as v2x_processed.hdd_backup.
log() { echo "$(date '+%F %T') $*"; }
SRC=/raid/scratch/v2inet_data/tfd/cooperative-vehicle-infrastructure/vehicle-trajectories/train/v2x_processed
DST=/home/baco/nvme_cache/v2inet/tfd_train_v2x_processed
busy() { docker ps --format '{{.Names}}' | grep -q '^v2inet-'; }
while busy || docker ps --format '{{.Names}}' | grep -q '^hivt-proc-road$'; do sleep 60; done
[ -L "$SRC" ] && { log "already a symlink: $(readlink $SRC)"; exit 0; }
log "copying $(ls $SRC | wc -l) files"; df -h / | tail -1
rsync -a "$SRC/" "$DST/" || { log "rsync failed"; exit 1; }
n1=$(ls "$SRC" | wc -l); n2=$(ls "$DST" | wc -l)
b1=$(du -sb --apparent-size "$SRC" | cut -f1); b2=$(du -sb --apparent-size "$DST" | cut -f1)
log "count $n1 / $n2, bytes $b1 / $b2"
[ "$n1" = "$n2" ] && [ "$b1" = "$b2" ] || { log "MISMATCH, not switching"; exit 1; }
bad=0; for f in $(ls "$SRC" | shuf -n 300 --random-source=<(yes)); do
  [ "$(md5sum < "$SRC/$f")" = "$(md5sum < "$DST/$f")" ] || { bad=$((bad+1)); log "md5 differs: $f"; }; done
[ "$bad" = 0 ] || { log "$bad md5 mismatches, not switching"; exit 1; }
busy && { log "a V2INet run started meanwhile, not switching"; exit 1; }
mv "$SRC" "$SRC.hdd_backup" && ln -s "$DST" "$SRC" && log "switched: $SRC -> $DST (HDD copy kept as v2x_processed.hdd_backup)"
df -h / | tail -1
