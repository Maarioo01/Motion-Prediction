#!/bin/bash
# Host-side GPU queue for the benchmark protocol runs: jobs run one after another on one card, each in a
# fresh container. (A systemd reload, e.g. from an automatic package update, removes GPU access from
# containers that are already running, so a chain of runs inside one container fails at its next run:
# seen on 2026-12-25 after the 06:57 libc update.)
#   - a job whose log already has the finish marker is skipped (so the queue can simply be restarted);
#   - a job that stops without finishing is started once more; its command resumes from last.ckpt;
#   - a second failure, or a container that cannot be started, stops this queue.
# Usage: gpu_queue.sh <gpu index> <job file> [container to wait for first]
# Job file lines: name|compose service|log file on the host|memory cap or -|command (run with bash -c)
GPU_ID=$1; JOBS=$2; WAIT_FOR=$3
cd /home/baco/dockers/MOTION_PREDICTION || exit 1
MARK='`Trainer.fit` stopped: `max_epochs=64` reached.'
log() { echo "$(date '+%F %T') [gpu$GPU_ID] $*"; }
if [ -n "$WAIT_FOR" ]; then
  log "waiting for container $WAIT_FOR to exit"
  while [ -n "$(docker ps -q -f name="^$WAIT_FOR\$")" ]; do sleep 60; done
fi
mapfile -t LINES < "$JOBS"
for line in "${LINES[@]}"; do
  [ -z "$line" ] || [ "${line:0:1}" = "#" ] && continue
  IFS='|' read -r name service hostlog mem cmd <<< "$line"
  if grep -qF "$MARK" "$hostlog" 2>/dev/null; then log "$name: already finished, skipped"; continue; fi
  for attempt in 1 2; do
    while [ -n "$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
    log "$name: start (attempt $attempt)"
    if ! GPU=$GPU_ID docker compose run -d --rm --name "$name" -u 1000:1000 -e MPLCONFIGDIR=/tmp \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$service" bash -c "$cmd" > /dev/null 2>&1 < /dev/null; then
      log "$name: container could not be started, queue stopped"; exit 1
    fi
    if [ "$mem" != "-" ]; then docker update --memory "$mem" --memory-swap "$mem" "$name" > /dev/null && log "$name: memory capped at $mem"; fi
    rc=$(docker wait "$name" 2>/dev/null)
    if grep -qF "$MARK" "$hostlog" 2>/dev/null; then log "$name: finished (exit ${rc:-?})"; break; fi
    log "$name: stopped without finishing (exit ${rc:-?})"
    if [ "$attempt" = 2 ]; then log "queue stopped"; exit 1; fi
    sleep 30
  done
done
log "queue done"
