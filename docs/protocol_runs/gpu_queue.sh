#!/bin/bash
# Host-side GPU queue for the benchmark protocol runs: jobs run one after another on one card, each in a
# fresh container. (A systemd reload, e.g. from an automatic package update, removes GPU access from
# containers that are already running, so a chain of runs inside one container fails at its next run:
# seen on 2026-12-25 after the 06:57 libc update.)
#   - a job whose log already has Lightning's finish line is skipped (so the queue can simply be restarted);
#   - a job that stops without finishing is started once more; its command resumes from last.ckpt;
#   - a second failure, or a container that cannot be started, stops this queue.
#   - the memory cap is set when the container is created (compose override), never with
#     `docker update`: changing a running container's cgroup drops its GPU device permissions,
#     so every later CUDA start in it fails (seen 2026-12-26).
# Usage: gpu_queue.sh <gpu index> <job file> [container to wait for first]
# Job file lines: name|compose service|log file on the host|memory cap or -|command (run with bash -c)
GPU_ID=$1; JOBS=$2; WAIT_FOR=$3
cd /home/baco/dockers/MOTION_PREDICTION || exit 1
MARK='`Trainer.fit` stopped: `max_epochs=[0-9]+` reached.'  # any schedule length
log() { echo "$(date '+%F %T') [gpu$GPU_ID] $*"; }
if [ -n "$WAIT_FOR" ]; then
  log "waiting for container $WAIT_FOR to exit"
  while [ -n "$(docker ps -q -f name="^$WAIT_FOR\$")" ]; do sleep 60; done
fi
mapfile -t LINES < "$JOBS"
for line in "${LINES[@]}"; do
  [ -z "$line" ] || [ "${line:0:1}" = "#" ] && continue
  IFS='|' read -r name service hostlog mem cmd <<< "$line"
  if grep -qE "$MARK" "$hostlog" 2>/dev/null; then log "$name: already finished, skipped"; continue; fi
  for attempt in 1 2; do
    while [ -n "$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
    log "$name: start (attempt $attempt)"
    files=(-f docker-compose.yml)
    if [ "$mem" != "-" ]; then
      ov=/raid/scratch/queue/override_$name.yml
      printf 'services:\n  %s:\n    mem_limit: %s\n    memswap_limit: %s\n' "$service" "$mem" "$mem" > "$ov"
      files+=(-f "$ov")
    fi
    if ! GPU=$GPU_ID docker compose "${files[@]}" run -d --rm --name "$name" -u 1000:1000 -e MPLCONFIGDIR=/tmp \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$service" bash -c "$cmd" > /dev/null 2>&1 < /dev/null; then
      log "$name: container could not be started, queue stopped"; exit 1
    fi
    [ "$mem" != "-" ] && log "$name: memory capped at $mem (set at creation)"
    rc=$(docker wait "$name" 2>/dev/null)
    if grep -qE "$MARK" "$hostlog" 2>/dev/null; then log "$name: finished (exit ${rc:-?})"; break; fi
    log "$name: stopped without finishing (exit ${rc:-?})"
    if [ "$attempt" = 2 ]; then log "queue stopped"; exit 1; fi
    sleep 30
  done
done
log "queue done"
