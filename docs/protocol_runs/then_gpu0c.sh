#!/bin/bash
# Start the gpu0c queue only after the gpu0b queue (original-image test) has exited.
while pgrep -f "gpu_queue.sh 0 /raid/scratch/queue/gpu0b.jobs" > /dev/null; do sleep 60; done
cd /raid/scratch/queue && exec ./gpu_queue.sh 0 /raid/scratch/queue/gpu0c.jobs
