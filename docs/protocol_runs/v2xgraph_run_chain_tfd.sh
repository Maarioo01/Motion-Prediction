#!/bin/bash
# V2X-Graph on V2X-Seq-TFD, benchmark protocol runs (docs/RESULTS.md): the seeds one after another on
# one card. Published schedule: 64 epochs, lr 1e-3 cosine, embed 128, 64 scenarios per update
# (here batch 4 x accumulation 16). A run that fails is resumed once from its last.ckpt (recorded in
# this log); a second failure stops the chain. Usage (inside v2x-graph-cu128): COOP=v2i SEEDS="2022 2023 2024"
coop=${COOP:-v2i}
cd /workspace
for s in ${SEEDS:-2022 2023 2024}; do
  dir=/workspace/data_staging/runs/tfd_$coop/seed$s
  log=/workspace/data_staging/logs/train/tfd_${coop}_seed$s.log
  for attempt in 1 2; do
    last=$(ls -t $dir/lightning_logs/version_*/checkpoints/last.ckpt 2>/dev/null | head -1)
    resume=${last:+--resume_ckpt $last}
    echo "$(date '+%F %T') $coop seed $s attempt $attempt ${resume:-(fresh start)}"
    python train.py --dataset V2X-Seq-TFD --cooperation $coop \
      --root /workspace/data_staging/tfd/cooperative-vehicle-infrastructure --gpus 1 \
      --train_batch_size 4 --accumulate_grad_batches 16 --num_workers 8 --seed $s \
      --default_root_dir $dir $resume >> $log 2>&1
    rc=$?
    [ $rc = 0 ] && { echo "$(date '+%F %T') $coop seed $s finished"; break; }
    echo "$(date '+%F %T') $coop seed $s attempt $attempt failed (exit $rc)"
    [ $attempt = 2 ] && exit 1
  done
done
echo "$(date '+%F %T') chain done"
