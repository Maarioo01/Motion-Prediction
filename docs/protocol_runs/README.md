# Protocol runs: how they are launched

Snapshot of the scripts that run the paper-1 training runs (protocol: [`../RESULTS.md`](../RESULTS.md)).
The live copies are in `/raid/scratch/queue/` (queue and job lists) and
`/raid/scratch/v2xgraph_data/runs/run_chain_tfd.sh`; these are the versions started on 2026-12-25.

| File | What it does |
| --- | --- |
| `gpu_queue.sh <gpu> <job file> [container to wait for]` | Runs the jobs of one card one after another, each in a fresh container (why: [`../BUILD_GOTCHAS.md`](../BUILD_GOTCHAS.md), "Long protocol runs"). Restarting it is safe: finished runs are skipped, an interrupted run resumes from its `last.ckpt`. |
| `2026-12-25_gpu0.jobs` | RTX 3090: HiVT car-only seed 2024, then V2INet seeds 2022–2024 (`--grad_checkpoint`). Both read their graph files from the HDD, so they run one after another. |
| `2026-12-25_gpu1.jobs` | RTX 5090: V2X-Graph on TFD (graph files on the NVMe), V2I then ego, seeds 2022–2024, memory-capped at 16 GB. |
| `v2xgraph_run_chain_tfd.sh` | The in-container V2X-Graph command of the gpu1 jobs (published schedule, resume from `last.ckpt`). |

Job file line: `container name|compose service|log file on the host|memory cap or -|command`.

```bash
# start a queue (detached, survives the terminal); progress in gpu<n>.log and in each job's log
cd /raid/scratch/queue && setsid nohup ./gpu_queue.sh 0 gpu0.jobs >> gpu0.log 2>&1 < /dev/null &
# stop it: kill its gpu_queue.sh process; the container that is running keeps going
```
