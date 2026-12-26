# CLAUDE.md — Motion-Prediction (V2X PhD bench)

Instructions for Claude Code sessions on Mario's workstation. Read this first, then the
plan documents below before doing any work.

## Who and what

- **Mario** is a PhD student. His thesis is **100 % V2X motion prediction** (vehicle +
  infrastructure / vehicle-to-vehicle cooperative trajectory forecasting).
  **Answer in English** by default, without heavy jargon; switch to Spanish only when Mario
  writes in Spanish. Write code, commits and repo docs in English, except the Spanish plan
  documents in `docs/v2x_plan/`.
- This repo is a **Docker benchmark bench**: one Docker image per upstream model repo,
  shared datasets on `/raid`, two GPUs (3090 + 5090). Upstream code lives in `repos/` (gitignored,
  recreated by `setup.sh`); this repo tracks only `docker/<Name>/`, `docker-compose.yml`,
  `setup.sh`, `verify.sh` and `docs/`.

## Plan documents (source of truth)

| File | What it is |
| --- | --- |
| [`docs/v2x_plan/PHASE0_CHECKLIST.md`](docs/v2x_plan/PHASE0_CHECKLIST.md) | **The current task list.** Work from it; tick items with date + note. |
| [`docs/v2x_plan/INFORME_PLAN_DE_RUTA_V2X.md`](docs/v2x_plan/INFORME_PLAN_DE_RUTA_V2X.md) | Full report (Spanish) — the *why*. Section 12 is the roadmap; 7.2 the training decisions; 10 the benchmark design. |
| [`docs/v2x_plan/PAPER1_V2X_BENCHMARK.md`](docs/v2x_plan/PAPER1_V2X_BENCHMARK.md) | One-page summary of paper 1 (unified V2X benchmark). |
| [`docs/FIRST_EXPERIMENT_PROPOSAL.md`](docs/FIRST_EXPERIMENT_PROPOSAL.md) | CMP aggregation fix (Arm A = warm-up only). |
| [`docs/BUILD_GOTCHAS.md`](docs/BUILD_GOTCHAS.md) | Read before adding any new repo/Docker image. |
| [`docs/PHD_ROADMAP.md`](docs/PHD_ROADMAP.md) | **Superseded** (kept for history). Do not plan from it. |

## Standing decisions (2026-11-09)

1. **Real datasets only.** No simulated or synthetic data (OPV2V, CARLA-based sets, the
   Pretraining-on-Synthetic bundle). Do not propose them.
2. **ZARAGOZA-V2X is out of scope** — never reference or use it.
3. **First paper = unified V2X benchmark** (V2X-Seq-TFD + V2X-Traj, V2V4Real as V2V extra):
   one protocol, multiple seeds, no privileged information, plus calibration, communication
   robustness, cost, and per-difficulty/occlusion analysis.
4. Default model family for our own work: **relative / query-centric** (HiVT/QCNet style),
   propose → refine decoder, calibrated mode probabilities.
5. **Benchmark training protocol (2026-11-24)**: retrain every method, 3 seeds, each
   method's published schedule, report the **last** checkpoint (never pick on val: val is
   our test set), `*-cu128` image for every paper-1 run, published effective batch kept via
   gradient accumulation. Official checkpoints are sanity checks only. Full text:
   [`docs/RESULTS.md`](docs/RESULTS.md), "Protocol".

## Methods

Active (keep in `setup.sh` + `docker-compose.yml`):

| Service | Why |
| --- | --- |
| QCNet (+ `qcnet-cu128`) | Base for our own model; to be adapted to V2X-Seq. AV2 checkpoint for sanity checks. |
| CMP | Only cooperative pipeline in the bench; V2V4Real only; aggregation-fix warm-up. |
| V2X-Graph (+ `v2x-graph-cu128`) | First V2X baseline; official checkpoints reproduced on TFD and V2X-Traj (`docs/RESULTS.md`). |
| HiVT (`hivt-cu128`) | DAIR-V2X-Seq `projects/HiVT_plugin`; official checkpoints reproduced (C1). Reuses the v2x-graph cu128 image. |
| V2INet (`v2inet-cu128`) | `V2I_trajectory_prediction` (B3); no checkpoint released, so the retrain is the reproduction. Same image. |
| Co-MTP (`co-mtp`, being added) | The remaining V2X baseline (B4). Own image, the authors' torch 1.10 + DGL stack, 3090 only (no cu128: DGL's CUDA wheels are gone). Its released code feeds ground-truth futures; we run it on the official window with and without them (Mario, 2026-12-26). |

Archived (moved to `docker/_archive/<Name>/`, removed from `setup.sh` and
`docker-compose.yml`; do not build or run them unless Mario asks):
UniTraj, GameFormer, TrajFlow, MTR, SceneInformer, RealMotion, emp, pretraining-synthetic,
UniAD. (RealMotion may come back for the streaming idea of paper 2; StreamingForecasting stays
unbuilt.)

## Datasets (`/raid`)

| Path | Status |
| --- | --- |
| `/raid/datasets/V2X-Seq-TFD/V2X-Seq-TFD` | Downloaded 2026-11-11 (A1; train + val, test not released; zips in `_zips/`). |
| `/raid/datasets/V2X-Traj/v2x-traj` | Downloaded 2026-11-10 (A2; train + val). |
| `/raid/datasets/V2V4Real` | Keep (real V2V; CMP). |
| `/raid/argoverse2` | Keep (QCNet pretraining / checkpoint validation). |
| `/raid/waymo/scenario` (plain `training`, `validation`, `testing`, interactive splits) | Keep (Mario's choice). |
| `/raid/nuscenes` | Keep for now (needed by the GaussianCaR collaboration, which uses nuScenes). |

Deleted on 2026-11-11 (A3): OPV2V, `waymo/scenario/training_20s`, the
`/raid/scratch/*_data_staging` folders of archived models, `repos/pretraining-synthetic`
and the archived Docker images. Deleted on 2026-12-25 (Mario's yes): `/raid/argoverse1_1`
(327 GB; the HiVT sanity check was done with the V2X-Seq checkpoints instead, C1).

Keep [`docs/DATASETS.md`](docs/DATASETS.md) and the README status table in sync with
what is actually on disk.

## Safety rules

- **Never delete data or kill processes without an explicit "yes" from Mario in this
  session.** Before any deletion: list each path with `du -sh`, say what uses it, and wait.
  Check `docker ps`, `nvidia-smi` and running processes first; a training run (e.g.
  SceneInformer) may still be using a path.
- Archive configs with `git mv`, never `rm`.
- **Two GPUs, one experiment per card** (since 2026-11-16): GPU 0 = RTX 3090 (24 GB),
  GPU 1 = RTX 5090 (32 GB). Pick the card with `GPU=<n> docker compose run ...`; never
  `gpus: all`, no multi-GPU training across the two. The 5090 only runs the `*-cu128`
  services (torch 2.7.1 + CUDA 12.8); the original images and CMP are 3090-only. Check
  `nvidia-smi` first and do not put a second job on a busy card (see README, "GPU
  allocation"). Record image + card with every number. Long training runs go through the
  host queue in `docs/protocol_runs/` (one container per run: an automatic update can cut
  the GPU from running containers; job lists in `/raid/scratch/queue/`). Before starting
  anything, check `/raid/scratch/queue/gpu*.log`: a queue may own the card.
- Mount datasets read-only; write preprocessing output under `/raid/scratch/<name>_*`, not
  the OS disk. One exception (Mario, 2026-11-24): training graph files that the HDD cannot
  feed fast enough go to `/home/baco/nvme_cache/` (symlinked from `/raid`); ask before
  adding more there and check `df -h /` first.
- For every reported number record: upstream commit (`git -C repos/<Name> rev-parse HEAD`),
  config, seed, split. A number without these does not go into the benchmark.
- Don't download behind a login, license click-through or application form on Mario's
  behalf: prepare the steps and let him do that part.
- Work on a branch and open a PR for repo changes. Commit messages and docs in English.

## Common commands

```bash
git pull                       # always start here
./setup.sh                     # clone/overlay active upstream repos into repos/
docker compose build <service> # build one image
./verify.sh <service>          # import + CUDA sanity check
docker compose run --rm <service> bash
```
