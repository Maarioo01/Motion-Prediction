# Results ledger

Every number that may go into the benchmark (checklist C3). A row needs: upstream commit,
local patches, checkpoint (sha256 prefix), config, seed, split, and the log path. Logs
are under `/raid/scratch/v2xgraph_data/logs/eval/` (not in git).

Metrics: minADE / minFDE / MR at K = 6, in metres, as computed by each repo's own
`eval.py`. Horizon: V2X-Seq-TFD 5 s (50 steps at 10 Hz) after 5 s of history; V2X-Traj
4 s (40 steps) after 4 s.

## Protocol for benchmark runs (decided 2026-11-24)

Applies to every number in the paper-1 tables. Rows produced with official checkpoints
(below) are sanity checks of our setup, not benchmark rows.

1. **No test set is released, so the official val split is our test set.** Nothing is
   chosen on it: no checkpoint selection, no early stopping, no hyperparameter search.
2. **Checkpoint = the last one** of a fixed schedule: each method's published number of
   epochs and learning-rate schedule. Upstream "best val" checkpoints are ignored. If a
   method turns out unstable at the end of training, hold out part of train for selection
   instead (decide per method, record it).
3. **Retrain every method, 3 seeds: 2022, 2023, 2024**, the same three for every method
   (report mean and spread). `--seed` comes from our patches (V2X-Graph 0003, DAIR-V2X-Seq
   0004 for HiVT, V2INet 0004).
4. **One image per row, the `*-cu128` one**, so any run can go on either card. The same
   seed gives different weights in the two images, so seeds of one row never mix images.
5. **Same effective batch as published.** On one card, gradient accumulation makes up
   for the paper's GPU count (V2X-Graph: 4 GPUs × 1 × 16 → 1 GPU × 4 × 16 = 64 scenarios
   per update). Note: V2X-Graph averages its loss over all agents in a batch, so 4
   scenarios on one card weight crowded scenes slightly differently than 4 cards with 1
   each. HiVT and V2INet average the same way, so where it fits the micro-batch equals the
   published per-GPU batch (then accumulation reproduces multi-GPU training exactly); where
   it does not, the smaller micro-batch is recorded. Per-method settings: "Training
   configurations" below.
6. **Record** with every number: upstream commit, patches, config and flags, seed,
   split, image, card, log path.
7. **Two views of TFD val** (decided 2026-11-24): every method is reported on the full
   official val and on its leakage-free subset, the val clips with no train clip at the
   same intersection within 60 s (`docs/data_checks/tfd_val_clean60s.txt`; why: the
   official splits share drives and seconds, see `docs/DATASETS.md`). Same checkpoint,
   only the evaluated scenarios differ. V2X-Traj has no such subset.

## Training configurations for the retrains (2026-11-25)

The published schedule of each method, and how it runs on one card. HiVT's settings are read
from the hyperparameters stored in its official checkpoints (the README gives none); V2INet's
from its paper (Sec. 5.1.3; the repo defaults differ: batch 4 × 4, lr 5e-4, 3 cross-view layers).

| Row | Source | lr | Published batch per update | Here (micro-batch × accumulation) | Schedule | Other |
| --- | --- | --- | --- | --- | --- | --- |
| HiVT online (PP-VIC) | `hivt_online.ckpt` | 3e-4 | 2 GPUs × 16 = 32 | 16 × 2 (exact) | 64 epochs, cosine, T_max 64 | embed 64, `--parallel True` |
| HiVT none (car only) | `hivt_none.ckpt` | 2.4e-3 | 4 GPUs × 64 = 256 | 32 × 8 (64 does not fit the 3090) | same | same |
| HiVT offline | `hivt_offline.ckpt` | 3e-3 | 4 GPUs × 80 = 320 | 32 × 10 (80 does not fit the 3090) | two stages: `pretrain_road.py` on single-infrastructure (64 epochs, T_max 64), then `train.py --ckpt_path` on the car view (10 epochs, T_max 10, pretrained lr) | pretraining `--parallel True`; the fine-tune forces the loop (upstream) |
| V2X-Graph | repo defaults + README | 1e-3 | 4 GPUs × 1 × 16 = 64 | 4 × 16 | 64 epochs, cosine | embed 128 |
| V2INet | paper, Sec. 5.1.3 | 1e-3 | 32 (one V100S) | 32 × 1 (exact) | 64 epochs, cosine | 1 cross-view layer, embed 64, dropout 0.1, wd 1e-4, gradient clip 0.5 (repo code), `--parallel True` |

All three official HiVT checkpoints are the best-on-val epoch (saved at epoch 60 of 64,
validation every 5 epochs). Our protocol reports epoch 64 instead.

**`--parallel True` (HiVT, V2INet).** Both models have an option that encodes the 50 history
steps as one batched graph instead of a Python loop over time steps. Same computation:
official HiVT online checkpoint, 96 val scenarios, largest difference between the two modes
1.9e-5 m on predictions up to ~100 m. V2INet, same random weights, 24 scenarios: identical.
Only the speed changes, because the loop is bound by kernel-launch overhead: HiVT online,
batch 16, 5090 2.86 → 6.01 steps/s, 3090 2.46 → 3.46. Dropout draws its random numbers in a
different order in the two modes, so all seeds of one row use the same mode.

## Protocol runs (ledger)

Upstream commits: DAIR-V2X-Seq `8a5b4f8` (HiVT, patches 0001–0004), V2INet `0b07863`
(patches 0001–0005; the runs use `--grad_checkpoint`), V2X-Graph `b6cf34b` (patches 0001–0004).
Image `motion-prediction/v2x-graph:cu128` for all (services `hivt-cu128`, `v2inet-cu128`,
`v2x-graph-cu128`). Run directories hold `lightning_logs/version_*/checkpoints/last.ckpt`;
the log of run `<dir>/seed<s>` is `<data folder>/logs/train/<dir>_seed<s>.log` (data folders:
`/raid/scratch/hivt_data`, `v2inet_data`, `v2xgraph_data`). Since 2026-12-25 runs are started by
the host queue in [`protocol_runs/`](protocol_runs/) (one container per run; job lists with the
exact commands there).

Exact flags. HiVT online: `--root .../fusion_for_prediction --train_batch_size 16
--accumulate_grad_batches 2 --lr 3e-4 --max_epochs 64 --T_max 64 --embed_dim 64 --parallel True
--num_workers 8`. HiVT none: same with `--root .../vehicle-trajectories --train_batch_size 32
--accumulate_grad_batches 8 --lr 2.4e-3`. V2INet and V2X-Graph: the job lists.

| Started (CET) | Row | Seed | Card | Run directory | Status (2026-12-26 13:00) |
| --- | --- | --- | --- | --- | --- |
| 11-25 16:02 | HiVT online | 2022 | RTX 5090 | `/raid/scratch/hivt_data/runs/tfd_online_par/seed2022` | finished 11-25 21:13 (5.2 h) |
| 11-25 21:13 | HiVT online | 2024 | RTX 5090 | `.../tfd_online_par/seed2024` | finished 11-26 02:11 |
| 11-25 16:04 | HiVT online | 2023 | RTX 3090 | `.../tfd_online_par/seed2023` | finished 11-26 00:40 (8.6 h) |
| 11-26 00:40 | HiVT none | 2022 | RTX 3090 | `.../tfd_none_par/seed2022` | finished 11-26 08:07 (7.5 h) |
| 11-26 02:12 | V2INet | 2022 | RTX 5090 | `/raid/scratch/v2inet_data/runs/tfd_v2i_par/seed2022` | **crashed** at epoch 20 of 64 (out of GPU memory, BUILD_GOTCHAS "V2INet"); not used, all seeds rerun with `--grad_checkpoint` |
| 12-25 01:57 | HiVT none | 2023 | RTX 3090 | `.../tfd_none_par/seed2023` | finished 12-25 08:38 (6.7 h) |
| 12-25 08:38 | HiVT none | 2024 | RTX 3090 | `.../tfd_none_par/seed2024` | failed at start (the container had lost the GPU after an automatic update, BUILD_GOTCHAS "Long protocol runs"); restarted 12-25 13:26 by the queue, finished 21:18 (7.9 h) |
| 12-25 13:21 | V2X-Graph V2I | 2022 | RTX 5090 | `/raid/scratch/v2xgraph_data/runs/tfd_v2i/seed2022` | finished 12-26 05:28 (16.1 h); **does not reproduce**: validation at epoch 60 1.61 / 2.96 / 0.431 vs published 1.05 / 1.79 / 0.25 (BUILD_GOTCHAS "V2X-Graph", under investigation). Seeds 2023/2024 failed at start (GPU access lost after my `docker update`, BUILD_GOTCHAS "Long protocol runs") and are on hold |
| 12-25 21:18 | V2INet | 2022 | RTX 3090 | `/raid/scratch/v2inet_data/runs/tfd_v2i_gc/seed2022` | running, epoch 58 at 12:30; validation at epoch 55: 1.28 / 2.20 / 0.323 (paper 1.19 / 1.98 / 0.27) |
| 12-26 12:23 | V2X-Graph ego | 2022 | RTX 5090 | `/raid/scratch/v2xgraph_data/runs/tfd_ego/seed2022` | running, ~15 h; also a diagnostic for the V2I gap (published ego 1.16 / 2.02 / 0.30) |
| queued | V2INet | 2023 | RTX 5090 | `/raid/scratch/v2inet_data/runs/tfd_v2i_gc/seed2023` | after V2X-Graph ego; train set moved to the NVMe first |
| queued | V2X-Graph V2I, 5 epochs, **original image** (torch 1.12.1, PL 1.5.2) | 2022 | RTX 3090 | `/raid/scratch/v2xgraph_data/tests/orig_v2i/seed2022` | diagnostic, after V2INet 2022 |
| queued | HiVT offline (roadside pretraining + car fine-tune) | 2022 | RTX 3090 | `/raid/scratch/hivt_data/runs/tfd_offline_{pre,ft}/seed2022` | after the diagnostic; 32 × 10 = 320 per update (published 4 × 80) |

V2X-Graph published configuration, read from the official checkpoints (2026-12-25): V2I
4 GPUs × batch 4 × accumulation 4, ego 4 × 1 × 16; both 64 scenarios and 400 updates per epoch,
lr 1e-3, cosine T_max 64, embed 128, 16 heads, saved at epoch 60 (best on val). Our 1 × 4 × 16
gives the same updates, and the stored architecture settings of our run are identical. Our V2I
seed 2022 nevertheless ends far from the published number (table above); what has been ruled
out so far, and the next tests, are in BUILD_GOTCHAS "V2X-Graph". No further V2X-Graph V2I
seeds until that is understood. Job lists of 12-26: `/raid/scratch/queue/gpu{0b,0c,1b}.jobs`.

The cards were idle from the morning of 11-26 (08:07 on the 3090, 08:45 on the 5090) to
12-25 01:57: the November queue had one follow-up run per card. The job lists now hold
several days of work per card.

Aborted (deleted 2026-12-25): `/raid/scratch/hivt_data/runs/tfd_online/seed{2022,2023}` (first
start without `--parallel`, stopped after ~6 min; no checkpoint).

## Protocol results, V2X-Seq-TFD val (last checkpoint, 2026-12-25)

minADE / minFDE / MR. Evaluated with `eval_dump_hivt.py` (DAIR-V2X-Seq extras): the model
loading, data and metric code of the plugin's `eval.py`, but one row per scenario
(`/raid/scratch/hivt_data/eval_dump/<run>.csv`; `.npz` with the 6 predicted modes and
probabilities; `.json` with the means). On the three official checkpoints it reproduces the
full / leakage-free / rest numbers below to the last digit. Image `v2x-graph:cu128`, RTX 5090,
batch 32. Means, seed spread and paired tests: `docs/analysis/eval_summary.py`.

| Row | Seed | Training card | Full val (10,229) | Leakage-free (1,122) | Rest (9,107) |
| --- | --- | --- | --- | --- | --- |
| HiVT online | 2022 | RTX 5090 | 1.258 / 2.344 / 0.352 | 1.426 / 2.721 / 0.365 | 1.238 / 2.298 / 0.350 |
| HiVT online | 2023 | RTX 3090 | 1.278 / 2.386 / 0.364 | 1.433 / 2.756 / 0.393 | 1.259 / 2.341 / 0.360 |
| HiVT online | 2024 | RTX 5090 | 1.256 / 2.319 / 0.355 | 1.374 / 2.602 / 0.376 | 1.242 / 2.284 / 0.353 |
| **HiVT online, mean (std)** | 3 seeds | | **1.264 (0.012) / 2.350 (0.034) / 0.357 (0.006)** | 1.411 (0.033) / 2.693 (0.081) / 0.378 (0.014) | 1.246 (0.011) / 2.307 (0.030) / 0.354 (0.005) |
| HiVT none | 2022 | RTX 3090 | 1.480 / 2.537 / 0.366 | 1.513 / 2.764 / 0.386 | 1.476 / 2.509 / 0.363 |
| HiVT none | 2023 | RTX 3090 | 1.474 / 2.503 / 0.360 | 1.461 / 2.665 / 0.373 | 1.476 / 2.483 / 0.358 |
| HiVT none | 2024 | RTX 3090 | 1.472 / 2.504 / 0.360 | 1.481 / 2.754 / 0.378 | 1.471 / 2.473 / 0.358 |
| **HiVT none, mean (std)** | 3 seeds | | **1.475 (0.004) / 2.515 (0.019) / 0.362 (0.003)** | 1.485 (0.026) / 2.728 (0.055) / 0.379 (0.006) | 1.474 (0.003) / 2.488 (0.018) / 0.360 (0.003) |
| *official ckpt, online* | (best on val) | | 1.264 / 2.344 / 0.354 | 1.401 / 2.635 / 0.369 | 1.247 / 2.308 / 0.352 |
| *official ckpt, none* | (best on val) | | 1.436 / 2.524 / 0.361 | 1.471 / 2.759 / 0.384 | 1.432 / 2.495 / 0.358 |

Reading (paired differences on the same scenarios, 95 % intervals):

1. **The reproduction holds under the protocol.** The official checkpoint, picked on val
   (best of 12 validations), lies inside our seed spread: last-checkpoint minFDE minus
   official, per seed, +0.000 [−0.033, +0.033], +0.042 [+0.012, +0.073], −0.025 [−0.056, +0.006].
2. **Seeds differ by more than the evaluation noise.** Seed 2023 vs 2022: minFDE +0.042
   [+0.011, +0.074]. The seed std of minFDE is 0.034 m on full val and 0.081 m on the
   leakage-free clips, so single runs cannot separate methods closer than about 0.05 m (full)
   or 0.1 m (leakage-free): the benchmark compares 3-seed means.
3. **Official checkpoints, cooperation on leakage-free clips.** Online (rule-based fusion) vs
   none: minFDE −0.180 [−0.237, −0.123] on full val, −0.124 [−0.244, −0.004] on the clean clips.
   Offline (infra-pretrained, car-only input) vs online on the clean clips: minFDE −0.274
   [−0.430, −0.118] (full val −0.117 [−0.177, −0.057]), but minADE +0.128 on full val. These
   intervals cover the scenario sample of one checkpoint each; the seed spread comes on top.
4. **HiVT none reproduces minFDE and MR, not minADE.** 3 seeds: 2.515 (0.019) / 0.362 vs
   official 2.524 / 0.361, but minADE 1.475 (0.004) vs 1.436, +2.7 % in every seed, so
   systematic. Candidate causes: the micro-batch (32 × 8 here, 64 × 4 published; the loss is
   averaged per micro-batch) or the official checkpoint's selection on val. Seeds 2023 and
   2024 were evaluated on CPU (both cards busy); seed 2022 gives the same numbers on CPU and
   GPU to every printed digit (`none_s2022_cpu`).

## V2X-Seq-TFD, val split (test not released)

| Date | Method | Cooperation | minADE | minFDE | MR | Published | Upstream commit | Patches | Checkpoint (sha256) | Config | Seed | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-12 | V2X-Graph (official ckpt) | V2I | **1.046** | **1.787** | **0.254** | 1.05 / 1.79 / 0.25 | `b6cf34b` | 0001 (PyG `__inc__`) | `v2x-seq-tfd/v2i.ckpt` (`af78366b60243ada`) | ckpt hparams; `eval.py --batch_size 8` | 2022 (fixed in `eval.py`) | `tfd_val_v2i.log` |
| 2026-11-12 | V2X-Graph (official ckpt) | ego only | **1.160** | **2.021** | **0.303** | 1.16 / 2.02 / 0.30 | `b6cf34b` | 0001 | `v2x-seq-tfd/ego.ckpt` (`76b406977e3e1395`) | same | 2022 | `tfd_val_ego.log` |

| 2026-11-24 | HiVT + PP-VIC (official ckpt, DAIR-V2X-Seq "online") | V2I (rule-based fusion) | **1.264** | **2.344** | **0.354** | 1.26 / 2.34 / 0.35 (DAIR-V2X-Seq benchmark README) | DAIR-V2X-Seq `8a5b4f8` | DAIR 0001–0003 | `hivt_online.ckpt` (`627d2f050ca5e8f5`) | ckpt hparams; `eval.py` defaults (batch 32); `hivt-cu128` image, RTX 5090 | 2022 (fixed in `eval.py`) | `/raid/scratch/hivt_data/logs/eval/tfd_val_online_cu128_gpu1.log` |
| 2026-11-24 | HiVT (official ckpt, DAIR-V2X-Seq "no cooperation") | ego only | **1.436** | **2.524** | **0.361** | 1.44 / 2.52 / 0.36 (DAIR-V2X-Seq benchmark README) | DAIR-V2X-Seq `8a5b4f8` | DAIR 0001–0003 | `hivt_none.ckpt` (`1cafff37d2eb2220`) | car-only input (`vehicle-trajectories`); `eval.py` defaults; `hivt-cu128`, RTX 3090 | 2022 | `/raid/scratch/hivt_data/logs/eval/tfd_val_none.log` |
| 2026-11-24 | HiVT (official ckpt, DAIR-V2X-Seq "offline") | ego input, infra-pretrained | **1.392** | **2.227** | **0.317** | 1.39 / 2.23 / 0.32 (DAIR-V2X-Seq benchmark README) | DAIR-V2X-Seq `8a5b4f8` | DAIR 0001–0003 | `hivt_offline.ckpt` (`d627bc2668a8116e`) | same | 2022 | `/raid/scratch/hivt_data/logs/eval/tfd_val_offline.log` |

Both reproduce the paper to the reported precision (C2).
HiVT (C1): the official "online" checkpoint reproduces the DAIR-V2X-Seq benchmark number
exactly, and so do the "no cooperation" and "offline" checkpoints (car-only input).
Input for "online": `fusion_for_prediction.py` + `tfd_converter.py` (README, "HiVT"), then
HiVT's own processing. Preprocessing: `prepare_tfd_layout.sh`
→ `maps_merge.py` (DAIR-V2X-Seq `8a5b4f8`) → `generate_label.py` → `preprocess_parallel.py`
(`PYTHONHASHSEED=0`; output-identical to upstream `preprocess.py`, see BUILD_GOTCHAS.md).
Val caches: 10,229 scenarios in `/raid/scratch/v2xgraph_data/tfd/cooperative-vehicle-infrastructure/v2x_fusion/val/processed`.
Side metrics printed by `eval.py` (V2X association): V2I Precision 0.872 / Recall 0.872;
ego 0.864 / 0.858.

## V2X-Traj, val split (test not released)

| Date | Method | Cooperation | minADE | minFDE | MR | Published | Upstream commit | Patches | Checkpoint (sha256) | Config | Seed | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-12 | V2X-Graph (official ckpt) | ego only | 0.960 | 1.699 | 0.200 | 0.90 / 1.56 / 0.17 | `b6cf34b` | 0001 | `v2x-traj/ego.ckpt` minus 1 unused key (`7dcb6006b72be49c`; original `ego.ckpt`) | ckpt hparams; `eval.py --batch_size 8` | 2022 | `v2xtraj_val_ego.log` |
| 2026-11-12 | V2X-Graph (official ckpt) | V2I | **0.797** | **1.293** | **0.136** | 0.80 / 1.32 / 0.13 | `b6cf34b` | 0001 | `v2x-traj/v2i.ckpt` (`597d8f780afdd8de`) | same | 2022 | `v2xtraj_val_v2i.log` |
| 2026-11-12 | V2X-Graph (official ckpt) | V2V | **0.773** | **1.256** | **0.115** | 0.77 / 1.26 / 0.12 | `b6cf34b` | 0001 | `v2x-traj/v2v.ckpt` (`8d93636ac700c184`) | same | 2022 | `v2xtraj_val_v2v.log` |
| 2026-11-12 | V2X-Graph (official ckpt) | V2X | **0.714** | **1.126** | **0.105** | 0.72 / 0.13 (sic) / 0.11 | `b6cf34b` | 0001 | `v2x-traj/v2x.ckpt` (`1095ca57d4fd3c04`) | same | 2022 | `v2xtraj_val_v2x.log` |

V2I, V2V and V2X reproduce the published numbers (minFDE 1.126 confirms the README's
"0.13" is a typo for 1.13). **Ego-only does not** (+7 % minADE, +9 % minFDE, +18 % MR).
The released `ego.ckpt` has a parameter (`interpretable_graph._motion_embed`, 1×128)
that the released code no longer defines, so it was trained with an earlier version of
the code; strict loading fails until that key is dropped (copy at
`/raid/scratch/v2xgraph_data/ckpt_clean/v2x-traj/ego.ckpt`, strict load of all other
keys OK). Most likely the forward pass changed too, so this row is **not a valid
reproduction**; for the benchmark the V2X-Traj ego baseline must be retrained from the
released code. Association metrics (Precision / Recall): ego 0.525 / 0.506, V2I 0.749 /
0.757, V2V 0.755 / 0.762, V2X 0.753 / 0.761. Val caches: 2,020 scenarios in
`/raid/scratch/v2xgraph_data/v2x-traj/v2x_test/val/processed`.

## cu128 port validation (2026-11-16, RTX 5090)

Not benchmark numbers: these check that the `*-cu128` images (torch 2.7.1 + CUDA 12.8,
the only ones that run on the 5090) compute the same thing as the original images. Same
checkpoint, same preprocessed data, same seed; only image and card differ.

| Method / checkpoint | Split | Original image, RTX 3090 | cu128 image, RTX 5090 | Max difference |
| --- | --- | --- | --- | --- |
| V2X-Graph `v2x-seq-tfd/v2i.ckpt` (commit `b6cf34b`, patches 0001 + 0002) | TFD val | torch 1.12.1+cu116, PL 1.5.2: 1.0464418 / 1.7870295 / 0.2544726 | torch 2.7.1+cu128, PL 1.9.5: 1.0464418 / 1.7870294 / 0.2544726 | 1e-7 (minFDE) |
| QCNet `QCNet_AV2.ckpt` (official) | AV2 val, 24,988 scenarios | torch 2.0.1+cu118, PyG 2.3.0: minADE₆ 0.720117, minFDE₆ 1.252745, MR₆ 0.157396, brier-minFDE₆ 1.874043, minFDE₁ 4.316225 | torch 2.7.1+cu128, PyG 2.6.1, Python 3.10: identical to 6 decimals | 6e-8 |

Logs: `/raid/scratch/v2xgraph_data/logs/eval/tfd_val_v2i_cu128_gpu1.log`,
`outputs/qcnet_inference_cu128_gpu1/` (QCNet; the 3090 reference is `outputs/qcnet_inference/`).

Training smoke tests (40 steps + validation + checkpoint, both cards at the same time):
V2X-Graph TFD V2I, batch 4 — original image on the 3090 and cu128 on the 5090 both
complete, loss 8.8 → 6.0 on both; QCNet AV2 — cu128 image on the 3090 (batch 2) and on
the 5090 (batch 4, 9 GiB peak in these 40 steps) both complete. Same seed does **not**
give the same weights across the two torch versions, so a benchmark row must use one
image for all its seeds.

## Training speed (2026-11-24)

Not benchmark numbers. One full epoch of V2X-Graph, TFD train, V2I, `v2x-graph-cu128`,
batch 4 × accumulation 16, 12 workers, seed 2022, both cards at the same time, graph files
read from `/raid` (single 8 TB HDD):

| Card | Steps/s | Epoch (6,394 steps) | 64 epochs (estimate) |
| --- | --- | --- | --- |
| RTX 3090 | 1.21 | 88.3 min | ~94 h |
| RTX 5090 | 1.39 | 76.7 min | ~82 h |

Logs: `/raid/scratch/v2xgraph_data/logs/timing/`. No errors; peak allocated memory at
batch 4 is 8.9 GiB (nvidia-smi showed up to 23 / 30 GB, mostly the allocator's cache).

**Why the 5090 was barely faster.** Not the disk: with batches already in GPU memory the
5090 runs at the same 1.40 steps/s. The profiler puts 612 of 714 ms per step in one kernel,
the backward of `self.<lane attribute>_embed[index]` in `models/agent_lane_subgraph.py`:
690,000 indices into tables of 2–4 rows, which PyTorch's generic indexing backward handles
almost serially. Patch 0004 (V2X-Graph) and DAIR-V2X-Seq 0002 (HiVT, same code) use
`F.embedding` instead:

| Card | Original | With `F.embedding` | Speed-up |
| --- | --- | --- | --- |
| RTX 3090 | 1.24 steps/s | 5.91 steps/s | 4.8× |
| RTX 5090 | 1.39 steps/s | 11.17 steps/s | 8.0× |

Same computation: forward and loss identical (2.2361860 on the test batch). Gradients of
the three tables are closer to a float64 reference than the original's (max error
2.5e-8 – 3.0e-8 vs 6.2e-8 – 1.4e-7, gradient scale ~7e-3); all other parameters differ by
at most 5.5e-6, against 2.8e-6 between two runs of the unpatched code (atomic adds in PyG).

**After the fix the disk becomes the limit.** The DataLoader alone reads 7.4 batches/s
(29.6 scenarios/s) from `/raid` with 12 workers, below the 5090's 11.2, and two runs on the
same disk would share it. Real `train.py` on the 5090 with the fix: 3.54 steps/s from the
HDD. The train graph files were therefore moved to the NVMe (TFD 84 GB, V2X-Traj 25 GB;
copies verified by file count, total bytes and 300 random md5 each; HDD originals kept as
`processed.hdd_backup`). From the NVMe, 5090, real `train.py` (first minutes of an epoch):

| Dataset | Steps/s | Epoch | 64 epochs (training only) |
| --- | --- | --- | --- |
| TFD (6,394 steps) | 9.27 | ~11.5 min | ~12.3 h |
| V2X-Traj (1,516 steps) | 7.55 | ~3.4 min | ~3.6 h |

Down from ~82 h per TFD run on the 5090 before the fix.

## TFD val: full vs leakage-free subset (official checkpoints, 2026-11-24)

Protocol point 7. "Clean" = the 1,122 val scenarios with no train clip at the same
intersection within 60 s (`docs/data_checks/tfd_val_clean60s.txt`); "rest" = the other
9,107. Same checkpoints and settings as the rows above; `*-cu128` images. The size-weighted
mean of clean and rest equals the full-val number (checked).

| Method | Setting | Full val (10,229) | Rest (9,107) | Clean (1,122) | Clean vs rest, minFDE |
| --- | --- | --- | --- | --- | --- |
| V2X-Graph | V2I | 1.046 / 1.787 / 0.254 | 1.041 / 1.774 / 0.253 | 1.099 / 1.894 / 0.261 | +6.8 % |
| V2X-Graph | ego | 1.160 / 2.021 / 0.303 | 1.157 / 2.015 / 0.303 | 1.181 / 2.072 / 0.308 | +2.8 % |
| HiVT + PP-VIC | online (V2I, rule-based fusion) | 1.264 / 2.344 / 0.354 | 1.247 / 2.308 / 0.352 | 1.401 / 2.635 / 0.369 | +14.2 % |
| HiVT | no cooperation | 1.436 / 2.524 / 0.361 | 1.432 / 2.495 / 0.358 | 1.471 / 2.759 / 0.384 | +10.6 % |
| HiVT | offline (infra-pretrained, car-only input) | 1.392 / 2.227 / 0.317 | 1.391 / 2.210 / 0.315 | 1.397 / 2.361 / 0.331 | +6.8 % |

Reading (preliminary): every model is worse on the clean clips; the ranking of the five
does not change, but the gaps do. Cooperation helps less on clean clips (minFDE gain over
the same method without infrastructure: V2X-Graph rest −12.0 % / clean −8.6 %; HiVT
online vs no cooperation rest −7.5 % / clean −4.5 %), and HiVT's rule-based fusion loses
most (+14 %), so on clean clips HiVT "offline" beats "online" by 10 % instead of 4 %. Two caveats before this becomes a claim: (1) with 1,122 scenarios the standard
error of minFDE is a few centimetres, so differences under ~0.1 m need a per-scenario
paired test (eval.py only prints means; dump per-scenario errors next); (2) "clean" clips
differ from the rest in more than leakage (rarer times and intersections), so a
day-held-out retrain is the clean causal test.

Logs: `/raid/scratch/v2xgraph_data/logs/eval/subsets/`, `/raid/scratch/hivt_data/logs/eval/`.
