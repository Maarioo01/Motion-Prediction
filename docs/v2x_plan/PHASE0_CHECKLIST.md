# Phase 0 checklist — "V2X ground floor" (Nov 2026 – Jan 2027)

Working tracker for Phase 0 of the plan in [`INFORME_PLAN_DE_RUTA_V2X.md`](INFORME_PLAN_DE_RUTA_V2X.md)
(section 12.1). Tick items here as they are done, with the date and a one-line note
(where the data lives, the commit, the number obtained). Keep the Spanish report as the
source of *why*; this file is the source of *what is done*.

**Gate to leave Phase 0:** two published V2X-Seq numbers reproduced within ±5 %
(HiVT and V2X-Graph with its checkpoint).

## A. Data (real datasets only)

- [x] **A1. V2X-Seq-TFD** (trajectory forecasting part of V2X-Seq, ~51k cooperative
      scenarios, 10 s at 10 Hz). Find the access route from Spain (official repo
      `AIR-THU/DAIR-V2X-Seq` says free download is for mainland China; look for the
      international application form / OpenDataLab / other official mirror). Download to
      `/raid/datasets/V2X-Seq-TFD`.
      *2026-11-10: access route found — public Drive folder linked from `AIR-THU/DAIR-V2X`
      and `AIR-THU/V2X-Graph` (train + val, ~31 GB split zip, no form). Download blocked
      for now by Drive's per-file quota; see `docs/DATASETS.md`.*
      *2026-11-11: done — via Mario's Drive copy. `/raid/datasets/V2X-Seq-TFD/V2X-Seq-TFD`,
      125 GB; cooperative view 25,574 train / 10,229 val, 28 maps; zip passes `unzip -t`.*
- [x] **A2. V2X-Traj** (~10k scenarios, 2 vehicles + infrastructure, 28 intersections).
      Linked from `AIR-THU/V2X-Graph` (Google Drive). Download to `/raid/datasets/V2X-Traj`.
      *2026-11-10: done — `/raid/datasets/V2X-Traj/v2x-traj`, 6062 train / 2020 val
      scenarios (test not released), zip passes `unzip -t`.*
- [x] **A3. Real-data-only cleanup**: OPV2V and any simulated/synthetic data removed from
      disk (see CLAUDE.md "Datasets" for the keep/delete list). `docs/DATASETS.md` updated.
      *2026-11-11: done — OPV2V, `training_20s`, 4 staging folders, pretraining-synthetic
      and 4 archived images deleted (~3.1 TB on `/raid`, 61 GB on `/`). AV1 kept until the
      HiVT sanity check.*
      *2026-12-25: AV1 (`/raid/argoverse1_1`, 327 GB) deleted too, with Mario's yes (the HiVT
      check used the V2X-Seq checkpoints, C1).*

## B. Methods in the bench

- [x] **B1. Archive** the configs not needed for the V2X plan into `docker/_archive/`
      (out of `setup.sh` and `docker-compose.yml`). See CLAUDE.md "Methods".
      *2026-11-10: 9 configs moved with `git mv`; restore notes in
      `docker/_archive/README.md`. Active: qcnet, cmp (both pass `verify.sh`). CMP's OPV2V
      mount removed. Images, `repos/` clones and staging data untouched (A3).*
- [x] **B2. Add V2X-Graph** (`AIR-THU/V2X-Graph`, code + checkpoint) as a Docker service.
      *2026-11-12: service `v2x-graph` (Python 3.10, torch 1.12.1+cu116, GPU0), passes
      `verify.sh`; all 6 checkpoints fetched via LFS. Upstream commit `b6cf34b`,
      DAIR-V2X-Seq `8a5b4f8`, argoverse-api `f886ac5`. TFD layout/maps/labels/caches in
      `/raid/scratch/v2xgraph_data`. Build notes in `BUILD_GOTCHAS.md`.*
- [x] **B3. Add V2INet** (`xichennn/V2I_trajectory_prediction`, already in `setup.sh --all`).
      *2026-11-25: service `v2inet-cu128` (reuses the v2x-graph cu128 image), passes
      `verify.sh` on both cards. Upstream `0b07863` + 4 patches (hard-coded map path; the
      released model cannot be built, `rotate=` argument; `F.embedding` speed fix; `train.py`
      seed / `last.ckpt`). No checkpoint released, so the retrain is the reproduction (paper,
      Table 2: 1.19 / 1.98 / 0.27; batch 32, lr 1e-3, 1 cross-view layer). It does no
      association: car and roadside tracks are separate nodes. Data in
      `/raid/scratch/v2inet_data` (parallel processing, ~80 GB). Seed 2022 queued on the 5090
      for the night of 11-25 (`docs/RESULTS.md`, ledger).*
- [ ] **B4. Add Co-MTP** (`xiaomiaozhang/Co-MTP`, code only; note its 3 s → 5 s @ 5 Hz
      protocol and its use of the AV's ground-truth future as "plan" — privileged info).
      *2026-12-25: code read (commit `8d0937f`), no image yet. Besides the AV's true future
      (`--use_planning`, on by default), its "future fusion" (`--use_other_fut` /
      `--v2x_prediction`, on by default) feeds the **true future trajectories of the other
      agents**, shifted by a fixed 0.2 m ("noise" in the code), in training and evaluation.
      It samples 20 windows per clip (current frames 30–49: 3 s history, 5 s future) for
      training *and* validation, so its numbers are not on the official window (5 s history,
      future = frames 51–100). Stack: Python 3.8, torch 1.10 + CUDA 11.3, DGL 0.7.2,
      TensorFlow (3090-only unless ported). Published training: 45 epochs, 5–6 days on
      4 × RTX 4090. Under our protocol only its history fusion is admissible, on the official
      window (1 window per clip, about 20× cheaper). Decision for Mario: cite only, or retrain
      that variant.*
      *2026-12-26: Mario: retrain it on the official window, with and without the
      ground-truth future inputs. Image built (`co-mtp`, authors' stack, 3090 only: no cu128
      because DGL's CUDA wheels are gone), patch 0001 (hard-coded map paths), writable layout
      in `/raid/scratch/comtp_data`, its own preprocessing queued (CPU). It also scores every
      agent within 50 m of the ego car, not the target agent. Plan: keep its 3 s history and use
      current frame 49 (the official window, no model change); evaluation adapter still to
      write (BUILD_GOTCHAS "Co-MTP").*
- [x] **B5. HiVT** baseline (`ZikangZhou/HiVT`) — check whether V2X-Seq's own baseline code
      already provides it before adding a separate service.
      *2026-11-10: it does — `AIR-THU/DAIR-V2X-Seq` `projects/HiVT_plugin` (PP-VIC eval
      scripts); no checkpoint in the repo.*
      *2026-11-24: the repo's `docs/benchmarks/vic-traj-forecasting/README.md` links three
      official HiVT checkpoints on Google Drive (no cooperation 1.44 / 2.52 / 0.36, online
      PP-VIC 1.26 / 2.34 / 0.35, offline 1.39 / 2.23 / 0.32). First attempts hit Drive's
      "too many downloads" quota; downloaded the same evening to
      `/raid/scratch/hivt_data/checkpoints_official/`. Service `hivt-cu128` (v2x-graph cu128
      image), DAIR-V2X-Seq patches 0001–0003. HiVT here needs its own pipeline:
      rule-based fusion (`tools/trajectory_fusion/fusion_for_prediction.py`) +
      `tools/data_converter/tfd_converter.py`, then HiVT's Argoverse-style processing.
      Plan (decision 7 of the 2026-11-18 review): build it directly as a cu128 image.*

## C. Reproduction (the gate)

- [x] **C1.** HiVT on V2X-Seq: number obtained vs published (V2X-Graph paper, Table 1:
      1.12 / 1.97 / 0.30 for HiVT + PP-VIC).
      *2026-11-24: reproduced — official DAIR-V2X-Seq "online" (PP-VIC) checkpoint on TFD
      val: 1.264 / 2.344 / 0.354 vs published 1.26 / 2.34 / 0.35 (`docs/RESULTS.md`).
      With C2 this meets the Phase 0 gate (two published V2X-Seq numbers within ±5 %).
      The V2X-Graph Table 1 number has no checkpoint; it becomes a paper-1 data point.*
      *2026-11-24: three different published HiVT + PP-VIC numbers on the same val split:
      V2X-Seq paper Table 3 1.27 / 2.36 / 0.35, DAIR-V2X-Seq repo 1.26 / 2.34 / 0.35 (with
      checkpoint), V2X-Graph Table 1 1.12 / 1.97 / 0.30 (no checkpoint). Gate target: the
      repo number, by evaluating its released checkpoint (cheap, verifiable); the V2X-Graph
      number needs a retrain and becomes a paper-1 data point.*
- [x] **C2.** V2X-Graph checkpoint on V2X-Seq: number obtained vs published (1.05 / 1.79 / 0.25).
      *2026-11-12: reproduced on TFD val — V2I 1.046 / 1.787 / 0.254, ego-only 1.160 /
      2.021 / 0.303 (published 1.16 / 2.02 / 0.30). Commit `b6cf34b` + one compatibility
      patch (PyG 2.x `__inc__` signature); details in [`docs/RESULTS.md`](../RESULTS.md).
      Also V2X-Traj val: V2I / V2V / V2X reproduce (0.80 / 1.29 / 0.14, 0.77 / 1.26 / 0.12,
      0.71 / 1.13 / 0.10); the released ego checkpoint does not (0.96 / 1.70 / 0.20 vs
      0.90 / 1.56 / 0.17; it predates the released code) → retrain ego there.*
- [ ] **C3.** Record for every run: upstream commit hash, config, seed, split, number.
      *2026-12-26: V2X-Graph V2I retrained from scratch (released code, protocol, seed 2022)
      ends at 1.61 / 2.96 / 0.43 vs published 1.05 / 1.79 / 0.25 although data, settings and the
      training step check out (BUILD_GOTCHAS "V2X-Graph"); diagnostics running. HiVT offline
      added to the plan (Mario, 2026-12-26): pretraining data processed, seed 2022 queued.*
      *2026-11-12: ledger started in [`docs/RESULTS.md`](../RESULTS.md) (ongoing).*
      *2026-12-25: first benchmark row under the protocol: HiVT online, 3 seeds, last
      checkpoint, 1.264 ± 0.012 / 2.350 ± 0.034 / 0.357 ± 0.006 (official checkpoint
      1.264 / 2.344 / 0.354). Per-scenario evaluation and paired tests
      (`docs/analysis/eval_summary.py`). Queued on both cards (`docs/protocol_runs/`): HiVT
      car-only seeds 2023–2024, V2INet 3 seeds (`--grad_checkpoint`, fixes its out-of-memory
      crash), V2X-Graph V2I and ego 3 seeds each.*

## D. Warm-up and side tasks

- [ ] **D1. CMP on V2V4Real only**: validate the released checkpoint (Track A of
      `docs/TRAINING_PLAN.md`), then Arm A of
      [`FIRST_EXPERIMENT_PROPOSAL.md`](../FIRST_EXPERIMENT_PROPOSAL.md) (enable the
      query-based decoder instead of the `rows[:6]` slice). 1–2 weeks max.
- [ ] **D2.** Email to the GaussianCaR colleague proposing option B (report section 6.2),
      meeting to agree interface and authorship. Option C still to review (comment C3 in
      the report).
