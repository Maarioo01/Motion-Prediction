#!/usr/bin/env python
"""Parallel version of the HiVT plugin's per-scenario processing (bench extra, not upstream).

The dataset classes process serially on first use (~3 scenarios/s). This calls the same
function, process_argoverse(split, raw_path, DAIRV2XMap(), local_radius) -> TemporalData ->
torch.save, from a pool of workers; one output file per scenario, written atomically, and
scenarios already done are skipped (resumable). Output is what the dataset class would write.

  --dataset car   datasets/tfd_dataset.py       (TFDDataset: car view / fused tracks)
  --dataset road  datasets/tfd_dataset_road.py  (TFDInfraDataset: single-infrastructure view,
                                                 used by the "offline" pretraining)
Layout as the classes expect: <root>/<split>/data/*.csv in, <root>/<split>/processed/*.pt out.
Run from projects/HiVT_plugin (the modules find the map API via sys.path ".."), with
PYTHONHASHSEED=0 like the other preprocessing:
  PYTHONHASHSEED=0 python /workspace/preprocess_parallel_hivt.py --dataset road \
      --root /workspace/data_staging/tfd_road --split train --workers 10
"""
import argparse
import importlib
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

MODULES = {'car': 'datasets.tfd_dataset', 'road': 'datasets.tfd_dataset_road'}
_state = {}


def _init(module):
    mod = importlib.import_module(module)
    _state['mod'] = mod
    _state['dm'] = mod.DAIRV2XMap()
    _state['TemporalData'] = importlib.import_module('utils').TemporalData


def _one(job):
    split, raw_path, out_dir, radius = job
    kwargs = _state['mod'].process_argoverse(split, raw_path, _state['dm'], radius)
    data = _state['TemporalData'](**kwargs)
    out = os.path.join(out_dir, str(kwargs['seq_id']) + '.pt')
    torch.save(data, out + '.tmp')
    os.replace(out + '.tmp', out)
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=list(MODULES), required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--local_radius', type=float, default=50)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--limit', type=int, default=0, help='process only the first N pending scenarios (test)')
    args = p.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        print('warning: PYTHONHASHSEED is not 0; lane order may differ from other runs', flush=True)
    raw_dir = os.path.join(args.root, args.split, 'data')
    out_dir = os.path.join(args.root, args.split, 'processed')
    os.makedirs(out_dir, exist_ok=True)
    done = {f[:-3] for f in os.listdir(out_dir) if f.endswith('.pt')}
    todo = sorted(f for f in os.listdir(raw_dir) if f.endswith('.csv') and f[:-4] not in done)
    if args.limit:
        todo = todo[:args.limit]
    print(f'{args.split}: {len(done)} done, {len(todo)} to process', flush=True)
    jobs = [(args.split, os.path.join(raw_dir, f), out_dir, args.local_radius) for f in todo]
    n = 0
    with Pool(args.workers, initializer=_init, initargs=(MODULES[args.dataset],), maxtasksperchild=500) as pool:
        for n, _ in enumerate(pool.imap_unordered(_one, jobs, chunksize=8), 1):
            if n % 2000 == 0:
                print(f'{n}/{len(jobs)}', flush=True)
    print(f'{args.split}: processed {n}; now {len(os.listdir(out_dir))} files in {out_dir}', flush=True)


if __name__ == '__main__':
    main()
