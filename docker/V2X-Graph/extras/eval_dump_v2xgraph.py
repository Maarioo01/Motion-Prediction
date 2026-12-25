#!/usr/bin/env python
"""Per-scenario evaluation of a V2X-Graph checkpoint (bench extra, not upstream).

Same model loading, data and metric definitions as V2X-Graph's eval.py: of the 6 predicted modes
of the target agent, take the one with the smallest final displacement; minADE is the mean error
of that mode, minFDE its final error, a miss is minFDE > 2.0 m. eval.py only prints the means;
this script keeps one row per scenario (same output format as eval_dump_hivt.py in the
DAIR-V2X-Seq extras), so subsets and paired comparisons need no further model runs.

Run in the v2x-graph(-cu128) service (working dir /workspace):
  python eval_dump_v2xgraph.py --dataset V2X-Seq-TFD --cooperation v2i \
      --root /workspace/data_staging/tfd/cooperative-vehicle-infrastructure --ckpt_path <ckpt> \
      --out /workspace/data_staging/eval_dump/<name> [--subset clean60=<id list>]
Writes <prefix>.csv (per-scenario metrics), <prefix>.npz (6 modes, probabilities, ground truth of
the target agent in its local frame) and <prefix>.json (means on full val, each subset and its
complement).
"""
import csv
import hashlib
import json
import os
from argparse import ArgumentParser

import numpy as np
import pytorch_lightning as pl
import torch
import torch.multiprocessing
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from datasets import TFDDataset
from datasets import V2XTrajDataset
from models.v2x_graph import V2XGraph

torch.multiprocessing.set_sharing_strategy('file_system')  # as eval.py
MISS_THRESHOLD = 2.0  # metres, as metrics/mr.py
SUPPORTED_COOPERATION = {'V2X-Seq-TFD': ['ego', 'v2i'], 'V2X-Traj': ['ego', 'v2i', 'v2v', 'v2x']}


def sha256_prefix(path, n=16):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


def means(m, sel):
    return {k: (int(sel.sum()) if k == 'n' else float(m[k][sel].mean()))
            for k in ('n', 'minADE', 'minFDE', 'MR', 'brier_minFDE', 'top1_ADE', 'top1_FDE')}


def main():
    parser = ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=list(SUPPORTED_COOPERATION))
    parser.add_argument('--cooperation', type=str, required=True)
    parser.add_argument('--root', type=str, required=True)
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--out', type=str, required=True, help='output prefix (no extension)')
    parser.add_argument('--batch_size', type=int, default=8)  # as eval.py
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda', help="'cuda' or 'cpu'")
    parser.add_argument('--subset', action='append', default=[],
                        help='name=path of a scenario-id list; means are also given on it and on its complement')
    args = parser.parse_args()
    assert args.cooperation in SUPPORTED_COOPERATION[args.dataset], 'Invalid cooperation'

    pl.seed_everything(2022)  # as eval.py; inference itself has no randomness (dropout off)
    model = V2XGraph.load_from_checkpoint(checkpoint_path=args.ckpt_path, cooperation=args.cooperation,
                                          parallel=False, map_location=args.device).to(args.device).eval()
    ds_cls = TFDDataset if args.dataset == 'V2X-Seq-TFD' else V2XTrajDataset
    dataset = ds_cls(root=args.root, split='val', local_radius=model.hparams.local_radius)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=args.device != 'cpu')

    out = {k: [] for k in ('seq_id', 'pred', 'prob', 'gt')}
    with torch.no_grad():
        for data in loader:
            data = data.to(args.device)
            y_hat, pi, _ = model(data)                       # [F, N, H, 4], [N, F] (logits), edges
            idx = data['agent_index']                        # one target agent per scenario
            out['pred'].append(y_hat[:, idx, :, :2].transpose(0, 1).cpu())   # [B, F, H, 2]
            out['prob'].append(F.softmax(pi[idx], dim=-1).cpu())             # [B, F]
            out['gt'].append(data.y[idx].cpu())  # rotated into the agent frame by forward()
            out['seq_id'].append(data['seq_id'].reshape(-1).cpu())
    seq_id = torch.cat(out['seq_id']).numpy().astype(np.int64)
    pred, prob, gt = (torch.cat(out[k]).numpy() for k in ('pred', 'prob', 'gt'))
    assert len(set(seq_id.tolist())) == len(seq_id) == len(dataset), 'one row per val scenario expected'

    err = np.linalg.norm(pred - gt[:, None], axis=-1)       # [S, F, H]
    fde_k = err[:, :, -1]
    best, top1 = fde_k.argmin(axis=1), prob.argmax(axis=1)
    rows = np.arange(len(seq_id))
    m = {'minADE': err[rows, best].mean(axis=-1), 'minFDE': fde_k[rows, best],
         'top1_ADE': err[rows, top1].mean(axis=-1), 'top1_FDE': fde_k[rows, top1]}
    m['MR'] = (m['minFDE'] > MISS_THRESHOLD).astype(np.float64)
    m['brier_minFDE'] = m['minFDE'] + (1.0 - prob[rows, best]) ** 2

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        nm = prob.shape[1]
        w.writerow(['seq_id', 'minADE', 'minFDE', 'MR', 'best_mode', 'p_best', 'brier_minFDE', 'top1_mode',
                    'top1_ADE', 'top1_FDE'] + [f'fde_m{k}' for k in range(nm)] + [f'p_m{k}' for k in range(nm)])
        for i in np.argsort(seq_id):
            w.writerow([int(seq_id[i]), f"{m['minADE'][i]:.6f}", f"{m['minFDE'][i]:.6f}", int(m['MR'][i]),
                        int(best[i]), f'{prob[i, best[i]]:.6f}', f"{m['brier_minFDE'][i]:.6f}", int(top1[i]),
                        f"{m['top1_ADE'][i]:.6f}", f"{m['top1_FDE'][i]:.6f}"]
                       + [f'{v:.6f}' for v in fde_k[i]] + [f'{v:.6f}' for v in prob[i]])
    np.savez_compressed(args.out + '.npz', seq_id=seq_id, pred=pred, prob=prob, gt=gt)

    summary = {'ckpt_path': args.ckpt_path, 'ckpt_sha256_16': sha256_prefix(args.ckpt_path), 'root': args.root,
               'dataset': args.dataset, 'cooperation': args.cooperation,
               'device': torch.cuda.get_device_name() if args.device != 'cpu' else 'cpu',
               'full': means(m, np.ones(len(seq_id), dtype=bool))}
    for spec in args.subset:
        name, path = spec.split('=', 1)
        ids = {int(line) for line in open(path) if line.strip()}
        sel = np.isin(seq_id, list(ids))
        summary[name] = means(m, sel)
        summary[f'not_{name}'] = means(m, ~sel)
        summary[name]['ids_missing_from_val'] = len(ids) - int(sel.sum())
    with open(args.out + '.json', 'w') as f:
        json.dump(summary, f, indent=1)
    for k, v in summary.items():
        if isinstance(v, dict) and 'minADE' in v:
            print(f"{k:>12}  n={v['n']:6d}  minADE {v['minADE']:.4f}  minFDE {v['minFDE']:.4f}  MR {v['MR']:.4f}  "
                  f"brier-minFDE {v['brier_minFDE']:.4f}")


if __name__ == '__main__':
    main()
