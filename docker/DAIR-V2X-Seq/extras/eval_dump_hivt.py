#!/usr/bin/env python
"""Per-scenario evaluation of a HiVT checkpoint on V2X-Seq-TFD val (bench extra, not upstream).

Same model loading, data and metric definitions as projects/HiVT_plugin/eval.py: of the 6
predicted modes of the target agent, take the one with the smallest final displacement;
minADE is the mean error of that mode over the 50 future steps, minFDE its final error, and a
miss is minFDE > 2.0 m. eval.py only prints the means; this script keeps one row per scenario,
so subsets (the leakage-free clips, difficulty bins) and paired comparisons between checkpoints
need no further model runs.

Run from projects/HiVT_plugin (the working dir of the hivt-cu128 service):
  python /workspace/eval_dump_hivt.py --root <data root> --ckpt_path <ckpt> --out <prefix> \
      [--subset clean60=<file with one scenario id per line>]
Writes <prefix>.csv (per-scenario metrics), <prefix>.npz (the target agent's 6 predicted
modes, their probabilities and the ground truth, in the agent's local frame: origin at its
last observed position, x along its heading) and <prefix>.json (means on full val and on each
subset and its complement).
"""
import csv
import hashlib
import json
import os
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.getcwd())  # the plugin's own datasets/ and models/ packages

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch_geometric.data import DataLoader

from datasets import TFDDataset
from models.hivt import HiVT

MISS_THRESHOLD = 2.0  # metres, as metrics/mr.py


def sha256_prefix(path, n=16):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


def means(m, sel):
    return {'n': int(sel.sum()),
            'minADE': float(m['minADE'][sel].mean()),
            'minFDE': float(m['minFDE'][sel].mean()),
            'MR': float(m['MR'][sel].mean()),
            'brier_minFDE': float(m['brier_minFDE'][sel].mean()),
            'top1_ADE': float(m['top1_ADE'][sel].mean()),
            'top1_FDE': float(m['top1_FDE'][sel].mean())}


def main():
    parser = ArgumentParser()
    parser.add_argument('--root', type=str, required=True)
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--out', type=str, required=True, help='output prefix (no extension)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda', help="'cuda' or 'cpu' (when both cards are training)")
    parser.add_argument('--subset', action='append', default=[],
                        help='name=path of a scenario-id list; means are also given on it and on its complement')
    args = parser.parse_args()

    pl.seed_everything(2022)  # as eval.py; inference itself has no randomness (dropout off)
    model = HiVT.load_from_checkpoint(checkpoint_path=args.ckpt_path, parallel=True, map_location=args.device)
    model = model.to(args.device).eval()
    dataset = TFDDataset(root=args.root, split='val', local_radius=model.hparams.local_radius)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=args.device != 'cpu')

    out = {k: [] for k in ('seq_id', 'pred', 'prob', 'gt')}
    with torch.no_grad():
        for data in loader:
            data = data.to(args.device)
            y_hat, pi = model(data)                          # [F, N, 50, 4], [N, F] (logits)
            idx = data['agent_index']                        # one target agent per scenario
            out['pred'].append(y_hat[:, idx, :, :2].transpose(0, 1).cpu())   # [B, F, 50, 2]
            out['prob'].append(F.softmax(pi[idx], dim=-1).cpu())             # [B, F]
            out['gt'].append(data.y[idx].cpu())  # [B, 50, 2], rotated into the agent frame by forward()
            out['seq_id'].append(data['seq_id'].reshape(-1).cpu())
    seq_id = torch.cat(out['seq_id']).numpy().astype(np.int64)
    pred = torch.cat(out['pred']).numpy()
    prob = torch.cat(out['prob']).numpy()
    gt = torch.cat(out['gt']).numpy()
    assert len(set(seq_id.tolist())) == len(seq_id) == len(dataset), 'one row per val scenario expected'

    err = np.linalg.norm(pred - gt[:, None], axis=-1)       # [S, F, 50]
    fde_k = err[:, :, -1]
    best = fde_k.argmin(axis=1)
    top1 = prob.argmax(axis=1)
    rows = np.arange(len(seq_id))
    m = {'minADE': err[rows, best].mean(axis=-1),
         'minFDE': fde_k[rows, best],
         'top1_ADE': err[rows, top1].mean(axis=-1),
         'top1_FDE': fde_k[rows, top1]}
    m['MR'] = (m['minFDE'] > MISS_THRESHOLD).astype(np.float64)
    m['brier_minFDE'] = m['minFDE'] + (1.0 - prob[rows, best]) ** 2

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        F_ = prob.shape[1]
        w.writerow(['seq_id', 'minADE', 'minFDE', 'MR', 'best_mode', 'p_best', 'brier_minFDE', 'top1_mode',
                    'top1_ADE', 'top1_FDE'] + [f'fde_m{k}' for k in range(F_)] + [f'p_m{k}' for k in range(F_)])
        for i in np.argsort(seq_id):
            w.writerow([int(seq_id[i]), f"{m['minADE'][i]:.6f}", f"{m['minFDE'][i]:.6f}", int(m['MR'][i]),
                        int(best[i]), f'{prob[i, best[i]]:.6f}', f"{m['brier_minFDE'][i]:.6f}", int(top1[i]),
                        f"{m['top1_ADE'][i]:.6f}", f"{m['top1_FDE'][i]:.6f}"]
                       + [f'{v:.6f}' for v in fde_k[i]] + [f'{v:.6f}' for v in prob[i]])
    np.savez_compressed(args.out + '.npz', seq_id=seq_id, pred=pred, prob=prob, gt=gt)

    summary = {'ckpt_path': args.ckpt_path, 'ckpt_sha256_16': sha256_prefix(args.ckpt_path), 'root': args.root,
               'device': torch.cuda.get_device_name() if args.device != 'cpu' else 'cpu',
               'hparams': {k: v for k, v in model.hparams.items() if isinstance(v, (int, float, str, bool))},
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
