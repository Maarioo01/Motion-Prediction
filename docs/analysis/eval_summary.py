#!/usr/bin/env python3
"""Summaries and paired comparisons from per-scenario evaluation files (bench extras eval_dump_*.py).

Each input CSV has one row per val scenario (seq_id, minADE, minFDE, MR, ...). This script prints
  1. the means of every run on full val, on a subset (e.g. the leakage-free clips) and on the rest;
  2. for groups of runs (e.g. the 3 seeds of one row): mean and sample std over the runs (runs named in
     --group or --pair are loaded even if not in --runs);
  3. paired differences between runs on the same scenarios, with a 95 % interval
     (mean difference +- 1.96 x std of the per-scenario differences / sqrt(n)).

Usage:
  python3 docs/analysis/eval_summary.py --dir /raid/scratch/hivt_data/eval_dump \
      --subset docs/data_checks/tfd_val_clean60s.txt \
      --group "HiVT online=online_s2022,online_s2023,online_s2024" \
      --pair official_online:online_s2022 ...
Run names are the CSV file names without extension.
"""
import argparse
import csv
import os

import numpy as np

METRICS = ('minADE', 'minFDE', 'MR')


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    seq = np.array([int(r['seq_id']) for r in rows])
    order = np.argsort(seq)
    return seq[order], {m: np.array([float(r[m]) for r in rows])[order] for m in METRICS}


def fmt(v):
    return ' / '.join(f'{v[m]:.3f}' for m in METRICS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True, help='folder with <run>.csv files')
    p.add_argument('--subset', required=True, help='file with one scenario id per line')
    p.add_argument('--runs', nargs='*', help='runs to list (default: all CSVs in --dir)')
    p.add_argument('--group', action='append', default=[], help='"name=run1,run2,..." (mean and std over runs)')
    p.add_argument('--pair', action='append', default=[], help='"runA:runB" (paired difference A - B)')
    args = p.parse_args()

    runs = args.runs or sorted(f[:-4] for f in os.listdir(args.dir) if f.endswith('.csv'))
    # runs named only in --group / --pair are loaded too
    extra = [r for g in args.group for r in g.split('=', 1)[1].split(',')] + [r for p in args.pair for r in p.split(':')]
    runs = runs + [r for r in dict.fromkeys(extra) if r not in runs]
    data = {r: load(os.path.join(args.dir, r + '.csv')) for r in runs}
    seq0 = next(iter(data.values()))[0]
    for r, (seq, _) in data.items():
        assert np.array_equal(seq, seq0), f'{r}: different scenario set'
    sub_ids = {int(line) for line in open(args.subset) if line.strip()}
    views = {'full': np.ones(len(seq0), bool), 'subset': np.isin(seq0, list(sub_ids))}
    views['rest'] = ~views['subset']
    print(f"scenarios: full {len(seq0)}, subset {views['subset'].sum()}, rest {views['rest'].sum()}\n")

    print('1. Means (minADE / minFDE / MR)')
    print(f"{'run':>20} | {'full':^23} | {'subset':^23} | {'rest':^23}")
    for r, (_, m) in data.items():
        print(f'{r:>20} | ' + ' | '.join(fmt({k: m[k][sel].mean() for k in METRICS}) for sel in views.values()))

    if args.group:
        print('\n2. Groups: mean (sample std) over runs')
        for g in args.group:
            name, members = g.split('=', 1)
            members = members.split(',')
            cells = []
            for sel in views.values():
                per_run = np.array([[data[r][1][k][sel].mean() for k in METRICS] for r in members])
                mu, sd = per_run.mean(0), per_run.std(0, ddof=1) if len(members) > 1 else np.zeros(3)
                cells.append(' / '.join(f'{a:.3f} ({b:.3f})' for a, b in zip(mu, sd)))
            print(f'{name:>20} [{len(members)} runs] | ' + ' | '.join(cells))

    if args.pair:
        print('\n3. Paired differences A - B on the same scenarios: mean [95 % interval]')
        for pr in args.pair:
            a, b = pr.split(':')
            out = []
            for vname, sel in views.items():
                cells = []
                for k in METRICS:
                    d = data[a][1][k][sel] - data[b][1][k][sel]
                    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
                    cells.append(f'{k} {d.mean():+.3f} [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]')
                out.append(f'  {vname:>6}: ' + ', '.join(cells))
            print(f'{a} - {b}')
            print('\n'.join(out))


if __name__ == '__main__':
    main()
