"""Do the single-view parts of V2X-Seq-TFD overlap in time with the cooperative val split?

Some baselines train on another part of the release: DAIR-V2X-Seq's HiVT "offline" pretrains on
single-infrastructure/trajectories/train. If those clips cover the same intersection at the same
time as cooperative val clips, that model has seen val scenes (from the roadside) during
training, and the leakage-free subset (defined against cooperative train only) is not
leakage-free for it. For every cooperative val clip this finds the nearest clip start of each
other set at the same intersection, and reports how many are within 10 s (the clips overlap in
time: a clip lasts 9.9 s) and within 60 s, for all val clips and for the clean60 subset.

Mounts: /data/tfd (V2X-Seq-TFD root, ro), /w (this folder: reads tfd_val_clean60s.txt, writes
cross_set_overlap.json). Reads only the first row of each scenario.
"""
import bisect, glob, json, os

ROOT = '/data/tfd'
SETS = {
    'cooperative train (vehicle view)': 'cooperative-vehicle-infrastructure/vehicle-trajectories/train',
    'single-infrastructure train': 'single-infrastructure/trajectories/train',
    'single-infrastructure val': 'single-infrastructure/trajectories/val',
    'single-vehicle train': 'single-vehicle/trajectories/train',
}
VAL = 'cooperative-vehicle-infrastructure/vehicle-trajectories/val'


def first_row(path):
    with open(path) as f:
        h = f.readline().strip().split(',')
        r = dict(zip(h, f.readline().strip().split(',')))
    return float(r['timestamp']), r.get('intersect_id', '')


def starts(rel):
    out = {}
    for f in glob.glob(os.path.join(ROOT, rel, '*.csv')):
        t, x = first_row(f)
        out.setdefault(x, []).append(t)
    for v in out.values():
        v.sort()
    return out


def min_gap(ts, t):
    k = bisect.bisect_left(ts, t)
    return min([abs(ts[j] - t) for j in (k - 1, k) if 0 <= j < len(ts)] or [float('inf')])


val = {os.path.basename(f)[:-4]: first_row(f) for f in glob.glob(os.path.join(ROOT, VAL, '*.csv'))}
clean = {line.strip() for line in open('/w/tfd_val_clean60s.txt') if line.strip()}
report = {'val clips': len(val), 'clean60 clips': len(clean & set(val))}
for name, rel in SETS.items():
    by_x = starts(rel)
    gaps = {sid: min_gap(by_x.get(x, []), t) for sid, (t, x) in val.items()}
    row = {'clips in set': sum(len(v) for v in by_x.values()),
           'intersections shared with val': len(set(by_x) & {x for _, x in val.values()})}
    for label, ids in (('all val', list(val)), ('clean60', [s for s in val if s in clean])):
        n = len(ids)
        row[f'{label}: overlapping in time (< 10 s)'] = f'{sum(gaps[s] < 10 for s in ids)} ({100 * sum(gaps[s] < 10 for s in ids) / n:.1f} %)'
        row[f'{label}: within 60 s'] = f'{sum(gaps[s] < 60 for s in ids)} ({100 * sum(gaps[s] < 60 for s in ids) / n:.1f} %)'
    report[name] = row
    print(name, json.dumps(row, indent=1), flush=True)
json.dump(report, open('/w/cross_set_overlap.json', 'w'), indent=1)
