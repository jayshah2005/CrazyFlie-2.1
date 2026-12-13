"""Rank sweep: flight tasks in sim (pattern_test CSVs) + waypoint test, per objective set and rank.

Usage: python rank_tasks.py <csv dir> <wp dir> [condition]
CSVs named pattern_rank{K}_{group}.csv; wp logs ablation_rank{K}_20261211.log.
Per rank: crash % (mean over 7 pattern tasks x seeds x last 3 checkpoints), and over flown episodes
the median error / max error / lag / du per task, then the mean over tasks. Seed spread: per-seed mean
error over the 7 tasks (median over that seed's 3 checkpoints per task); min / median / max across seeds.
"""
import csv
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

d, wpd = Path(sys.argv[1]), Path(sys.argv[2])
cond = sys.argv[3] if len(sys.argv) > 3 else 'full'
TASKS = ['vcircle', 'dhelix', 'vsine', 'circle', 'lissa32', 'eight3d', 'helix']
NAMES = {'circle': 'fastcirc', 'lissa32': 'lissa'}

for K in (9, 16, 20):
    rows = []
    for f in sorted(d.glob(f'pattern_rank{K}_*.csv')):
        with f.open() as fh:
            rows += [r for r in csv.DictReader(l for l in fh if not l.startswith('#')) if r['condition'] == cond]
    wp = {}
    log = (wpd / f'ablation_rank{K}_20261211.log').read_text()
    for m in re.finditer(r'waypoint wp08L\s+\| arm osnmfpga_r(\d+)_split16 \| crashed\s+([\d.]+)%.*?arrived 5 cm\s+([\d.]+)% in ([\d.]+) s'
                         r'.*?overshoot\s+([\d.]+) cm\s+final error\s+([\d.]+) cm', log):
        wp[int(m.group(1))] = tuple(float(x) for x in m.groups()[1:])
    print(f'\n=== {K} objectives, condition {cond} (7 pattern tasks; waypoints = wp08L) ===')
    hdr = (f'{"rank":>4} | {"crash%":>6} | ' + ' '.join(f'{NAMES.get(t, t):>8}' for t in TASKS)
           + f' | {"mean err":>8} {"max err":>7} {"lag":>5} {"du":>6} | seed err min/med/max | wp crash arr5 time final')
    print(hdr)
    by = defaultdict(list)
    for r in rows:
        by[(int(re.search(r'_r(\d+)_', r['arm']).group(1)), r['pattern'])].append(r)
    for rank in range(1, K + 1):
        crash, errs, maxs, lags, dus, cells = [], [], [], [], [], []
        seed_err = defaultdict(list)
        for t in TASKS:
            sel = by.get((rank, t), [])
            if not sel:
                cells.append(f'{"-":>8}')
                continue
            crash += [float(r['crash']) for r in sel]
            flown = [r for r in sel if float(r['err']) >= 0]
            e = st.median(float(r['err']) for r in flown) if flown else float('nan')
            c = st.mean(float(r['crash']) for r in sel)
            cells.append(f'{e:5.1f}' + ('*' if c >= 5 else ' ') + f'{c:2.0f}'[-2:] if c >= 1 else f'{e:8.1f}')
            errs.append(e)
            maxs.append(st.median(float(r['max']) for r in flown))
            lags.append(st.median(float(r['lag']) for r in flown))
            dus.append(st.median(float(r['du']) for r in flown))
            for s in {r['seed'] for r in sel}:
                fs = [float(r['err']) for r in flown if r['seed'] == s]
                if fs:
                    seed_err[s].append(st.median(fs))
        se = sorted(st.mean(v) for v in seed_err.values() if len(v) == len(TASKS))
        w = wp.get(rank)
        wps = f'{w[0]:4.1f}% {w[1]:4.1f}% {w[2]:4.2f}s {w[4]:4.1f}cm' if w else '-'
        print(f'{rank:>4} | {st.mean(crash):6.2f} | ' + ' '.join(cells)
              + f' | {st.mean(errs):8.2f} {st.mean(maxs):7.1f} {st.mean(lags):5.1f} {st.mean(dus):6.4f} | '
              + (f'{se[0]:5.1f} {st.median(se):5.1f} {se[-1]:5.1f}' if se else '-') + f' | {wps}')
print('\ncells: median tracking error (cm) over flown episodes; "12.3 4" = 4% crashes (* if >= 5%)')
