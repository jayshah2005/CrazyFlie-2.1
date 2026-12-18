"""Per-task steadiness metrics from the screen CSVs (flight-style definitions, sim at 100 Hz, t >= 1 s, flown episodes).
tilt rms/max (deg), wobble = rms of roll/pitch minus their 0.5 s centred moving average (deg), rotation rate rms/max
(|omega|, deg/s), chatter = mean |motor step| (%), saturation = % motor samples >= 0.98 or <= 0.02, yaw offset = mean
|yaw| after 3 s (deg); error / lag from the evaluator summary; crash % = episodes ended early."""
import re, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); DUR = 12.0
TASKS = ['vcircle', 'dhelix', 'vsine', 'circle', 'lissa32', 'eight3d', 'helix']
M = ['crash', 'err', 'lag', 'tilt_rms', 'tilt_max', 'wobble', 'rot_rms', 'rot_max', 'chatter', 'sat', 'yaw_off']
res = {}
for f in sorted(D.glob('*.csv')):
    name = f.stem.rsplit('_', 1)[0]
    summ = (D / (f.stem + '.txt')).read_text()
    a = np.genfromtxt(f, delimiter=',', names=True, dtype=None, encoding=None)
    for task in sorted(set(a['pattern'])):
        b = a[a['pattern'] == task]
        m = re.search(rf'pattern {task}\s+episodes (\d+): crashed (\d+); error mean ([-\d.]+) cm.*?lag ([-\d.]+) cm', summ)
        eps = sorted(set(b['episode'])); vals = {k: [] for k in M[3:]}
        for e in eps:
            c = b[b['episode'] == e]
            if c['t'][-1] < DUR - 0.05:   # crashed
                continue
            k = c['t'] >= 1; r, p = np.radians(c['roll']), np.radians(c['pitch'])
            tilt = np.degrees(np.arccos(np.clip(np.cos(r) * np.cos(p), -1, 1)))[k]
            ker = np.ones(51) / 51
            wob = [(x - np.convolve(x, ker, 'same'))[k][25:-25] for x in (c['roll'], c['pitch'])]
            w = np.sqrt(c['wx'] ** 2 + c['wy'] ** 2 + c['wz'] ** 2)[k]
            u = np.stack([c['u1'], c['u2'], c['u3'], c['u4']], 1)
            vals['tilt_rms'].append(np.sqrt(np.mean(tilt ** 2))); vals['tilt_max'].append(tilt.max())
            vals['wobble'].append(np.sqrt(np.mean(wob[0] ** 2 + wob[1] ** 2)))
            vals['rot_rms'].append(np.sqrt(np.mean(w ** 2))); vals['rot_max'].append(w.max())
            vals['chatter'].append(100 * np.mean(np.abs(np.diff(u[k], axis=0))))
            vals['sat'].append(100 * np.mean((u[k] >= 0.98) | (u[k] <= 0.02)))
            vals['yaw_off'].append(np.mean(np.abs(c['yaw'][c['t'] >= 3])))
        res[(name, task)] = {'crash': 100 * int(m.group(2)) / int(m.group(1)), 'err': float(m.group(3)), 'lag': float(m.group(4)),
                             **{k: float(np.median(v)) if v else float('nan') for k, v in vals.items()}}
names = sorted({n for n, _ in res}, key=lambda n: (not n.startswith('dual'), not n.startswith('osnmf16b'), n))
print('task     policy            ' + ' '.join(f'{k:>8}' for k in M))
for t in TASKS:
    for n in names:
        if (n, t) in res:
            print(f'{t:8} {n:17} ' + ' '.join(f'{res[(n, t)][k]:8.2f}' for k in M))
    print()
print('MEAN over 7 tasks')
for n in names:
    print(f'{"all":8} {n:17} ' + ' '.join(f'{np.mean([res[(n, t)][k] for t in TASKS]):8.2f}' for k in M))

# flight-style grouped ranking among the compared policies (crash first, then mean of 4 group places)
G = {'time': ['lag'], 'precision': ['err'], 'efficiency': ['chatter', 'wobble'],
     'safety': ['tilt_rms', 'tilt_max', 'rot_rms', 'rot_max', 'sat', 'yaw_off']}
cmp = sys.argv[2].split(',') if len(sys.argv) > 2 else names
def places(vals):
    return [1 + sum(v2 < v for v2 in vals) + 0.5 * (sum(v2 == v for v2 in vals) - 1) for v in vals]
task_place = {n: [] for n in cmp}; gsum = {n: {g: [] for g in G} for n in cmp}
for t in TASKS:
    gs = {}
    for g, ks in G.items():
        mp = np.mean([places([abs(res[(n, t)][k]) if k == 'lag' else res[(n, t)][k] for n in cmp]) for k in ks], axis=0)
        for n, p in zip(cmp, mp):
            gsum[n][g].append(p)
        gs[g] = mp
    score = np.mean([gs[g] for g in G], axis=0)
    key = [(res[(n, t)]['crash'], s) for n, s in zip(cmp, score)]
    for n, p in zip(cmp, places(key)):
        task_place[n].append(p)
print('\nGROUPED RANKING (sim, %s): mean task place; mean group place time / precision / efficiency / safety' % ', '.join(cmp))
for n in sorted(cmp, key=lambda n: np.mean(task_place[n])):
    print(f'  {n:17} {np.mean(task_place[n]):.2f}  | ' + '  '.join(f'{g} {np.mean(gsum[n][g]):.2f}' for g in G)
          + '  | per task ' + ' '.join(f'{t}:{p:g}' for t, p in zip(TASKS, task_place[n])))
