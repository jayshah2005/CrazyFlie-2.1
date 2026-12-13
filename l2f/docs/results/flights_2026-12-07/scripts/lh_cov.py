"""Lighthouse-coverage check: per policy, pattern error on all samples vs only on samples with Lighthouse in view
for the last SETTLE s, and the estimate jump when Lighthouse comes back after a gap (proxy for the hidden drift).
Run from repo root: python lh_cov.py "<comma list of NAMEs>"  (pattern tasks only, completed flights)"""
import os, csv, sys, math, statistics as st, collections, importlib.util
sys.argv = [sys.argv[0], 'err', sys.argv[1]] if len(sys.argv) > 1 else sys.argv
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rank_1207_nohard.py')).read().split('att = collections.Counter()')[0]
exec(src)
SETTLE, GAP, H = 15, 15, 15   # samples at 50 Hz: 0.3 s settle, gap >= 0.3 s, jump window 0.3 s
out = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if len(r) < 8: continue
    f, pol, lab, s, note = r[0], r[1].split(' ')[0], r[4], r[5], r[6]; ts = f[27:33]
    if lab in SKIPLAB or ts in SKIPF or pol not in NAME or lab.startswith('hardSum16'): continue
    if note.startswith(('EXCLUDE', 'INVALID', 'DROPPED', 'SUSPECT', 'NOT FLOWN')) or 'dropped' in lab: continue
    p = NAME[pol] + ('-1207' if pol == 'obj9_osnmfpga_r4_s75' and '_20261207_' in f else '')
    if ONLY and p not in ONLY: continue
    t = task(s)
    if not t or t == 'waypoints' or crashed(ts, note): continue
    d = [x for x in csv.DictReader(l for l in open(r[7] + 'logs/' + f) if not l.startswith('#')) if x['phase'] == 'pattern' and x['err_x'] and x['lh_active']]
    if len(d) < 50: continue
    e = [math.sqrt(sum(float(x['err_' + a]) ** 2 for a in 'xyz')) * 100 for x in d]
    lh = [int(x['lh_active']) > 0 for x in d]
    run_ = 0; cov = []
    for i, v in enumerate(lh):
        run_ = run_ + 1 if v else 0
        cov.append(run_ > SETTLE)
    E = [[float(x['err_' + a]) for a in 'xyz'] for x in d]
    dE = lambda i, j: math.dist(E[i], E[j]) * 100
    jumps = []; gap = 0
    for i, v in enumerate(lh):
        if not v: gap += 1; continue
        if gap >= GAP and i + H < len(d) and i > 0: jumps.append(dE(i - 1, i + H))
        gap = 0
    base = [dE(i, i + H) for i in range(len(d) - H) if all(cov[i:i + H + 1])]
    o = out[p]; o['drop'].append(100 * (1 - sum(lh) / len(lh))); o['err_all'].append(st.mean(e))
    if sum(cov) >= 25: o['err_cov'].append(st.mean(x for x, c in zip(e, cov) if c)); o['err_cov_t'].append((t, st.mean(x for x, c in zip(e, cov) if c)))
    o['cov_frac'].append(100 * sum(cov) / len(cov)); o['jumps'] += jumps; o['base'] += base
    o['err_drop'] += [x for x, v in zip(e, lh) if not v]
m = lambda v: f'{st.mean(v):6.1f}' if v else '     —'
md = lambda v: f'{st.median(v):6.1f}' if v else '     —'
print(f'{"policy":14s} flights drop%  settled%  err_all  err_covered  err_in_dropout  reacq_jump(med,n)  normal_0.3s_change')
for p, o in sorted(out.items(), key=lambda kv: st.mean(kv[1]['err_cov']) if kv[1]['err_cov'] else 99):
    print(f'{p:14s} {len(o["drop"]):5d} {m(o["drop"])} {m(o["cov_frac"])}   {m(o["err_all"])}   {m(o["err_cov"])} ({len(o["err_cov"])}fl)  {m(o["err_drop"])}       {md(o["jumps"])} ({len(o["jumps"]):3d})       {md(o["base"])}')
