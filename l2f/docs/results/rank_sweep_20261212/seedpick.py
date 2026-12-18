"""Seed rule (seed_selection.txt 2026-12-07) for one arm: c6 <= median c6; lowest e1 with c1x, c1.5x, c12 <= 2%."""
import csv, re, statistics as st, sys
from pathlib import Path
pat, ev, arm = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
C12_9 = len(sys.argv) > 4 and sys.argv[4] == 'c12_9ckpt'   # 12-06 rule: c12 over 1.2M-2M (9 checkpoints); 12-07 rule: last 3
rows = [r for r in csv.DictReader(l for l in pat.open() if not l.startswith('#')) if r['condition'] == 'full' and r['arm'] == arm]
LINE = re.compile(r'INFO \| (\d+)\s+crash\s+(\d+).*?\| crash\s+(\d+).*?\| crash\s+(\d+)')
def crash(f, sel):
    v = [(int(m.group(1)), [int(m.group(i)) for i in (2, 3, 4)]) for m in LINE.finditer(f.read_text())]
    v = sel(v); return st.mean(x for _, c in v for x in c)
S = {}
for s in range(70, 78):
    held = [r for r in rows if int(r['seed']) == s and r['pattern'] != 'circle']
    e1 = st.median(float(r['err']) for r in held if float(r['speed']) == 1 and float(r['err']) >= 0)
    c1 = st.mean(float(r['crash']) for r in held if float(r['speed']) == 1)
    c15 = st.mean(float(r['crash']) for r in held if float(r['speed']) == 1.5)
    c6 = crash(ev / f'{arm}_s{s}_simopts_d6.txt', lambda v: [x for x in v if x[0] >= 1_200_000])
    c12 = crash(ev / f'{arm}_s{s}_simopts_d12.txt', (lambda v: [x for x in v if x[0] >= 1_200_000]) if C12_9 else (lambda v: sorted(v)[-3:]))
    S[s] = dict(e1=e1, c1=c1, c15=c15, c6=c6, c12=c12)
med = st.median(v['c6'] for v in S.values())
keep = [s for s in S if S[s]['c6'] <= med]
ok = [s for s in keep if max(S[s]['c1'], S[s]['c15'], S[s]['c12']) <= 2]
pick = min(ok, key=lambda s: S[s]['e1']) if ok else min(keep, key=lambda s: (max(S[s]['c1'], S[s]['c15'], S[s]['c12']), S[s]['e1']))
print(f'{arm} PICK s{pick} ({"passes" if ok else "NONE PASS, fallback"}) median c6 {med:.1f}%')
for s, v in S.items():
    print(f"  {'*' if s == pick else ' '}s{s}: e1 {v['e1']:.1f} c1x {v['c1']:.0f} c1.5x {v['c15']:.0f} c12 {v['c12']:.1f} c6 {v['c6']:.1f}"
          f"{'  kept' if s in keep else ''}{'  passes' if s in ok else ''}")
