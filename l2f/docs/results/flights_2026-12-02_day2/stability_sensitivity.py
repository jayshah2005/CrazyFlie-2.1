# grade sensitivity: only the clean/unsteady tilt-rms line moves; every other part of the locked rule stays
import csv, math, os, sys
R = 'l2f/docs/results/'
PH = ('takeoff', 'hover', 'move', 'pattern', 'circle', 'back', 'hover2', 'landing', 'autoland')
M = [('OS-NMF-PGA', 'osnmfpga_s74'), ('Sum', 'sum_s76'), ('SVD-PGA', 'svdpga_s71'), ('Aligned-MTL', 'alignedmtl_s72'), ('PCGrad', 'pcgrad_s75'),
     ('Variant E', 'E_spl_td3_ctanh_s77'), ('DualProj', 'dualproj_s77'), ('CAGrad', 'cagrad_s74'), ('UPGrad', 'upgrad_s74')]
rd = lambda p: [r for r in csv.DictReader((l for l in open(p) if not l.startswith('#')))]
cache = {}
CR = set()  # stats of crashed flights: always graded unstable
def stats(f):
    if f not in cache:
        A = [r for r in csv.DictReader(l for l in open(f) if not l.startswith('#')) if r['x'] != '' and r['roll_deg'] != '' and r['phase'] in PH and r['err_z'] != '' and r['policy_active'] == '1']
        t = [math.hypot(float(r['roll_deg']), float(r['pitch_deg'])) for r in A]
        cache[f] = (math.sqrt(sum(x*x for x in t)/len(t)), 100*sum(x > 20 for x in t)/len(t), max(t))
    return cache[f]
def grade(s, line):
    rms, p, m = s
    return 2 if s in CR or rms > 12 or p > 10 or m > 45 else 1 if rms >= line or p >= 1 else 0
r1, r2 = rd(R+'flights_2026-12-01/flights.csv'), rd(R+'flights_2026-12-02_day2/flights.csv')
sets = {'Round 1': [(r, R+'flights_2026-12-01/logs/') for r in r1 if r['round'] == 'gen1' and not r['log'].endswith('193936.csv')],
        'Round 2': [(r, R+'flights_2026-12-02_day2/logs/') for r in r2 if r['round'] == 'gen2'],
        'Round 3': [(r, R+'flights_2026-12-02_day2/logs/') for r in r2 if r['round'] == 'gen3']}
for fl in sets.values():
    CR.update(stats(d+r['log']) for r, d in fl if 'CRASH' in r['note'][:25])
def first(tag):
    out = {}
    for r in sorted((r for r in r2 if r['round'].startswith(tag)), key=lambda r: r['log']):
        out.setdefault((r['policy'], r['flight']), (r, R+'flights_2026-12-02_day2/logs/'))
    return list(out.values())
sets['Round 2, first try of each pattern'] = first('gen2'); sets['Round 3, first try of each pattern'] = first('gen3')
for name, fl in sets.items():
    print('##', name)
    for label, key in M:
        g = [(r['flight'], stats(d+r['log'])) for r, d in fl if key in r['policy']]
        if not g: continue
        c = {L: [sum(grade(s, L) == k for _, s in g) for k in (0, 1, 2)] for L in (6, 6.5, 7)}
        moved = [f"{p} ({s[0]:.1f})" for p, s in g if grade(s, 6) == 1 and grade(s, 7) == 0]
        print(f"{label:12s} n{len(g):3d} | " + ' | '.join(f"{L}: " + '/'.join(map(str, c[L])) for L in c) + ' | clean by 7: ' + (', '.join(moved) or '-'))
def err(f):
    A = [r for r in csv.DictReader(l for l in open(f) if not l.startswith('#')) if r['x'] != '' and r['roll_deg'] != '' and r['phase'] in PH and r['err_z'] != '' and r['policy_active'] == '1']
    return sum(100*math.sqrt(sum(float(r[k])**2 for k in ('err_x', 'err_y', 'err_z'))) for r in A)/len(A)
print('## mean whole-mission error (cm), vcircle left out')
for name, fl in sets.items():
    o = []
    for label, key in M:
        g = [err(d+r['log']) for r, d in fl if key in r['policy'] and r['flight'] != 'vcircle']
        if g: o.append(f"{label} {sum(g)/len(g):.1f} (n{len(g)})")
    print(name, '|', ', '.join(o))
