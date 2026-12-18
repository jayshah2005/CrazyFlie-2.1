"""OBJECTIVE-GROUPED ranking (2026-12-09, user): policy-only metrics (battery dropped), each mapped to the
reward group of l2f/py/moo.py GROUPS4 / GROUP4_OF; per task: crash rate first, then the mean of the 4 group scores
(group score = mean metric place in that group). Run: python rank_obj.py obj "<names>"
Final ranking over all rounds (12-06/07). Run from the repo root.
Per task: primary key = crash rate (crashes / attempts, lower better); then the equal-weight mean of
metric places, each metric averaged over the policy's completed flights. Overall = mean task place."""
import csv, subprocess, re, sys, collections, statistics as st
PY = sys.executable; S = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
D = 'l2f/docs/results/flights_2026-12-06/'
D7 = 'l2f/docs/results/flights_2026-12-07/'
D14 = 'l2f/docs/results/flights_2026-12-14/'   # OS-NMF-PGA rank 5, 16 objectives (official, user 2026-12-14)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else 'err'   # 'err' (12-06 metric set) or 'pathlag' (distance to path + lag instead of err)
ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 else None
rows = [r + [D] for r in csv.reader(l for l in open(D + 'flights.csv') if not l.startswith('#'))][1:] + \
       [r + [D7] for r in csv.reader(l for l in open(D7 + 'flights.csv') if not l.startswith('#'))][1:] + \
       [r + [D14] for r in csv.reader(l for l in open(D14 + 'flights.csv') if not l.startswith('#'))][1:]
SKIPLAB = {'control (after drone check)', 'condition-check', 'control', 'anchor', 'hard-vertical', 'diagnostic (Mac-trained s73)', 'setup-error', 'not-flown', 'excluded', 'hardOSNMF9rep'}
SKIPF = {'161911', '162232', '162700', '162903'}  # AMTL helix flights without Lighthouse (invalid)
FAIL = {'151652', '172705', '172004', '172225', '173843', '174359', '174615', '180333', '182559'}  # round-1 crashes / Ctrl-C before crash
NAME = {'obj9_osnmfpga_r4_s75': 'OS-NMF9', 'E_spl_td3_ctanh_s77': 'Variant E', 'obj9_sum_s76': 'Sum9',
        'obj9_svdpga_r4_s75': 'SVD-PGA9', 'obj9_alignedmtl_s77': 'Aligned-MTL9', 'obj9_upgrad_s77': 'UPGrad9', 'obj9_dualproj_s71': 'DualProj9',
        'obj9_pcgrad_s73': 'PCGrad9', 'obj9_cagrad_s73': 'CAGrad9',
        'obj16b_osnmfpga_r4_s77': 'OS-NMF16b', 'obj20_osnmfpga_r4_s77': 'OS-NMF20', 'obj16b_sum_s77': 'Sum16b', 'obj20_sum_s73': 'Sum20', 'obj16b_pcgrad_s74': 'PCGrad16b', 'obj16b_cagrad_s71': 'CAGrad16b', 'obj16b_dualproj_s76': 'DualProj16b', 'obj16b_svdpga_r4_s72': 'SVD16b', 'obj20_pcgrad_s74': 'PCGrad20', 'obj20_cagrad_s74': 'CAGrad20', 'obj20_dualproj_s77': 'DualProj20', 'obj20_svdpga_r4_s74': 'SVD20', 'obj16b_alignedmtl_s74': 'AMTL16b', 'obj20_alignedmtl_s74': 'AMTL20', 'obj16b_upgrad_s74': 'UPG16b', 'obj20_upgrad_s77': 'UPG20', 'obj16b_E_td3_ctanh_s71': 'E16b', 'obj20_E_td3_ctanh_s74': 'E20', 'obj16b_osnmfpga_r5_s72': 'OS-NMF16-r5', 'obj9_osnmfpga_r5_s74': 'OS-NMF9-r5'}
ORDER = ['vcircle', 'dhelix', 'vsine', 'fast circle', 'lissa32', 'eight3d', 'helix 3x', 'waypoints']


def task(s):
    if '--waypoints' in s: return 'waypoints'
    if '--max-yaw-deg' in s: return None
    g = lambda k, d: (re.search(k + r' (\S+)', s) or [None, d])[1]
    return {('vcircle', '1.5', '1.5'): 'vcircle', ('dhelix', '1.5', '1.5'): 'dhelix', ('vsine', '1.5', '1.5'): 'vsine',
            ('circle', '1.5', '2.5'): 'fast circle', ('lissa32', '1.5', '2.5'): 'lissa32', ('eight3d', '1.5', '2.5'): 'eight3d',
            ('helix', '1.5', '3'): 'helix 3x'}.get((g('--pattern', None), g('--pattern-size', '1'), g('--pattern-speed', '1')))


def crashed(ts, note):
    if ts in FAIL: return True
    s = note.split(';')
    h = s[1].strip() if s[0].startswith('ROUND') and len(s) > 1 else s[0]
    return h.upper().startswith('CRASH')


def run(a): return subprocess.run([PY] + a, capture_output=True, text=True).stdout


att = collections.Counter(); crs = collections.Counter(); acc = collections.defaultdict(list); rounds = collections.defaultdict(set)
for r in rows:
    if len(r) < 7: continue
    f, pol, lab, s, note = r[0], r[1].split(' ')[0], r[4], r[5], r[6]
    ts = f[27:33]
    if lab in SKIPLAB or ts in SKIPF or pol not in NAME or lab.startswith('hardSum16'): continue
    if note.startswith(('EXCLUDE', 'INVALID', 'DROPPED', 'SUSPECT', 'NOT FLOWN')) or 'dropped' in lab: continue
    if ONLY and (NAME[pol] + ('-1207' if pol == 'obj9_osnmfpga_r4_s75' and '_20261207_' in f else '')) not in ONLY: continue
    LD = r[7] + 'logs/'
    t = task(s)
    if not t: continue
    p = NAME[pol] + ('-1207' if pol == 'obj9_osnmfpga_r4_s75' and '_20261207_' in f else ''); k = (t, p); att[k] += 1
    rounds[p].add(lab.split('-')[0] if lab.startswith(('R2-', 'R3-')) else 'R1')
    if crashed(ts, note): crs[k] += 1; continue
    rep = run(['l2f/sim/flight_report.py', LD + f])
    g = lambda key: (lambda m: float(m[1]) if m else None)(re.search(key + r' ([\d.]+)', rep))
    c = run([f'{S}/chk.py', LD + f])
    pm = re.search(r'^(?:pattern|waypoint) .*tilt rms\s+([\d.]+) max\s+([\d.]+)', c, re.M)
    if pm is None: print('NO PATTERN', f, p, t, note[:80]); continue
    d = {'jitter': g('jitter'), 'tilt_rms': float(pm[1]), 'tilt_max': float(pm[2])}
    if t == 'waypoints':
        d.update(arrive_s=g('wp_arrive10_s'), legs=g('wp_arrived10_pct'), overshoot=g('wp_overshoot_cm'), end_err=g('wp_final_cm'))
        # waypoint wobble (2026-12-08, user): tilt minus its 0.5 s moving average, rms, over the waypoint phase
        import math as _m2
        W_ = [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#')) if x['phase'] == 'waypoint']
        ro_ = [float(x['roll_deg']) for x in W_]; pi_ = [float(x['pitch_deg']) for x in W_]
        wb_ = [_m2.hypot(ro_[i] - st.mean(ro_[i-12:i+13]), pi_[i] - st.mean(pi_[i-12:i+13])) for i in range(12, len(W_) - 12)]
        d['wobble'] = _m2.sqrt(st.mean(x * x for x in wb_))
    else:
        w = re.search(r'wobble rms ([\d.]+)', run([f'{S}/wob.py', LD + f]))
        if VARIANT in ('err', 'ext'):
            d.update(err=g('pattern_cm'), wobble=float(w[1]))
        if VARIANT == 'obj':
            import math as _m
            R_ = [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#')) if x['phase'] == 'pattern']
            P_ = [(float(x['x']), float(x['y']), float(x['z'])) for x in R_]
            Q_ = [(p[0] + float(x['err_x']), p[1] + float(x['err_y']), p[2] + float(x['err_z'])) for p, x in zip(P_, R_)]
            t_ = [float(x['drone_ms']) / 1000 for x in R_]; hz = (len(t_) - 1) / (t_[-1] - t_[0])
            kk = min(range(0, 61, 2), key=lambda j: st.mean(_m.dist(P_[i], Q_[i - j]) for i in range(j, len(P_))))
            # path distance with a time window (2026-12-14, user): per drone sample (every 3rd), the distance to the
            # nearest TARGET point from 1.2 s before to 0.2 s after (the lag search range), so delay is not counted
            # here (it is the time group's lag) and crossing parts of the path from other moments do not match.
            wb, wa = int(round(1.2 * hz)), int(round(0.2 * hz))
            path = 100 * st.mean(min(_m.dist(P_[i], Q_[j]) for j in range(max(0, i - wb), min(len(Q_), i + wa + 1)))
                                 for i in range(0, len(P_), 3))
            d.update(err=g('pattern_cm'), path=path, lag=kk / hz, wobble=float(w[1]))
        elif VARIANT != 'obj':
            import math as _m
            R_ = [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#')) if x['phase'] == 'pattern']
            P_ = [(float(x['x']), float(x['y']), float(x['z'])) for x in R_]
            Q_ = [(p[0] + float(x['err_x']), p[1] + float(x['err_y']), p[2] + float(x['err_z'])) for p, x in zip(P_, R_)]
            t_ = [float(x['drone_ms']) / 1000 for x in R_]; hz = (len(t_) - 1) / (t_[-1] - t_[0])
            path = 100 * st.mean(min(_m.dist(p, q) for q in Q_) for p in P_[::3])
            kk = min(range(0, 61, 2), key=lambda j: st.mean(_m.dist(P_[i], Q_[i - j]) for i in range(j, len(P_))))
            d.update(path=path, lag=kk / hz, wobble=float(w[1]))
    if VARIANT in ('ext', 'obj'):
        # extended telemetry (2026-12-08, user): rotation rate rms / max, height bias, yaw offset (pattern or waypoint
        # phase), motor saturation (share of samples with a motor <= 5 % or >= 95 %), battery sag (idle -> hover) and
        # drain per minute (whole flight)
        import math as _m3
        AL_ = [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#'))]
        ph_ = 'waypoint' if t == 'waypoints' else 'pattern'
        P_ = [x for x in AL_ if x['phase'] == ph_ and x['policy_active'] in ('1', 'True', 'true')]
        gy_ = [_m3.sqrt(float(x['gyro_x'])**2 + float(x['gyro_y'])**2 + float(x['gyro_z'])**2) for x in P_]
        d['rot_rms'] = _m3.sqrt(st.mean(v * v for v in gy_)); d['rot_max'] = max(gy_)
        d['height_bias'] = abs(st.mean(float(x['err_z']) for x in P_)) * 100
        d['yaw_off'] = st.mean(abs(float(x['yaw_deg'])) for x in P_)
        d['saturation'] = 100 * st.mean(any(float(x[f'm{j}']) <= 0.05 * 65535 or float(x[f'm{j}']) >= 0.95 * 65535 for j in range(1, 5)) for x in P_)
        vb_ = [(x['phase'], float(x['vbat'])) for x in AL_ if x['vbat'] not in ('', 'None')]
        idle_ = [v for p, v in vb_ if p in ('idle', 'sit')]; hov_ = [v for p, v in vb_ if p == 'hover']
        fl_ = [x for x in AL_ if x['phase'] not in ('idle', 'sit', 'landed', 'ground') and x['vbat'] not in ('', 'None')]
        post_ = [v for p, v in vb_ if p in ('landed', 'ground')]
        v0_ = max(idle_[:5]) if idle_ else float(fl_[0]['vbat'])
        vend_ = st.mean(post_[-5:]) if post_ else float(fl_[-1]['vbat'])
        dur_ = (float(fl_[-1]['drone_ms']) - float(fl_[0]['drone_ms'])) / 1000
        Mo_ = [[float(x[f'm{j}']) / 65535 for j in range(1, 5)] for x in P_]
        d['chatter'] = 100 * st.mean(abs(Mo_[i][j] - Mo_[i-1][j]) for i in range(1, len(Mo_)) for j in range(4))
        d['batt_sag'] = v0_ - (st.mean(hov_) if hov_ else st.mean(float(x['vbat']) for x in fl_))
        d['batt_drain'] = (v0_ - vend_) / (dur_ / 60) if dur_ > 5 else 0.0
    if VARIANT == 'mission':
        import math as _m
        R_ = [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#'))
              if x['policy_active'] in ('1', 'True', 'true') and x['phase'] not in ('idle', 'sit', 'ground', 'landed')]
        ro = [float(x['roll_deg']) for x in R_]; pi = [float(x['pitch_deg']) for x in R_]
        tl = [_m.hypot(a, b) for a, b in zip(ro, pi)]
        h = 12; wb = []
        for i in range(h, len(R_) - h):
            wb.append(_m.hypot(ro[i] - st.mean(ro[i-h:i+h+1]), pi[i] - st.mean(pi[i-h:i+h+1])))
        M = [[float(x[f'm{j}']) / 65535 for j in range(1, 5)] for x in R_]
        chat = st.mean(abs(M[i][j] - M[i-1][j]) for i in range(1, len(M)) for j in range(4))
        keep = {kk: d[kk] for kk in ('legs', 'overshoot', 'end_err') if kk in d}
        if t != 'waypoints': keep['err'] = g('pattern_cm')
        d = {**keep, 'm_wobble': _m.sqrt(st.mean(x * x for x in wb)), 'm_tilt_rms': _m.sqrt(st.mean(x * x for x in tl)),
             'm_tilt_max': max(tl), 'm_chatter': chat,
             'landing_err': (lambda A, L: 100 * _m.hypot(float(L[-1]['x']) - float(A[0]['x']), float(L[-1]['y']) - float(A[0]['y'])) if L else None)(
                 [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#'))],
                 [x for x in csv.DictReader(l for l in open(LD + f) if not l.startswith('#')) if x['phase'] == 'landing'])}
    if VARIANT == 'obj':
        d.pop('batt_sag', None); d.pop('batt_drain', None)
    acc[k].append(d)

HIGHER = {'legs'}
# 2026-12-14 (user): height bias is reported but no longer ranked. It is already inside the 3D tracking error
# (err = |target - estimate| in 3D, as L2F's e), so ranking it as well counted height twice. Applies to every set.
NOT_RANKED = {'height_bias', 'err'}
# 2026-12-14 (user): precision on pattern tasks ranks the windowed path distance ('path'), not the time-indexed error
# ('err', still reported): err also contains the delay, which the time group's lag already counts.
# metric -> reward group (l2f/py/moo.py GROUP4_OF): time = 'time' part; precision = position, position_z, progress;
# efficiency = action_rate, angular_acceleration, zigzag; safety = orientation, orientation_yaw, angular_velocity, thrust_headroom
GROUPS = ['time', 'precision', 'efficiency', 'safety']
GRP = {'lag': 'time', 'arrive_s': 'time', 'legs': 'time',
       'err': 'precision', 'path': 'precision', 'height_bias': 'precision', 'end_err': 'precision', 'overshoot': 'precision',
       'jitter': 'efficiency', 'chatter': 'efficiency', 'wobble': 'efficiency',
       'tilt_rms': 'safety', 'tilt_max': 'safety', 'rot_rms': 'safety', 'rot_max': 'safety', 'saturation': 'safety', 'yaw_off': 'safety'}
gscore = {}
overall = collections.defaultdict(list)
for t in ORDER:
    pols = sorted({p for (tt, p) in att if tt == t})
    ok = {p: {m: st.mean(x[m] for x in acc[(t, p)]) for m in acc[(t, p)][0]} for p in pols if acc[(t, p)]}
    mets = list(next(iter(ok.values())).keys())
    rmets = [m for m in mets if m not in NOT_RANKED]   # metrics that count for the places (others are reported only)
    avg = {}
    for p in ok:
        rk = []
        for m in rmets:
            vals = [ok[q][m] for q in ok]
            better = sum(1 for v in vals if (v > ok[p][m] if m in HIGHER else v < ok[p][m]))
            rk.append(1 + better + (sum(1 for v in vals if v == ok[p][m]) - 1) / 2)
        if VARIANT == 'obj':
            gs = {gname: st.mean(r_ for r_, m in zip(rk, rmets) if GRP[m] == gname) for gname in GROUPS if any(GRP[m] == gname for m in rmets)}
            gscore[(t, p)] = gs; avg[p] = st.mean(gs.values())
        else:
            avg[p] = st.mean(rk)
    rate = {p: crs[(t, p)] / att[(t, p)] for p in pols}
    ranked = sorted(pols, key=lambda p: (rate[p], avg.get(p, 99)))
    print(f'== {t}  (metrics: {", ".join(mets)})')
    for i, p in enumerate(ranked):
        k = (t, p); n = len(pols)
        line = f'  {i+1}. {p:13s} flights {att[k]} crashes {crs[k]}'
        if p in ok and VARIANT == 'obj': line += '  groups ' + ' '.join(f'{gn[:4]} {gv:.2f}' for gn, gv in gscore[k].items())
        if p in ok: line += f'  metric rank {avg[p]:.2f}  ' + '  '.join(f'{m} {ok[p][m]:.3g}' for m in mets)
        print(line)
        overall[p].append((t, i + 1, n))
print('== overall (mean task place, lower = better)')
if VARIANT == 'obj':
    print('   mean group place over tasks: ' + ', '.join(GROUPS))
    for p in sorted(overall, key=lambda p: st.mean(a[1] for a in overall[p])):
        print(f'   {p:13s} ' + '  '.join(f'{gn} {st.mean(gscore[(t, p)][gn] for t in ORDER if (t, p) in gscore):.2f}' for gn in GROUPS))
for p, v in sorted(overall.items(), key=lambda x: st.mean(a[1] for a in x[1])):
    tot = sum(att[(t, p)] for t in ORDER); c = sum(crs[(t, p)] for t in ORDER)
    print(f'  {p:13s} rounds {",".join(sorted(rounds[p]))}  tasks {len(v)}  flights {tot}  crashes {c}  mean place {st.mean(a[1] for a in v):.2f}  wins {sum(1 for a in v if a[1]==1)}  '
          + ' '.join(f'{a[0]}:{a[1]}/{a[2]}' for a in v))

# 2026-12-15: export the per-flight metrics (for the paper tables, l2f/docs/results/paper/make_tables.py)
if __import__('os').environ.get('L2F_DUMP_JSON'):
    import json
    key = lambda k: f'{k[0]}|{k[1]}'
    json.dump({'acc': {key(k): v for k, v in acc.items()}, 'att': {key(k): v for k, v in att.items()},
               'crs': {key(k): v for k, v in crs.items()}, 'rounds': {p: sorted(r) for p, r in rounds.items()}},
              open(__import__('os').environ['L2F_DUMP_JSON'], 'w'), indent=1)
