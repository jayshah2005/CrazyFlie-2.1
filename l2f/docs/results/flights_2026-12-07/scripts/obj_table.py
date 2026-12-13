"""Objective-grouped all-metrics table from a rank_obj.py output. Run: python obj_table.py OBJ_OUTPUT"""
import re, statistics as st, collections, sys
d = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list))); ov = {}; grp = {}; task = None
for l in open(sys.argv[1]):
    l = l.split('INFO | ')[-1]
    m = re.match(r'== (.+?)  \(', l)
    if m: task = m[1]; continue
    if l.startswith('== overall'): task = 'overall'; continue
    m = re.match(r'\s+\d+\. (\S+(?: E)?)\s+flights (\d+) crashes (\d+)(.*)', l)
    if m and task != 'overall':
        for k, v in re.findall(r'(\w+) ([\d.]+)', m[4].split('metric rank')[-1]):
            d[m[1]][task][k].append(float(v))
    m = re.match(r'\s+(\S+(?: E)?)\s+time ([\d.]+)\s+precision ([\d.]+)\s+efficiency ([\d.]+)\s+safety ([\d.]+)', l)
    if m and task == 'overall': grp[m[1]] = m.groups()[1:]
    m = re.match(r'\s+(\S+(?: E)?)\s+rounds (\S*)\s+tasks (\d+)\s+flights (\d+)\s+crashes (\d+)\s+mean place ([\d.]+)\s+wins (\d+)', l)
    if m and task == 'overall': ov[m[1]] = m.groups()[1:]
pat = ['vcircle', 'dhelix', 'vsine', 'fast circle', 'lissa32', 'eight3d', 'helix 3x']; allt = pat + ['waypoints']; wp = ['waypoints']
def avg(p, k, ts):
    v = [x for t in ts for x in d[p][t].get(k, [])]
    return st.mean(v) if v else None
cols = [('T: lag (s)', 'lag', pat, '%.2f'), ('T: WP arrival (s)', 'arrive_s', wp, '%.2f'), ('T: WP legs (%)', 'legs', wp, '%.0f'),
        ('P: error (cm)', 'err', pat, '%.1f'), ('P: height bias (cm)', 'height_bias', allt, '%.1f'), ('P: WP final (cm)', 'end_err', wp, '%.1f'), ('P: WP overshoot (cm)', 'overshoot', wp, '%.1f'),
        ('E: hover jitter', 'jitter', allt, '%.3f'), ('E: motor chatter (%)', 'chatter', allt, '%.1f'), ('E: wobble', 'wobble', allt, '%.2f'),
        ('S: tilt rms (°)', 'tilt_rms', allt, '%.1f'), ('S: tilt max (°)', 'tilt_max', allt, '%.1f'), ('S: rot rms (°/s)', 'rot_rms', allt, '%.0f'), ('S: rot max (°/s)', 'rot_max', allt, '%.0f'),
        ('S: motor saturation (%)', 'saturation', allt, '%.1f'), ('S: yaw offset (°)', 'yaw_off', allt, '%.1f')]
print('| Place | Policy | Score | Wins | Flights | Crashes | Time | Precision | Efficiency | Safety | ' + ' | '.join(c[0] for c in cols) + ' |')
print('|' + '---|' * (10 + len(cols)))
for i, (p, (rounds, tasks, fl, cr, score, wins)) in enumerate(sorted(ov.items(), key=lambda x: float(x[1][4]))):
    vals = [(fmt % avg(p, k, ts)) if avg(p, k, ts) is not None else '—' for _, k, ts, fmt in cols]
    print(f'| {i+1} | {p} | {score} | {wins} | {fl} | {cr} | ' + ' | '.join(grp.get(p, ('—',) * 4)) + ' | ' + ' | '.join(vals) + ' |')
