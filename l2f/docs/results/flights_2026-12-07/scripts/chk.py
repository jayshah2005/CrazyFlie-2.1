import csv, math, statistics as st, sys
F=sys.argv[1]
R=[r for r in csv.DictReader(l for l in open(F) if not l.startswith('#'))]
pol=[r for r in R if r['policy_active'] in ('1','True','true')]
n=len(pol)
print('lighthouse: both %.0f%%, one %.0f%%, none %.0f%%' % tuple(100*sum(r['lh_active']==v for r in pol)/n for v in ('3','2','0')))
prev=None; big=[]
for r in pol:
    p=(float(r['x']),float(r['y']),float(r['z']))
    if prev and math.dist(p,prev)>0.05: big.append(round(math.dist(p,prev)*100))
    prev=p
print('jumps >5cm:', len(big), big[:6])
tilt_all=[]
for ph in dict.fromkeys(r['phase'] for r in pol):
    s=[r for r in pol if r['phase']==ph]
    tilt=[math.hypot(float(r['roll_deg']),float(r['pitch_deg'])) for r in s]
    if ph=='pattern': tilt_all=tilt
    print(f"{ph:9s} n={len(s):4d} ez {st.mean(float(r['err_z']) for r in s)*100:+5.1f} cm  exy {st.mean(math.hypot(float(r['err_x']),float(r['err_y'])) for r in s)*100:4.1f} cm  tilt rms {math.sqrt(st.mean(t*t for t in tilt)):4.1f} max {max(tilt):4.1f}  both-LH {100*st.mean(r['lh_active']=='3' for r in s):3.0f}%")
if tilt_all:
    rms=math.sqrt(st.mean(t*t for t in tilt_all)); p20=100*st.mean(t>20 for t in tilt_all); mx=max(tilt_all)
    g='unstable' if (rms>12 or p20>10 or mx>45) else 'clean' if (rms<6 and p20<1) else 'unsteady'
    g7='unstable' if (rms>12 or p20>10 or mx>45) else 'clean' if (rms<7 and p20<1) else 'unsteady'
    print(f"pattern grade: today's rule (clean rms<7) {g7}; locked 12-01 rule (clean rms<6) {g} (rms {rms:.1f}, >20deg {p20:.1f}%, max {mx:.1f})")
for ph in ['hover','pattern']:
    s=[r for r in pol if r['phase']==ph]
    if not s: continue
    m=[float(r[f'm{i}']) for r in s for i in range(1,5)]
    y=[float(r['yaw_deg']) for r in s]
    print(f"{ph:8s} motor cmd mean {st.mean(m)/655.35:4.0f}%  sd {st.pstdev(m)/655.35:4.0f}%  near zero {100*st.mean(x<=0.05*65535 for x in m):4.1f}%  yaw {min(y):+.0f}..{max(y):+.0f}")
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from wob import wobble
w = wobble(F)
if w and tilt_all:
    gw = 'unstable' if (w[0] >= 6 or max(tilt_all) > 45) else 'clean' if w[0] < 4 else 'unsteady'
    print(f"wobble (no grade; grading suspended): {gw} (wobble rms {w[0]:.2f} deg; clean < 4, unstable >= 6 or tilt > 45 or crash)")
