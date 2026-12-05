# per-flight metrics for all official flights of the three rounds, plus the drone A OS-NMF set
import csv, math, re, json, statistics as st
R='/Users/khushpatel/code/CrazyFlie-2.1/l2f/docs/results/'
PH=('takeoff','hover','move','pattern','circle','back','hover2','landing','autoland')
K=[('OS-NMF-PGA','osnmfpga'),('Sum','sum_s76'),('SVD-PGA','svdpga'),('Variant E','E_spl'),('PCGrad','pcgrad'),('CAGrad','cagrad'),('Aligned-MTL','alignedmtl'),('DualProj','dualproj'),('UPGrad','upgrad')]
out=[]
F=float
def wholeerr(S): return st.mean(100*math.sqrt(F(r['err_x'])**2+F(r['err_y'])**2+F(r['err_z'])**2) for r in S)
def freq(x,dt):
    m=st.mean(x); x=[v-m for v in x]; best=(0,0); tot=0
    f=.4
    while f<=6:
        a=sum(v*math.cos(2*math.pi*f*i*dt) for i,v in enumerate(x)); b=sum(v*math.sin(2*math.pi*f*i*dt) for i,v in enumerate(x)); p=a*a+b*b
        if p>best[0]: best=(p,f)
        f+=.1
    return round(best[1],1)
for d,rounds in (('flights_2026-12-01',['gen1']),('flights_2026-12-02_day2',['gen2','gen3','droneA-r3','gen2-superseded','gen2-repeat','gen3-repeat','gen3-extra','gen3-superseded','droneA-r3-superseded'])):
    for r in csv.DictReader(l for l in open(R+d+'/flights.csv') if not l.startswith('#')):
        if r['round'] not in rounds: continue
        if r['log'].endswith('20261201_193936.csv'): continue   # E trefoil R1, replaced by re-fly 194233 as in the 12-01 results
        m=next(n for n,k in K if k in r['policy']) if any(k in r['policy'] for n,k in K) else None
        if not m: continue
        rows=[x for x in csv.DictReader(l for l in open(f'{R}{d}/logs/{r["log"]}') if not l.startswith('#')) if x['x']!='']
        A=[x for x in rows if x['phase'] in PH and x['roll_deg']!='' and x['err_z']!='' and x['policy_active']=='1']
        fl=[x for x in rows if x['phase'] in PH]
        if len(A)<50: continue
        t=[math.hypot(F(x['roll_deg']),F(x['pitch_deg'])) for x in A]
        rms=math.sqrt(st.mean(v*v for v in t)); p=100*sum(v>20 for v in t)/len(t); mx=max(t)
        pt=[x for x in A if x['phase']=='pattern']; hv=[x for x in A if x['phase']=='hover']
        T=[F(x['drone_ms'])/1000 for x in A]; dt=st.median(b-a for a,b in zip(T,T[1:]))
        o=[[F(x[f'm{i}'])/65535 for i in (1,2,3,4)] for x in A if x['m1']!='']
        du=st.mean(st.mean(abs(a-b) for a,b in zip(u,v)) for u,v in zip(o,o[1:])) if len(o)>2 else float('nan')
        thr=st.mean(st.mean(F(x[f'rpm{i}']) for i in (1,2,3,4)) for x in A if x['rpm1']!='')
        blind=run=0; last=None
        for x in fl:
            tt=F(x['drone_ms'])/1000
            if x['lh_receive'] not in ('','0'): run=0
            elif last is not None: run+=tt-last; blind=max(blind,run)
            last=tt
        xyz=lambda x:[F(x[k]) for k in 'xyz']
        note=r['note']; crash='CRASH' in note[:25] or note.startswith('CRASH')
        rec=[x['lh_receive'] for x in fl]
        g='crash' if crash else 'unstable' if rms>12 or p>10 or mx>45 else 'unsteady' if rms>=6 or p>=1 else 'clean'
        dr='B' if 'DRONE B' in note else 'A'
        out.append(dict(m=m,round=r['round'],pat=r['flight'],log=r['log'][18:33],drone=dr,grade=g,crash=crash,err=wholeerr(A),perr=wholeerr(pt) if pt else None,
          herr=wholeerr(hv) if hv else None,rms=rms,p20=p,mx=mx,du=du,rpm=thr,blind=blind,both=100*rec.count('3')/len(rec),
          jumps=sum(math.dist(xyz(a),xyz(b))>.06 for a,b in zip(fl,fl[1:])),bigj=100*max(math.dist(xyz(a),xyz(b)) for a,b in zip(fl,fl[1:])),
          zerr=st.mean(abs(F(x['err_z'])) for x in A)*100,xyerr=st.mean(math.hypot(F(x['err_x']),F(x['err_y'])) for x in A)*100,
          f=freq([F(x['roll_deg']) for x in A[len(A)//4:3*len(A)//4]],dt)))
json.dump(out,open('/Users/khushpatel/code/CrazyFlie-2.1/l2f/docs/results/flights_2026-12-02_day2/flight_metrics_all.json','w'))
print(len(out))
