import json, statistics as st, itertools, math, random
from collections import Counter, defaultdict
D=json.load(open('/Users/khushpatel/code/CrazyFlie-2.1/l2f/docs/results/flights_2026-12-02_day2/flight_metrics_all.json'))
M=['OS-NMF-PGA','Sum','SVD-PGA','Variant E','PCGrad','CAGrad','Aligned-MTL','DualProj','UPGrad']
RD=['gen1','gen2','gen3']; PT=['spiral','lissa32','trefoil','clover','cardioid','spiro','ellipse','helix','vcircle','dhelix','vsine']
O=[d for d in D if d['round'] in RD]
def corr(x,y):
    a,b=st.mean(x),st.mean(y); return sum((p-a)*(q-b) for p,q in zip(x,y))/math.sqrt(sum((p-a)**2 for p in x)*sum((q-b)**2 for q in y))
mean=lambda v:st.mean(v) if v else float('nan')
def G(S): c=Counter(d['grade'] for d in S); return '/'.join(str(c[g]) for g in('clean','unsteady','unstable','crash'))
print('## count check',Counter((d['m'],d['round']) for d in O).most_common()[-1], len(O))
print('## crashes',[(d['m'],d['round'],d['pat'],d['drone'],round(d['blind'],1)) for d in O if d['crash']])
print('## per round: err no-vcircle (crash out) | all completed | grades')
for m in M:
    print(f'{m:12s}',' | '.join(f"{r}: {mean([d['err'] for d in O if d['m']==m and d['round']==r and not d['crash'] and d['pat']!='vcircle']):.1f} ({mean([d['err'] for d in O if d['m']==m and d['round']==r and not d['crash']]):.1f}) {G([d for d in O if d['m']==m and d['round']==r])}" for r in RD))
print('## pooled 3 rounds, completed flights')
for m in M:
    S=[d for d in O if d['m']==m]; C=[d for d in S if not d['crash']]; a=lambda k:mean([d[k] for d in C if d[k] is not None])
    rr=[mean([d['err'] for d in C if d['round']==r and d['pat']!='vcircle']) for r in RD]
    print(f"{m:12s} n{len(S)} done{len(C)} {G(S)} errNoVc {mean([d['err'] for d in C if d['pat']!='vcircle']):.2f} err {a('err'):.2f} (rounds sd {st.stdev(rr):.2f}) pat {a('perr'):.1f} hover {a('herr'):.1f} xy {a('xyerr'):.1f} z {a('zerr'):.1f} | rms med {st.median(d['rms'] for d in C):.1f} mean {a('rms'):.1f} max {max(d['mx'] for d in C):.0f} >20 {a('p20'):.1f}% | du {a('du'):.4f} rpm {a('rpm'):.0f} | both {a('both'):.0f}% blind>=1 {sum(d['blind']>=1 for d in S)} >=2 {sum(d['blind']>=2 for d in S)} jumps {a('jumps'):.1f} f {st.median(d['f'] for d in C)}")
print('## pattern table: mean err over completed rounds (n)')
for p in PT: print(f'{p:9s}',' '.join(f"{mean([d['err'] for d in O if d['m']==m and d['pat']==p and not d['crash']]):5.1f}({sum(d['m']==m and d['pat']==p and not d['crash'] for d in O)})" for m in M))
print('## grade per pattern, methods pooled, and per pattern grade by method R1R2R3')
for p in PT: print(f'{p:9s}',G([d for d in O if d['pat']==p]),' '.join(''.join({'clean':'C','unsteady':'u','unstable':'X','crash':'#'}[d['grade']] for r in RD for d in O if d['m']==m and d['pat']==p and d['round']==r) for m in M))
print('## OS-NMF vs each: paired by pattern+round; crash of other = loss for it')
ix={(d['m'],d['pat'],d['round']):d for d in O}
def perm(v):
    obs=abs(sum(v)); n=len(v); return sum(abs(sum(a*s for a,s in zip(v,ss)))>=obs-1e-9 for ss in itertools.product((1,-1),repeat=n))/2**n
P={}
for ref in ('OS-NMF-PGA','Sum','Variant E'):
  for m in M:
    if m==ref: continue
    w=t=0; pd=defaultdict(list); rm=defaultdict(list)
    for p in PT:
        for r in RD:
            a,b=ix.get((ref,p,r)),ix.get((m,p,r))
            if not a or not b: continue
            t+=1
            if a['crash'] or b['crash']:
                w+=b['crash'] and not a['crash']; continue
            w+=a['err']<b['err']; pd[p].append(b['err']-a['err']); rm[p].append(b['rms']-a['rms'])
    v=[mean(x) for x in pd.values()]; u=[mean(x) for x in rm.values()]
    print(f'{ref} vs {m:12s} lower err in {w}/{t}; mean diff {mean(v):+.2f} cm perm p={perm(v):.4f}; patterns better {sum(x>0 for x in v)}/{len(v)}; rms diff {mean(u):+.1f} p={perm(u):.4f}')
print('## without flights blind>=1 s; >=2 s: err noVc, grades')
for m in M:
    for th in (1,2):
        S=[d for d in O if d['m']==m and d['blind']<th]; print(m,th,len(S),f"{mean([d['err'] for d in S if not d['crash'] and d['pat']!='vcircle']):.1f}",G(S),end=' | ')
    print()
print('## drone A only')
for m in M:
    S=[d for d in O if d['m']==m and d['drone']=='A']; print(m,len(S),f"{mean([d['err'] for d in S if not d['crash'] and d['pat']!='vcircle']):.1f}",G(S))
S=[d for d in D if d['m']=='OS-NMF-PGA' and d['round']=='droneA-r3']; print('OSNMF droneA-r3',len(S),mean([d['err'] for d in S if d['pat']!='vcircle']),G(S))
S=[d for d in D if d['m']=='OS-NMF-PGA' and d['round'] in ('gen1','gen2','droneA-r3')];print('OSNMF A-only 3 rounds',len(S),mean([d['err'] for d in S if d['pat']!='vcircle']),G(S))
print('## first try')
def ft(m,rs):
    o={}
    for d in sorted((d for d in D if d['m']==m and d['round'] in rs),key=lambda d:d['log']): o.setdefault(d['pat'],d)
    S=list(o.values()); return f"{len(S)} {mean([d['err'] for d in S if not d['crash'] and d['pat']!='vcircle']):.1f} {G(S)}"
for m in M:
    print(f'{m:12s} R2 first {ft(m,["gen2","gen2-superseded","gen2-repeat"])} | R3 first {ft(m,["gen3","gen3-superseded","gen3-repeat","gen3-extra"])} | R3 incl drone A set {ft(m,["gen3","gen3-superseded","gen3-repeat","gen3-extra","droneA-r3","droneA-r3-superseded","droneA-r3-repeat"])}')
print('## rest of day2 non official');
for d in D:
    if d['round'] not in RD: print(d['m'],d['round'],d['pat'],d['log'],d['drone'],d['grade'],round(d['err'],1))
print('## variance: grade flips between rounds; repeat sd per pattern')
for m in M:
    sd=[st.stdev(v) for p in PT if len(v:=[d['err'] for d in O if d['m']==m and d['pat']==p and not d['crash']])>1]; print(m,f'{mean(sd):.2f}',end='; ')
print()
print('## tilt rms by round (mean, completed)'); 
for m in M: print(f'{m:12s}',' '.join(f"{mean([d['rms'] for d in O if d['m']==m and d['round']==r and not d['crash']]):.1f}/du {mean([d['du'] for d in O if d['m']==m and d['round']==r and not d['crash']]):.4f}" for r in RD))
print('## flat vs height err and rms')
H=('helix','vcircle','dhelix','vsine')
for m in M: print(f'{m:12s}',' '.join(f"{n} {mean([d['err'] for d in O if d['m']==m and (d['pat'] in H)==h and not d['crash']]):.1f}/{mean([d['rms'] for d in O if d['m']==m and (d['pat'] in H)==h and not d['crash']]):.1f}" for n,h in(('flat',0),('height',1))))
print('## corr both% vs rms within method (completed)')
for m in M:
    S=[d for d in O if d['m']==m and not d['crash']]; x=[d['both'] for d in S]; y=[d['rms'] for d in S]; print(m,f'{corr(x,y):.2f}',end='; ')
print()
print('## crash-inclusive: steady rate and loss: clean%, clean+unsteady%, bad% (unstable+crash) over 3 rounds, Wilson 95% of clean')
for m in M:
    S=[d for d in O if d['m']==m]; n=len(S); k=sum(d['grade']=='clean' for d in S); b=sum(d['grade'] in('unstable','crash') for d in S); p=k/n; z=1.96
    c=(p+z*z/2/n)/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); print(f'{m:12s} clean {k}/{n} {100*p:.0f}% [{100*(c-h):.0f}-{100*(c+h):.0f}] bad {b}/{n} {100*b/n:.0f}%')
print('## OS-NMF vs others on flights where the reception (both%) is >=60 for both / reception-band means')
for m in M:
    for lo,hi in((0,50),(50,80),(80,101)):
        S=[d for d in O if d['m']==m and not d['crash'] and lo<=d['both']<hi]; print(f"{m:12s}" if lo==0 else '',f"{lo}-{hi}: n{len(S)} err {mean([d['err'] for d in S]):.1f} rms {mean([d['rms'] for d in S]):.1f}",end=' | ')
    print()
print('## reception per method per round (mean both%, mean blind max s, drone)')
for m in M: print(f'{m:12s}',' | '.join(f"{mean([d['both'] for d in O if d['m']==m and d['round']==r]):.0f}% {mean([d['blind'] for d in O if d['m']==m and d['round']==r]):.1f}s" for r in RD))
