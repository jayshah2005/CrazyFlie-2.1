import csv, math, statistics as st, sys, glob, os
def wobble(F, win=25):
    R=[r for r in csv.DictReader(l for l in open(F) if not l.startswith('#'))]
    pat=[r for r in R if r['phase']=='pattern']
    if len(pat) < 2*win: return None
    roll=[float(r['roll_deg']) for r in pat]; pitch=[float(r['pitch_deg']) for r in pat]
    h=win//2; res=[]
    for i in range(h, len(pat)-h):
        mr=st.mean(roll[i-h:i+h+1]); mp=st.mean(pitch[i-h:i+h+1])
        res.append(math.hypot(roll[i]-mr, pitch[i]-mp))
    return math.sqrt(st.mean(x*x for x in res)), max(res)
if __name__=='__main__':
    for F in sys.argv[1:]:
        w=wobble(F); print(os.path.basename(F), 'wobble rms %.2f max %.1f' % w if w else 'n/a')
