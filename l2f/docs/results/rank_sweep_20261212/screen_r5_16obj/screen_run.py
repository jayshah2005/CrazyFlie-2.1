"""Steadiness screen: run the screen evaluator (every episode logged) on the 7 flight tasks for given actors."""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path.home() / 'code/CrazyFlie-2.1'
OUT = ROOT / 'l2f/out/screen/data'; OUT.mkdir(parents=True, exist_ok=True)
EVAL = ROOT / 'l2f/out/screen/evaluate_robustness_screen'
BASE = {'L2F_MISSION_RAMP': '800000', 'L2F_GLITCH_P': '0', 'L2F_DR': '1', 'L2F_DR_SCALE': '0.3', 'L2F_MOTOR_GAIN': '0.05',
        'L2F_MOTOR_OFFSET': '500', 'L2F_EVAL_NOISE': '1'}
common = {}
for line in (ROOT / 'l2f/sim/ablation_rank16.txt').read_text().splitlines():
    w = line.split()
    if w and w[0] == 'common':
        common.update(x.split('=', 1) for x in w[1:] if '=' in x)
GROUPS = [('med', 'vcircle,dhelix,vsine', '1.5'), ('fast', 'circle,lissa32,eight3d', '2.5'), ('helix', 'helix', '3')]
def ck_of(arm, seed):
    t = (ROOT / f'l2f/out/runs/ablation_rank16_20261211/{arm}_s{seed}.txt').read_text()
    return ROOT / 'l2f/out/checkpoints/multirotor_td3' / re.search(r'\| INFO \| run (\S+): ', t).group(1) / 'actor_000000002000000.h5'
actors = {'dualproj16b_s76': ROOT / 'l2f/out/screen/actors/dualproj16b_s76.h5',
          'osnmf16b_r4_s77': ROOT / 'l2f/out/screen/actors/osnmf16b_r4_s77.h5'}
actors.update({f'osnmf16_r5_s{s}': ck_of('osnmfpga_r5_split16', s) for s in range(70, 78)})
EP = sys.argv[1] if len(sys.argv) > 1 else '30'
def run(job):
    name, (g, pats, sp) = job
    dest = OUT / f'{name}_{g}.csv'; summ = OUT / f'{name}_{g}.txt'
    if summ.exists() and 'pattern' in summ.read_text():
        return
    env = {**os.environ, **BASE, **common, 'L2F_PATTERN': pats, 'L2F_PATTERN_SIZE': '1.5', 'L2F_PATTERN_SPEED': sp,
           'L2F_SCREEN_CSV': str(dest)}
    r = subprocess.run([str(EVAL), str(actors[name]), EP, 'pattern'], env=env, capture_output=True, text=True, cwd=ROOT)
    summ.write_text(r.stdout + (f'\nEXIT {r.returncode}\n{r.stderr[-500:]}' if r.returncode else ''))
jobs = [(n, g) for n in actors for g in GROUPS]
with ThreadPoolExecutor(30) as pool:
    list(pool.map(run, jobs))
print('done', len(jobs))
