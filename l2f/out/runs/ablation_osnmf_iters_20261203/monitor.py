"""Report episode milestones and worker resource use for the OS-NMF iteration study."""
import re
import subprocess
import sys
import time
from pathlib import Path

STUDY = Path(__file__).resolve().parent
HERE = STUDY / 'logs'
sys.path.insert(0, str(STUDY.parents[3]))
import run_log

log = run_log.setup(__file__)
PROGRESS = re.compile(r'step (\d+): (?:mean training return \S+ over (\d+) episodes|completed (\d+) episodes)')
seen = {}


def workers():
    """Read host process data. Run this monitor outside the process sandbox."""
    output = subprocess.run(['ps', '-eo', 'pid,pcpu,rss,args', '--no-headers'],
                            capture_output=True, text=True, check=True).stdout
    rows = []
    for line in output.splitlines():
        pid, cpu, rss, command = line.split(None, 3)
        args = command.split()
        if not any(arg.endswith('/l2f/py/train.py') for arg in args) or '--osnmf-max-iters' not in args:
            continue
        cap = args[args.index('--osnmf-max-iters') + 1]
        seed = args[args.index('--seed') + 1]
        if not (HERE / f'osnmf_i{cap}_s{seed}.txt').exists():
            continue
        rows.append((cap, seed, int(pid), float(cpu), int(rss) / 1024))
    return rows


while True:
    changed = False
    for path in sorted(HERE.glob('osnmf_i*_s*.txt')):
        for match in PROGRESS.finditer(path.read_text()):
            step = int(match[1])
            episodes = int(match[2] or match[3])
            milestone = episodes // 500
            previous = seen.get(path.name, 0)
            if milestone <= previous:
                continue
            precision = 'exact milestone' if match[3] else 'observed at 100k-step snapshot'
            log.info('%s: completed %d episodes, step %d; crossed %d through %d (%s)',
                     path.stem, episodes, step, (previous + 1) * 500, milestone * 500, precision)
            seen[path.name] = milestone
            changed = True
    if changed:
        active = workers()
        for cap, seed, pid, cpu, memory in active:
            log.info('cap %s seed %s pid %d: CPU %.1f%% of one core (process lifetime average), RSS %.0f MiB',
                     cap, seed, pid, cpu, memory)
        log.info('%d active workers: CPU %.1f core equivalents, summed RSS %.2f GiB',
                 len(active), sum(row[3] for row in active) / 100, sum(row[4] for row in active) / 1024)
    if (STUDY / 'results' / 'stats_vs_i30.csv').exists():
        log.info('Study analysis finished; monitor stopped')
        break
    time.sleep(30)
