"""Zero-shot pattern test: fly trained policies on trajectory patterns they never saw in training.

Training flies circles, lines, target jumps, take-offs and landings. This test runs
`evaluate_robustness <actor> <episodes> pattern` (see run_pattern in evaluate_robustness.cpp) on
held-out patterns: figure-eight, sine, irregular sine, square wave, square, triangle and diamond,
plus a circle in the training range as the reference. Each pattern runs at several speeds
(L2F_PATTERN_SPEED) under two conditions:
  full   the study's training settings (domain randomization, delay, motor lag, drag, gain walk)
  plain  the same without drag, slow motors and gain walk (as the study's `plain` test)
Observation noise is on (L2F_EVAL_NOISE=1), as in the waypoint test.

Per checkpoint the evaluator reports crashes, mean and max tracking error, lag, the error peak
after corners and jumps, and the mean motor command change per step. This script takes the last
--checkpoints checkpoints of every seed and logs medians over seeds x checkpoints per arm,
pattern, speed and condition. All rows go to a CSV (logs/pattern_test_patterns_*.csv) for
study_stats-style per-seed tests.

--best (LR sweep, 2026-12-18): test only the checkpoint early stopping chose (<run>/best_checkpoint.txt, written by
train.py --early-stop) instead of the last --checkpoints; result files end in _best.

Usage:
  python l2f/sim/pattern_test.py --study-out l2f/out/runs/ablation_critic_arch_20261126 \
      --arms td3 moo4osnmfpga_split moo4osnmfpga_split_ch16 --seeds 70 71 72 73 74 75 76 77
"""
from __future__ import annotations

import argparse
import os
import re
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'l2f'))
import run_log  # noqa: E402
import paths as l2f_paths  # noqa: E402

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()
CHECKPOINTS = l2f_paths.CHECKPOINTS
# the waypoint test's settings on top of the study's common options (ablation.py)
BASE = {'L2F_MISSION_RAMP': '800000', 'L2F_GLITCH_P': '0', 'L2F_DR': '1', 'L2F_DR_SCALE': '0.3',
        'L2F_MOTOR_GAIN': '0.05', 'L2F_MOTOR_OFFSET': '500', 'L2F_EVAL_NOISE': '1'}
CONDITIONS = {'full': {}, 'plain': {'L2F_DRAG_MAX': '0', 'L2F_MOTOR_TAU_MAX': '0', 'L2F_GAIN_WALK': '0'}}
LINE = re.compile(r'pattern (\S+)\s+episodes (\d+): crashed (\d+); error mean ([-\d.]+) cm, max ([-\d.]+) cm '
                  r'\(worst ([-\d.]+)\), lag ([-\d.]+) cm, corner/jump peak ([-\d.]+) cm, du/step ([-\d.]+)')
METRICS = ['crash', 'err', 'max', 'lag', 'peak', 'du']


def common_options(study: Path) -> dict[str, str]:
    """KEY=VALUE words of the study file's `common` lines."""
    opts = {}
    for line in study.read_text().splitlines():
        words = line.split()
        if words and words[0] == 'common':
            opts.update(w.split('=', 1) for w in words[1:] if '=' in w)
    return opts


def run_folder(train_out: Path) -> Path | None:
    """The checkpoint folder named in a training output ('run <name>: ...')."""
    m = re.search(r'\| INFO \| run (\S+): ', train_out.read_text(errors='replace'))
    return CHECKPOINTS / m.group(1) if m else None


def best_checkpoint(folder: Path) -> Path | None:
    """The checkpoint train.py --early-stop chose (first line of best_checkpoint.txt), or None."""
    f = folder / 'best_checkpoint.txt'
    if not f.exists():
        return None
    name = Path(f.read_text().splitlines()[0].strip()).name
    return folder / name if name else None


def parse(text: str) -> list[dict]:
    """One dict per pattern line of an evaluator output."""
    rows = []
    for m in LINE.finditer(text):
        g = m.groups()
        rows.append({'pattern': g[0], 'crash': 100 * int(g[2]) / int(g[1]), 'err': float(g[3]), 'max': float(g[4]),
                     'lag': float(g[6]), 'peak': float(g[7]), 'du': float(g[8])})
    return rows


def main() -> None:
    """Run the pattern test and log the summary."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--study-out', type=Path, required=True, help='ablation output folder (training outputs, study.txt)')
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--build', type=Path, default=l2f_paths.build_py_src('E_nb200'))
    ap.add_argument('--checkpoints', type=int, default=3, help='last N checkpoints per seed')
    ap.add_argument('--episodes', type=int, default=50, help='episodes per pattern and checkpoint')
    ap.add_argument('--speeds', type=float, nargs='+', default=[0.5, 1.0, 1.5])
    ap.add_argument('--patterns', default='all',
                    help="all (the 8 of the main test), gen (the generalisation set) or a comma list (L2F_PATTERN)")
    ap.add_argument('--size', type=float, default=1.0, help='pattern size scale (L2F_PATTERN_SIZE; default 1)')
    ap.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--best', action='store_true',
                    help='only the early-stopping best checkpoint of each run (best_checkpoint.txt)')
    a = ap.parse_args()

    evaluator = a.build / 'evaluate_robustness'
    common = common_options(a.study_out / 'study.txt')
    out = a.study_out / 'eval_pattern'
    out.mkdir(exist_ok=True)
    log.info('pattern test: arms %s, seeds %s, last %s checkpoints, %d episodes, speeds %s, size %g, patterns %s, conditions %s, '
             'output %s', ', '.join(a.arms), a.seeds, 'best' if a.best else a.checkpoints, a.episodes, a.speeds, a.size, a.patterns, a.conditions, out)

    def run(arm: str, seed: int, speed: float, cond: str) -> list[dict]:
        """Evaluate one run's last checkpoints; cached in eval_pattern/."""
        dest = out / (f'{arm}_s{seed}_{cond}_x{speed:g}' + (f'_size{a.size:g}' if a.size != 1 else '')
                      + (f'_{a.patterns.replace(",", "-")}' if a.patterns != 'all' else '') + ('_best' if a.best else '')
                      + '.txt')
        if not (dest.exists() and dest.read_text().endswith('END\n')):
            folder = run_folder(a.study_out / f'{arm}_s{seed}.txt')
            if folder is None or not folder.exists():
                log.error('%s s%d: no checkpoint folder', arm, seed)
                return []
            env = {**os.environ, **BASE, **common, **CONDITIONS[cond], 'L2F_PATTERN_SPEED': f'{speed:g}',
                   'L2F_PATTERN_SIZE': f'{a.size:g}', 'L2F_PATTERN': a.patterns}
            text = []
            cks = [best_checkpoint(folder)] if a.best else sorted(folder.glob('actor_*.h5'))[-a.checkpoints:]
            if cks == [None]:
                log.error('%s s%d: no best_checkpoint.txt in %s (not trained with --early-stop?)', arm, seed, folder)
                return []
            for ck in cks:
                res = subprocess.run([str(evaluator), str(ck), str(a.episodes), 'pattern'], env=env,
                                     capture_output=True, text=True, cwd=ROOT)
                if res.returncode:
                    log.error('%s s%d %s: exit %d: %s', arm, seed, ck.name, res.returncode, res.stderr[-300:])
                text.append(f'== {ck.stem}\n{res.stdout}')
            dest.write_text(''.join(text) + 'END\n')
        rows = []
        for block in dest.read_text().split('== ')[1:]:
            ck = block.split('\n', 1)[0]
            rows += [{'arm': arm, 'seed': seed, 'checkpoint': ck, 'speed': speed, 'condition': cond, **r}
                     for r in parse(block)]
        return rows

    jobs = [(arm, s, sp, c) for arm in a.arms for s in a.seeds for sp in a.speeds for c in a.conditions]
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = [r for rs in pool.map(lambda j: run(*j), jobs) for r in rs]
    if not rows:
        log.error('no results')
        return

    path = run_log.csv_path('patterns', script=__file__, when=STARTED_AT)
    fields = ['arm', 'seed', 'checkpoint', 'speed', 'condition', 'pattern', *METRICS]
    run_log.write_csv(path, fields, [[r[k] for k in fields] for r in rows], script=__file__, generated_at=datetime.now().astimezone())

    patterns = list(dict.fromkeys(r['pattern'] for r in rows))
    for cond in a.conditions:
        for speed in a.speeds:
            log.info('--- condition %s, speed x%g: median over seeds x checkpoints (crash %% = mean)', cond, speed)
            for pat in patterns:
                for arm in a.arms:
                    sel = [r for r in rows if r['arm'] == arm and r['condition'] == cond and r['speed'] == speed
                           and r['pattern'] == pat]
                    if not sel:
                        continue
                    crash = st.mean(r['crash'] for r in sel)
                    flown = [r for r in sel if r['err'] >= 0] or sel  # err -1: every episode crashed
                    med = {k: st.median(r[k] for r in flown) for k in METRICS}
                    peak = f'{med["peak"]:5.1f} cm' if med['peak'] >= 0 else '    -   '
                    log.info('%-8s | %-24s | crash %5.1f%%  error %5.1f cm  max %5.1f cm  lag %5.1f cm  '
                             'corner/jump peak %s  du/step %.4f', pat, arm, crash, med['err'], med['max'],
                             med['lag'], peak, med['du'])
    log.info('rows in %s', path)


if __name__ == '__main__':
    main()
