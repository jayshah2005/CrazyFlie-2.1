"""Score the two Task 3 autogram runs the way ablation.py scores one run.

Mission tests follow l2f/py/train.py evaluate() and the `test` lines in
l2f/sim/ablation_agg16.txt: 100 episodes, checkpoints 1_200_000 through
2_000_000, clean / uneven motors / 1% jumps, at L2F_EVAL_DELAY_MS=12.
`plain` turns drag, the absolute motor-tau range and gain walk off.
`simopts` keeps the study `common` values.

Waypoint tests follow ablation.py's `wtest` lines: 50 episodes, same
checkpoints, wp05L and wp08L. That path does not set L2F_EVAL_DELAY_MS.

Raw evaluator text goes under l2f/out/runs/task3_flight_seed70/. The table
of measurements is l2f/docs/results/task3/flight_scores.csv.

Usage (WSL, repo venv active):
  python l2f/sim/score_task3_flight.py --bench
  python l2f/sim/score_task3_flight.py --jobs 8
"""
from __future__ import annotations

import os
import re
import statistics as st
import subprocess
import sys
import time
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

EVALUATOR = Path('/home/yingtu/E_nb200_wsl/src/evaluate_robustness')
CHECKPOINTS = l2f_paths.CHECKPOINTS
RAW = l2f_paths.run_dir('task3_flight_seed70')
CSV_PATH = ROOT / 'l2f' / 'docs' / 'results' / 'task3' / 'flight_scores.csv'
EPISODES_MISSION = 100
EPISODES_WP = 50
FIRST = 1_200_000
LAST = 2_000_000
DELAY_MS = '12'

# train.py EVAL_ENV. Later keys override, as evaluate() does.
EVAL_ENV = {
    'L2F_MISSION_H': '0.75', 'L2F_MISSION_R': '0.6', 'L2F_MISSION_P': '10',
    'L2F_MISSION_V_DOWN': '0.25', 'L2F_EVAL_GE': '1', 'L2F_EVAL_NOISE': '1',
    'L2F_DR_SCALE': '0.5', 'L2F_EVAL_DELAY_MS': '6', 'L2F_EVAL_KI': '0',
    'L2F_MOTOR_GAIN': '0.05', 'L2F_MOTOR_OFFSET': '500',
}
# ablation_agg16.txt `common`, joined.
COMMON = {
    'L2F_OMEGA_CRASH': '34.9', 'L2F_GYRO_CLIP': '34.9', 'L2F_DELAY_MAX_MS': '20',
    'L2F_DR_MOTOR_TAU': '0.25', 'L2F_MOTOR_GAIN_ALL': '0.1', 'L2F_MOTOR_IDLE_RPM': '2500',
    'L2F_DRAG_MAX': '0.03', 'L2F_MOTOR_TAU_MIN': '0.045', 'L2F_MOTOR_TAU_MAX': '0.09',
    'L2F_GAIN_WALK': '0.03', 'L2F_CRASH_PENALTY_OVERRIDE': '400', 'L2F_POS_CAP': '0.2',
    'L2F_P_WAYPOINT': '0.2', 'L2F_WAYPOINT_MAX': '0.5', 'L2F_WAYPOINT_S_MIN': '0',
    'L2F_WAYPOINT_S_MAX': '0.5', 'L2F_W_TIME': '0.5', 'L2F_P_CIRCLE': '0.1',
    'L2F_P_LINE': '0.05', 'L2F_P_SPLINE': '0.15',
}
PLAIN = {'L2F_DRAG_MAX': '0', 'L2F_MOTOR_TAU_MAX': '0', 'L2F_GAIN_WALK': '0'}
# ablation.py wtest base, then common, then the wtest line.
WP_BASE = {
    'L2F_MISSION_RAMP': '800000', 'L2F_GLITCH_P': '0', 'L2F_DR': '1', 'L2F_DR_SCALE': '0.3',
    'L2F_MOTOR_GAIN': '0.05', 'L2F_MOTOR_OFFSET': '500', 'L2F_EVAL_NOISE': '1',
}
WTESTS = {
    'wp05L': {'L2F_WAYPOINT_MAX': '0.5', 'L2F_WAYPOINT_S_MIN': '0', 'L2F_WAYPOINT_S_MAX': '0.5',
              'L2F_EVAL_LEG_S': '3.5'},
    'wp08L': {'L2F_WAYPOINT_MAX': '0.8', 'L2F_WAYPOINT_S_MIN': '0', 'L2F_WAYPOINT_S_MAX': '0.5',
              'L2F_EVAL_LEG_S': '3.5'},
}
WORLDS = (
    ('clean', '0', '0'),
    ('randomized', '1', '0'),
    ('jumps', '0', '0.01'),
)
RUNS = (
    ('2026_12_01_15_54_58_py_E_moo4_svd_pga_tot1_split_ch16_ag_s70_9468', 'autogram'),
    ('2026_12_01_17_35_51_py_E_moo4_svd_pga_tot1_split_ch16_ag_ps_s70_9894', 'per-sample'),
)
MISSION_CONDITIONS = ('plain', 'simopts')
STEPS = list(range(FIRST, LAST + 1, 100_000))

FIELDS = [
    'run', 'flag', 'seed', 'checkpoint', 'condition', 'delay_ms', 'episodes',
    'circle_cm', 'crashed_clean', 'jitter',
    'uneven_circle_cm', 'crashed_randomized', 'uneven_jitter',
    'jumps_circle_cm', 'crashed_jumps', 'jumps_jitter',
    'wp_crashed', 'wp_legs', 'wp_arrived5', 'wp_arrived10', 'mean_leg_m',
    'time5_s', 'time10_s', 'overshoot_cm', 'final_error_cm', 'peak_speed_mps',
]

WP_RE = re.compile(
    r'waypoint episodes (\d+): crashed (\d+); legs (\d+) \(mean ([\d.]+) m\), arrived (\d+) \(([\d.]+)%\)'
)
WP_RE2 = re.compile(
    r'waypoint time to target ([-\d.]+) s, overshoot ([-\d.]+) cm, final error ([-\d.]+) cm, '
    r'peak speed ([-\d.]+) m/s'
)
WP_RE3 = re.compile(r'waypoint 10 cm: arrived (\d+) \(([\d.]+)%\), time to target ([-\d.]+) s')


def first_number(text: str, prefix: str) -> str:
    """The number right after `prefix`, as train.py first_number."""
    i = text.find(prefix)
    if i < 0:
        return ''
    j = i + len(prefix)
    while j < len(text) and text[j] == ' ':
        j += 1
    k = j
    while k < len(text) and (text[k].isdigit() or text[k] == '.'):
        k += 1
    return text[j:k]


def circle_cm(text: str) -> str:
    """Circle-phase mean tracking error, in the units the evaluator prints (cm)."""
    for line in text.splitlines():
        if line.strip().startswith('circle'):
            return first_number(line, 'tracking error mean')
    return ''


def mission_env(condition: str, dr: str, glitch: str) -> dict[str, str]:
    """evaluate() env: process env, EVAL_ENV, study common, test line, delay, world."""
    extra = dict(COMMON)
    if condition == 'plain':
        extra.update(PLAIN)
    extra['L2F_EVAL_DELAY_MS'] = DELAY_MS
    extra['L2F_EVAL_DR'] = dr
    extra['L2F_GLITCH_P'] = glitch
    return {**os.environ, **EVAL_ENV, **extra}


def waypoint_env(condition: str) -> dict[str, str]:
    """ablation.py wtest env: process env, wtest base, common, wtest line."""
    return {**os.environ, **WP_BASE, **COMMON, **WTESTS[condition]}


def actor_path(run: str, step: int) -> Path:
    return CHECKPOINTS / run / f'actor_{step:015d}.h5'


def raw_path(flag: str, step: int, condition: str, world: str) -> Path:
    tag = 'ag' if flag == 'autogram' else 'ps'
    return RAW / f'{tag}_{step}_{condition}_{world}.txt'


def complete(path: Path, marker: str) -> bool:
    return path.exists() and marker in path.read_text(errors='replace')


def run_eval(cmd: list[str], env: dict[str, str], dest: Path, header: str, marker: str) -> None:
    """Run one evaluator call. Skip a file that already contains `marker`."""
    if complete(dest, marker):
        log.info('skip %s', dest.name)
        return
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    body = header + proc.stdout
    if proc.stderr:
        body += '\n# stderr\n' + proc.stderr
    body += f'\n# exit {proc.returncode} seconds {time.time() - t0:.3f}\n'
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.partial')
    tmp.write_text(body)
    if proc.returncode != 0 or marker not in body:
        log.error('fail %s exit %d (see %s)', dest.name, proc.returncode, tmp.name)
        return
    tmp.replace(dest)
    log.info('done %s in %.1f s', dest.name, time.time() - t0)


def mission_job(run: str, flag: str, step: int, condition: str, world: str, dr: str, glitch: str) -> None:
    ck = actor_path(run, step)
    dest = raw_path(flag, step, condition, world)
    cmd = [str(EVALUATOR), str(ck), str(EPISODES_MISSION), 'mission']
    header = f'# {flag} step {step} {condition} {world} episodes {EPISODES_MISSION} delay_ms {DELAY_MS}\n'
    run_eval(cmd, mission_env(condition, dr, glitch), dest, header, 'hover jitter')


def waypoint_job(run: str, flag: str, step: int, condition: str) -> None:
    ck = actor_path(run, step)
    dest = raw_path(flag, step, condition, 'waypoint')
    cmd = [str(EVALUATOR), str(ck), str(EPISODES_WP), 'waypoint']
    header = f'# {flag} step {step} {condition} episodes {EPISODES_WP} eval_delay unset\n'
    run_eval(cmd, waypoint_env(condition), dest, header, 'waypoint 10 cm')


def parse_mission(text: str) -> dict[str, str]:
    """Crash count, circle cm and hover jitter from one mission stdout."""
    return {
        'crashed': first_number(text, 'crashed '),
        'circle': circle_cm(text),
        'jitter': first_number(text, 'metric) '),
    }


def parse_wp(text: str) -> dict[str, str]:
    """Counts and printed times from one waypoint stdout."""
    m1, m2, m3 = WP_RE.search(text), WP_RE2.search(text), WP_RE3.search(text)
    if not (m1 and m2 and m3):
        raise ValueError('waypoint block did not match')
    return {
        'episodes': m1.group(1), 'crashed': m1.group(2), 'legs': m1.group(3),
        'mean_leg': m1.group(4), 'arrived5': m1.group(5),
        'time5': m2.group(1), 'overshoot': m2.group(2), 'final': m2.group(3),
        'speed': m2.group(4), 'arrived10': m3.group(1), 'time10': m3.group(3),
    }


def blank_mission() -> dict[str, str]:
    return {k: '' for k in (
        'circle_cm', 'crashed_clean', 'jitter', 'uneven_circle_cm', 'crashed_randomized',
        'uneven_jitter', 'jumps_circle_cm', 'crashed_jumps', 'jumps_jitter')}


def blank_wp() -> dict[str, str]:
    return {k: '' for k in (
        'wp_crashed', 'wp_legs', 'wp_arrived5', 'wp_arrived10', 'mean_leg_m',
        'time5_s', 'time10_s', 'overshoot_cm', 'final_error_cm', 'peak_speed_mps')}


def rows_from_raw() -> list[dict[str, str]]:
    """One row per run, checkpoint and condition. Empty cells are not measured."""
    rows = []
    world_col = {
        'clean': ('circle_cm', 'crashed_clean', 'jitter'),
        'randomized': ('uneven_circle_cm', 'crashed_randomized', 'uneven_jitter'),
        'jumps': ('jumps_circle_cm', 'crashed_jumps', 'jumps_jitter'),
    }
    for run, flag in RUNS:
        for step in STEPS:
            for condition in MISSION_CONDITIONS:
                row = {
                    'run': run, 'flag': flag, 'seed': '70', 'checkpoint': str(step),
                    'condition': condition, 'delay_ms': DELAY_MS, 'episodes': str(EPISODES_MISSION),
                    **blank_mission(), **blank_wp(),
                }
                for world, _, _ in WORLDS:
                    parsed = parse_mission(raw_path(flag, step, condition, world).read_text(errors='replace'))
                    circle_key, crash_key, jitter_key = world_col[world]
                    row[circle_key] = parsed['circle']
                    row[crash_key] = parsed['crashed']
                    row[jitter_key] = parsed['jitter']
                rows.append(row)
            for condition in WTESTS:
                parsed = parse_wp(raw_path(flag, step, condition, 'waypoint').read_text(errors='replace'))
                row = {
                    'run': run, 'flag': flag, 'seed': '70', 'checkpoint': str(step),
                    'condition': condition, 'delay_ms': '', 'episodes': parsed['episodes'],
                    **blank_mission(),
                    'wp_crashed': parsed['crashed'], 'wp_legs': parsed['legs'],
                    'wp_arrived5': parsed['arrived5'], 'wp_arrived10': parsed['arrived10'],
                    'mean_leg_m': parsed['mean_leg'], 'time5_s': parsed['time5'],
                    'time10_s': parsed['time10'], 'overshoot_cm': parsed['overshoot'],
                    'final_error_cm': parsed['final'], 'peak_speed_mps': parsed['speed'],
                }
                rows.append(row)
    return rows


def median(values: list[float]) -> float:
    return st.median(values)


def summarize(rows: list[dict[str, str]]) -> None:
    """Print the same reductions summarize_checkpoints.py and ablation.py print."""
    for flag in ('autogram', 'per-sample'):
        for condition in MISSION_CONDITIONS:
            got = [r for r in rows if r['flag'] == flag and r['condition'] == condition]
            circles = [float(r['circle_cm']) for r in got if r['circle_cm']]
            unevens = [float(r['uneven_circle_cm']) for r in got if r['uneven_circle_cm']]
            jitters = [float(r['jitter']) for r in got if r['jitter']]
            crashes = []
            n_free = 0
            for r in got:
                counts = [int(r['crashed_clean']), int(r['crashed_randomized']), int(r['crashed_jumps'])]
                crashes.append(sum(counts))
                if sum(counts) == 0:
                    n_free += 1
            share = 100 * sum(crashes) / (len(got) * 3 * EPISODES_MISSION)
            log.info(
                '%s %s delay %s ms  n=%d  circle median %.1f cm  uneven median %.1f cm  '
                'crashed %.4f%% (%d/%d)  jitter median %.4f  no-crash checkpoints %d/%d',
                flag, condition, DELAY_MS, len(got), median(circles), median(unevens),
                share, sum(crashes), len(got) * 3 * EPISODES_MISSION, median(jitters), n_free, len(got))
        for condition in WTESTS:
            got = [r for r in rows if r['flag'] == flag and r['condition'] == condition]
            crash_pct, a5, a10, t5, t10, over, final, speed, leg = [], [], [], [], [], [], [], [], []
            for r in got:
                episodes = int(r['episodes'])
                legs = int(r['wp_legs'])
                crash_pct.append(100 * int(r['wp_crashed']) / episodes)
                if legs:
                    a5.append(100 * int(r['wp_arrived5']) / legs)
                    a10.append(100 * int(r['wp_arrived10']) / legs)
                if int(r['wp_arrived5']) > 0:
                    t5.append(float(r['time5_s']))
                if int(r['wp_arrived10']) > 0:
                    t10.append(float(r['time10_s']))
                over.append(float(r['overshoot_cm']))
                final.append(float(r['final_error_cm']))
                speed.append(float(r['peak_speed_mps']))
                leg.append(float(r['mean_leg_m']))
            log.info(
                '%s %s n=%d  crash median %.4f%%  arrived5 median %.4f%% (n=%d) in %.4f s (n=%d)  '
                'arrived10 median %.4f%% (n=%d) in %.4f s (n=%d)  overshoot median %.4f cm  '
                'final median %.4f cm  peak median %.4f m/s  mean-leg median %.4f m',
                flag, condition, len(got), median(crash_pct), median(a5), len(a5), median(t5), len(t5),
                median(a10), len(a10), median(t10), len(t10), median(over), median(final),
                median(speed), median(leg))


def expected_files() -> list[Path]:
    files = []
    for _, flag in RUNS:
        for step in STEPS:
            for condition in MISSION_CONDITIONS:
                for world, _, _ in WORLDS:
                    files.append(raw_path(flag, step, condition, world))
            for condition in WTESTS:
                files.append(raw_path(flag, step, condition, 'waypoint'))
    return files


def bench() -> None:
    """Time one 100-episode mission world and one 50-episode waypoint test."""
    run, flag = RUNS[0]
    step = LAST
    t0 = time.time()
    mission_job(run, flag, step, 'plain', 'clean', '0', '0')
    log.info('bench mission wall %.1f s', time.time() - t0)
    t1 = time.time()
    waypoint_job(run, flag, step, 'wp05L')
    log.info('bench waypoint wall %.1f s', time.time() - t1)
    log.info('bench mission text:\n%s', raw_path(flag, step, 'plain', 'clean').read_text(errors='replace')[:1500])
    log.info('bench waypoint text:\n%s', raw_path(flag, step, 'wp05L', 'waypoint').read_text(errors='replace')[:1500])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--bench', action='store_true', help='time one mission world and one waypoint test')
    ap.add_argument('--parse-only', action='store_true', help='write the CSV from raw files already on disk')
    args = ap.parse_args()
    if not EVALUATOR.is_file():
        raise SystemExit(f'missing evaluator: {EVALUATOR}')
    for run, _ in RUNS:
        for step in (FIRST, LAST):
            ck = actor_path(run, step)
            if not ck.is_file():
                raise SystemExit(f'missing checkpoint: {ck}')
    inherited = sorted(k for k in os.environ if k.startswith('L2F_'))
    if inherited:
        log.warning('inherited L2F_ env, overridden only when this script sets the key: %s', ' '.join(inherited))
    if args.bench:
        bench()
        return
    if not args.parse_only:
        jobs = []
        for run, flag in RUNS:
            for step in STEPS:
                for condition in MISSION_CONDITIONS:
                    for world, dr, glitch in WORLDS:
                        jobs.append((mission_job, (run, flag, step, condition, world, dr, glitch)))
                for condition in WTESTS:
                    jobs.append((waypoint_job, (run, flag, step, condition)))
        log.info('jobs %d, workers %d, raw %s', len(jobs), args.jobs, RAW)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda job: job[0](*job[1]), jobs))
        missing = [p.name for p in expected_files() if not complete(p, '# exit 0')]
        if missing:
            raise SystemExit(f'{len(missing)} eval files incomplete, first {missing[:5]}')
    rows = rows_from_raw()
    run_log.write_csv(CSV_PATH, FIELDS, [[r[k] for k in FIELDS] for r in rows],
                      script=__file__, generated_at=datetime.now().astimezone())
    log.info('wrote %s (%d rows)', CSV_PATH, len(rows))
    summarize(rows)


if __name__ == '__main__':
    main()
