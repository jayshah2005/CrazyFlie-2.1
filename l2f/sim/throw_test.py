"""Throw-recovery test: fly trained actors from hand-throw starts (the simulator's throw episodes,
Mission::p_throw, 2026-12-05) and report how many recover.

Each policy flies the same N throws (same simulator seed, so the same starts and randomized
dynamics) for 5 s with its deterministic action, under the study's training settings (the
`common` options of --study). A throw starts within --pos m of the target, tilted up to --angle deg
(180 = upside down possible), spinning up to --omega rad/s and moving up to --vel m/s per axis, with
the rotors anywhere from stopped to --rpm x hover. Per throw:
  crashed      the episode ended before 5 s (more than 0.6 m off target on an axis, spin above
               L2F_OMEGA_CRASH, ...)
  stabilised   tilt < 15 deg and spin < 1.5 rad/s held for 0.5 s; t_stable = when that hold began
  height lost  start height minus the lowest height reached
  final error  distance to the target at 5 s (survivors)
Conditions: `throw` (the defaults: 180 deg, 10 rad/s, 1.5 m/s, 0.3 m) and `mild` (90 deg, 1 rad/s,
1 m/s, 0.2 m: the training's free-flight start) as a reference.

Usage:
  python l2f/sim/throw_test.py --build l2f/learning_to_fly/build_py_E_nb200_throw/src \
      --study l2f/sim/ablation_agg16.txt --policies l2f/policies/2026-11-30_split16_spl_*_2000k \
      l2f/policies/2026-11-30_E_spl_td3_ctanh_s77_2000k --throws 500
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'l2f' / 'py'))
import run_log  # noqa: E402

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()

CONDITIONS = {'throw': dict(angle=180, omega=10, vel=1.5, pos=0.3),
              'mild': dict(angle=90, omega=1, vel=1.0, pos=0.2)}
OTHER_TYPES = ['L2F_P_TAKEOFF', 'L2F_P_LAND', 'L2F_P_CIRCLE', 'L2F_P_LINE', 'L2F_P_EIGHT', 'L2F_P_FAST_CIRCLE',
               'L2F_P_P2P', 'L2F_P_GUST', 'L2F_P_WAYPOINT', 'L2F_P_SPLINE']


def common_options(study: Path) -> dict[str, str]:
    """The study file's `common` runtime options (KEY=VALUE words)."""
    words = []
    for line in study.read_text().splitlines():
        if line.split()[:1] == ['common']:
            words += line.split()[1:]
    return dict(w.split('=', 1) for w in words if re.match(r'^[A-Z][A-Z0-9_]*=', w))


def fly(l2f_sim, actor, n, seed, steps):
    """n throws flown by `actor`; per-throw metrics as arrays."""
    sim = l2f_sim.Sim(n, seed)
    sim.reset(np.ones(n, bool))
    st = sim.states()
    z0 = np.asarray(st['position'])[:, 2].copy()
    zmin = z0.copy()
    alive = np.ones(n, bool)
    crash_step = np.full(n, steps)
    hold = np.zeros(n, int)
    t_stable = np.full(n, np.nan)
    obs, _ = sim.observe()
    dt = 0.01
    for t in range(steps):
        with torch.no_grad():
            a = actor(torch.from_numpy(np.nan_to_num(np.asarray(obs, np.float32)))).numpy()
        out = sim.step(np.clip(a, -1, 1).astype(np.float32))
        obs = out['next_obs']
        st = sim.states()
        pos = np.asarray(st['position'])
        q = np.asarray(st['orientation'])
        w = np.linalg.norm(np.asarray(st['angular_velocity']), axis=1)
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
        zmin = np.where(alive, np.minimum(zmin, pos[:, 2]), zmin)
        calm = alive & (tilt < 15) & (w < 1.5)
        hold = np.where(calm, hold + 1, 0)
        newly = np.isnan(t_stable) & (hold >= 50)
        t_stable[newly] = (t + 1 - 49) * dt
        ended = alive & np.asarray(out['terminated'])
        crash_step[ended] = t + 1
        alive &= ~ended
    final_err = np.where(alive, np.linalg.norm(pos, axis=1), np.nan)
    return dict(crashed=~alive, stable=~np.isnan(t_stable), t_stable=t_stable, height_lost=z0 - zmin,
                final_err=final_err, crash_time=crash_step * dt)


def main() -> None:
    """Fly every policy under every condition; log a table and write the per-throw CSV."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--build', type=Path, required=True, help='build folder holding l2f_sim (with throw episodes)')
    ap.add_argument('--study', type=Path, required=True, help='study file whose `common` options are the test settings')
    ap.add_argument('--policies', type=Path, nargs='+', required=True, help='folders with actor.h5, or .h5 files')
    ap.add_argument('--throws', type=int, default=500)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    a = ap.parse_args()

    os.environ.update(common_options(a.study))
    for k in OTHER_TYPES:
        os.environ[k] = '0'
    os.environ['L2F_P_THROW'] = '1'
    sys.path.insert(0, str(a.build.resolve()))
    import l2f_sim
    from export import load_actor_h5
    from networks import Actor
    info = l2f_sim.info()
    steps = 500
    log.info('throw test: %d policies x %s, %d throws each, %d steps, build %s, settings of %s',
             len(a.policies), a.conditions, a.throws, steps, a.build, a.study)
    rows = []
    for cond in a.conditions:
        c = CONDITIONS[cond]
        os.environ.update({'L2F_THROW_ANGLE': str(c['angle']), 'L2F_THROW_OMEGA': str(c['omega']),
                           'L2F_THROW_VEL': str(c['vel']), 'L2F_THROW_POS': str(c['pos'])})
        log.info('--- %s: tilt <= %g deg, spin <= %g rad/s, velocity <= %g m/s, offset <= %g m', cond, c['angle'],
                 c['omega'], c['vel'], c['pos'])
        for p in a.policies:
            path = p / 'actor.h5' if p.is_dir() else p
            actor = load_actor_h5(Actor(info['obs_dim'], info['action_dim']), path)
            r = fly(l2f_sim, actor, a.throws, a.seed, steps)
            name = p.name if p.is_dir() else p.stem
            surv = ~r['crashed']
            log.info('%-45s crashed %5.1f%% | stabilised %5.1f%% (median %.2f s) | height lost median %.2f m '
                     '(p90 %.2f) | final error %.1f cm', name, 100 * r['crashed'].mean(), 100 * r['stable'].mean(),
                     np.nanmedian(r['t_stable']) if r['stable'].any() else float('nan'),
                     np.median(r['height_lost']), np.percentile(r['height_lost'], 90),
                     100 * np.nanmedian(r['final_err']) if surv.any() else float('nan'))
            for i in range(a.throws):
                rows.append([cond, name, i, int(r['crashed'][i]), int(r['stable'][i]), r['t_stable'][i],
                             r['height_lost'][i], r['final_err'][i], r['crash_time'][i]])
    path = run_log.csv_path('throws', script=__file__, when=STARTED_AT)
    run_log.write_csv(path, ['condition', 'policy', 'throw', 'crashed', 'stabilised', 't_stable_s', 'height_lost_m',
                             'final_error_m', 'end_time_s'], rows, script=__file__,
                      generated_at=datetime.now().astimezone(),
                      meta={'study': a.study, 'build': a.build, 'throws': a.throws, 'seed': a.seed})
    log.info('per-throw results: %s', path)


if __name__ == '__main__':
    main()
