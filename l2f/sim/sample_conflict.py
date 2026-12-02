"""Measure objective conflict per replay state during an otherwise unchanged MOO training.

Run one arm and seed per process (repeat for widths 64/16 and seeds 70/71):
  python l2f/sim/sample_conflict.py --study l2f/sim/ablation_sample_conflict.txt \
      --arm moo4sum_split64_spl --out l2f/out/runs/sample_conflict_64_s70 -- --seed 70

The study supplies the common recipe and arm options. Everything after --
goes to train.py, including --seed and an optional --build override. The
default build is E_nb200/src, without L2F_SENSOR_SIM. Critic checkpoints are not
saved by training, so this script measures live critics before actor updates at
600k, 1.2M and 2M steps. It does not launch the full study or flight evaluations.

For state i and objective k, u[i,k] = f[k] dQ1_k/da at a = actor(obs[i]).
The minimized actor loss is -mean(f[k] Q1_k), so its parameter gradient is
g[k] = -mean(J_actor[i].T u[i,k]). Actions are dimensionless motor commands;
u has scaled-return units per action unit and g per parameter unit. Cosines
are dimensionless. A negative cosine denotes conflict. The actor Jacobian
changes the geometry: motor-space conflict does not imply parameter conflict.

Outputs per snapshot: JSON summaries and metadata, CSV tables through run_log,
compressed NPZ with indices, slopes, parameter batch gradients and state labels,
and a precision/efficiency histogram. Pooled 4096-state gradients are labeled
separately from 256-state batches. Zero/nonfinite vectors are excluded, with
valid counts. Twin agreement >0.9 for BOTH objectives defines the trusted subset;
agreement measures consistency, not correctness. Strata overlap and are not
independent experiments. The statistical unit across runs remains the seed.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'l2f'))
sys.path.insert(0, str(ROOT / 'l2f' / 'py'))
import paths as l2f_paths  # noqa: E402
import run_log  # noqa: E402

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()
NORM_EPS = 1e-12
TWIN_THRESHOLD = 0.9
SAMPLE_SEED = 7


def cosine(u, v):
    """Cosine along the last axis. Norms <= NORM_EPS or nonfinite vectors give NaN."""
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    valid = (nu > NORM_EPS) & (nv > NORM_EPS) & np.isfinite(u).all(-1) & np.isfinite(v).all(-1)
    result = np.full(np.broadcast_shapes(nu.shape, nv.shape), np.nan)
    with np.errstate(invalid='ignore', over='ignore'):
        np.divide(np.sum(u * v, axis=-1), nu * nv, out=result, where=valid)
    return np.clip(result, -1, 1)


def distribution(values):
    """Finite-value distribution; conflict fraction = count(c < 0) / count(valid c)."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, q25=None, median=None, q75=None, conflict_fraction=None)
    q = np.percentile(values, [25, 50, 75])
    return dict(n=len(values), mean=float(values.mean()), q25=float(q[0]), median=float(q[1]),
                q75=float(q[2]), conflict_fraction=float(np.mean(values < 0)))


def situation_masks(obs_p, tasks, task_names):
    """Decode noiseless E observations; risk is a percentile proxy, not a crash label.

    Layout: src/config/parameters.h and simulator/operations_generic.h:
    position [0:3] (m), row-major rotation [3:12], velocity [12:15] (m/s),
    angular velocity [15:18] (rad/s). Tilt = acos(Rzz) in radians.
    """
    obs_p, tasks = np.asarray(obs_p), np.asarray(tasks)
    if obs_p.ndim != 2 or obs_p.shape[1] < 18 or not np.isfinite(obs_p[:, :18]).all():
        raise ValueError('Expected finite privileged E observations with at least 18 columns')
    error = np.linalg.norm(obs_p[:, :3].astype(np.float64), axis=1)
    tilt = np.arccos(np.clip(obs_p[:, 11].astype(np.float64), -1, 1))
    omega = np.linalg.norm(obs_p[:, 15:18].astype(np.float64), axis=1)
    tilt95, omega95 = float(np.percentile(tilt, 95)), float(np.percentile(omega, 95))
    high = (tilt > tilt95) | (omega > omega95)
    masks = {'all': np.ones(len(tasks), dtype=bool)}
    for task, name in enumerate(task_names):
        masks[f'task:{name}'] = tasks == task
    masks.update({'position:near': error < 0.05, 'position:far': error > 0.20,
                  'risk:high': high, 'risk:normal': ~high})
    return masks, {'near_position_m': 0.05, 'far_position_m': 0.20,
                   'tilt_p95_rad': tilt95, 'angular_speed_p95_rad_s': omega95,
                   'risk_rule': 'tilt > tilt_p95 OR angular_speed > angular_speed_p95; strict ties excluded'}


def measure_gradients(agent, obs, obs_p, batch_size=256):
    """Return twin slopes [2,N,K,A], loss gradients [chunks,K,P], chunk sizes.

    autograd.grad does not populate .grad or .jac and does not update optimizers.
    Chunking bounds graph memory. The weighted mean of chunk parameter gradients
    is the pooled gradient; the final short chunk, if any, keeps its true weight.
    """
    params = tuple(agent.actor.parameters())
    action_chunks, param_chunks, sizes = [], [], []
    # Actor and critics are deterministic. Only replay sampling uses randomness,
    # through snapshot's own NumPy generator.
    with torch.enable_grad():
        for start in range(0, len(obs), batch_size):
            x, xp = obs[start:start + batch_size], obs_p[start:start + batch_size]
            action = agent.actor(x)
            slopes = []
            for critic in agent.critics:
                a = action.detach().requires_grad_(True)
                q = critic(xp, a) * agent.factors
                per_group = [torch.autograd.grad(q[:, k].sum(), a, retain_graph=k + 1 < q.shape[1])[0]
                             for k in range(q.shape[1])]
                slopes.append(torch.stack(per_group, dim=1).detach().cpu().double().numpy())
            action_chunks.append(np.stack(slopes))
            q = agent.critics[0](xp, action) * agent.factors
            per_group = []
            for k in range(q.shape[1]):
                grad = torch.autograd.grad(-q[:, k].mean(), params, retain_graph=k + 1 < q.shape[1])
                per_group.append(torch.cat([g.reshape(-1) for g in grad]).detach().cpu().double().numpy())
            param_chunks.append(np.stack(per_group))
            sizes.append(len(x))
    return np.concatenate(action_chunks, axis=1), np.stack(param_chunks), np.asarray(sizes)


def nullable(value):
    """Represent undefined scalar values as JSON null and empty CSV cells."""
    return float(value) if np.isfinite(value) else None


def summarize(action_grads, parameter_grads, batch_sizes, names, masks):
    """One row per objective pair and situation; parameter pooling uses all states."""
    g0, g1 = action_grads
    twins = cosine(g0, g1)
    pooled = np.average(parameter_grads, axis=0, weights=batch_sizes)
    rows = []
    for a, b in combinations(range(len(names)), 2):
        c0, c1 = cosine(g0[:, a], g0[:, b]), cosine(g1[:, a], g1[:, b])
        trusted = (twins[:, a] > TWIN_THRESHOLD) & (twins[:, b] > TWIN_THRESHOLD)
        for label, mask in masks.items():
            n = int(mask.sum())
            motor = cosine(g0[mask, a].mean(0), g0[mask, b].mean(0)) if n else np.nan
            common = mask & np.isfinite(c0) & np.isfinite(c1)
            agreement = float(np.mean((c0[common] < 0) == (c1[common] < 0))) if common.any() else None
            row = dict(situation=label, objective_a=names[a], objective_b=names[b], n_states=n,
                       batch_motor_cos=nullable(motor),
                       batch_parameter_cos=nullable(cosine(pooled[a], pooled[b])) if label == 'all' else None,
                       twin_sign_agreement=agreement, **distribution(c0[mask]))
            for prefix, values in [('trusted_', c0[mask & trusted]), ('twin2_', c1[mask]),
                                   ('twin_a_', twins[mask, a]), ('twin_b_', twins[mask, b])]:
                row.update({prefix + key: value for key, value in distribution(values).items()})
            rows.append(row)
    return rows


def batch_comparisons(action_grads, parameter_grads, batch_sizes, names):
    """Matched, disjoint replay batches: mean slopes versus true actor-loss gradients."""
    rows, start = [], 0
    for batch, size in enumerate(batch_sizes):
        slopes = action_grads[0, start:start + size]
        for a, b in combinations(range(len(names)), 2):
            per_state = cosine(slopes[:, a], slopes[:, b])
            rows.append(dict(batch=batch, n_states=int(size), objective_a=names[a], objective_b=names[b],
                             motor_cos=nullable(cosine(slopes[:, a].mean(0), slopes[:, b].mean(0))),
                             parameter_cos=nullable(cosine(parameter_grads[batch, a], parameter_grads[batch, b])),
                             **distribution(per_state)))
        start += size
    return rows


def direction_flips(rows, masks):
    """Descriptive sign reversals of mean per-state cosine between disjoint strata."""
    flips = []
    for first, second in combinations(rows, 2):
        if (first['objective_a'], first['objective_b']) != (second['objective_a'], second['objective_b']):
            continue
        x, y = first['mean'], second['mean']
        if x is None or y is None or x * y >= 0:
            continue
        if np.any(masks[first['situation']] & masks[second['situation']]):
            continue
        flips.append({key: first[key] for key in ('objective_a', 'objective_b')} | {
            'situation_a': first['situation'], 'situation_b': second['situation'],
            'mean_a': x, 'mean_b': y, 'n_a': first['n'], 'n_b': second['n'],
            'trusted_mean_a': first['trusted_mean'], 'trusted_mean_b': second['trusted_mean']})
    return flips


def write_table(out, kind, rows):
    """Use shared CSV naming and metadata; place study artifacts in the run folder."""
    path = out / run_log.csv_path(kind, script=__file__, when=STARTED_AT).name
    run_log.write_csv(path, list(rows[0]), [list(row.values()) for row in rows], script=__file__)
    return path.name


def plot_histogram(out, step, action_grads, parameter_grads, batch_sizes, names):
    """Export a headless scientific plot; no plotting RNG or training state is used."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    a, b = names.index('precision'), names.index('efficiency')
    g0, g1 = action_grads
    c = cosine(g0[:, a], g0[:, b])
    twins = cosine(g0, g1)
    trusted = (twins[:, a] > TWIN_THRESHOLD) & (twins[:, b] > TWIN_THRESHOLD)
    figure = Figure(figsize=(8, 4.5), layout='constrained')
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    bins = np.linspace(-1, 1, 41)
    ax.hist(c[np.isfinite(c)], bins=bins, alpha=0.6, label='All valid states')
    ax.hist(c[trusted & np.isfinite(c)], bins=bins, histtype='step', linewidth=1.5,
            label=f'Both twin cosines > {TWIN_THRESHOLD:g}')
    pooled = np.average(parameter_grads, axis=0, weights=batch_sizes)
    for value, label, color in [
        (cosine(g0[:, a].mean(0), g0[:, b].mean(0)), 'Pooled motor cosine', 'C2'),
        (cosine(pooled[a], pooled[b]), 'Pooled parameter cosine', 'C3')]:
        if np.isfinite(value):
            ax.axvline(float(value), color=color, linestyle='--', label=f'{label}: {float(value):.3f}')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set(xlabel='Precision–efficiency action-gradient cosine', ylabel='Replay states',
           title=f'Step {step:,}: per-state conflict and pooled comparisons', xlim=(-1, 1))
    ax.legend(fontsize='small')
    path = out / f'precision_efficiency_{step}.png'
    figure.savefig(path, dpi=160)
    return path.name


def snapshot(agent, buf, reward_matrix, step, requested_at, args, task_names):
    """Measure and persist one snapshot without consuming the training generator."""
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = buf.indices(rng, args.samples)
    obs, obs_p = buf.batch(idx, reward_matrix)[:2]
    names = list(agent.names)
    gradients, params, sizes = measure_gradients(agent, obs, obs_p, agent.cfg.batch)
    masks, thresholds = situation_masks(obs_p.detach().cpu().numpy(), buf.task[idx], task_names)
    rows = summarize(gradients, params, sizes, names, masks)
    batches = batch_comparisons(gradients, params, sizes, names)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    raw = out / f'samples_{step}.npz'
    np.savez_compressed(raw, indices=idx, tasks=buf.task[idx], obs=obs.detach().cpu().numpy(),
                        obs_p=obs_p.detach().cpu().numpy(), names=np.asarray(names),
                        action_gradients=gradients, parameter_gradients=params, batch_sizes=sizes,
                        factors=agent.factors.detach().cpu().numpy())
    files = {'samples': raw.name, 'summary': write_table(out, f'summary_{step}', rows),
             'batches': write_table(out, f'batches_{step}', batches),
             'histogram': plot_histogram(out, step, gradients, params, sizes, names)}
    result = dict(step=step, requested_at=requested_at, measured_before_actor_update=True,
                  sample_seed=SAMPLE_SEED, sample_count=len(idx), unique_sample_count=len(np.unique(idx)),
                  replay_size=buf.n, sampling='uniform with replacement', names=names,
                  batch_size=agent.cfg.batch, batch_sizes=sizes.tolist(), norm_eps=NORM_EPS,
                  twin_threshold=TWIN_THRESHOLD, thresholds=thresholds,
                  parameter_comparison='pooled across all states only; per-batch results in batches table',
                  rows=rows, direction_flips=direction_flips(rows, masks), files=files)
    (out / f'snapshot_{step}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    log.info('step %d: saved %d states, %d batches and %d pair/situation rows to %s',
             step, len(idx), len(sizes), len(rows), out)
    return result


def parse_args(argv):
    """Separate analysis options from the train.py arguments after --."""
    split = argv.index('--') if '--' in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=l2f_paths.run_dir(f'sample_conflict_{STARTED_AT:%Y%m%d_%H%M%S}'))
    ap.add_argument('--at', nargs='+', type=int, default=[600_000, 1_200_000, 2_000_000])
    ap.add_argument('--samples', type=int, default=4096)
    ap.add_argument('--study', type=Path, required=True, help='ablation study with the common recipe and arms')
    ap.add_argument('--arm', required=True, help='one arm from --study. Run one seed per process')
    args = ap.parse_args(argv[:split])
    if args.samples < 1 or min(args.at) < 0:
        ap.error('--samples must be positive. Snapshot steps must be nonnegative.')
    from ablation import read_study, split_words, env_args
    common, arms, _, _ = read_study(args.study)
    if args.arm not in arms:
        ap.error(f'Arm {args.arm!r} is absent from {args.study}.')
    env, flags = split_words(common + arms[args.arm])
    train_args = flags + env_args(env) + argv[split + 1:]
    # Let argparse read the options needed here. train.py parses all other options.
    training = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    training.add_argument('--build')
    training.add_argument('--steps', type=int, default=max(args.at) + 101)
    training.add_argument('--moo')
    training.add_argument('--parts', type=int, default=8)
    training.add_argument('--grouping', default='default')
    config, _ = training.parse_known_args(train_args)
    if config.moo != 'parts' or config.parts != 4 or config.grouping != 'default':
        ap.error('Select --moo parts --parts 4 with the default grouping for Task 2.')
    if config.build is None:
        train_args += ['--build', str(l2f_paths.build_py_src('E_nb200'))]
    train_args += ['--steps', str(config.steps)]
    # TD3 actor updates occur every 20 steps strictly after step 30,000.
    latest = max(30_020, ((max(args.at) + 19) // 20) * 20)
    if config.steps <= latest:
        ap.error(f'--steps must exceed {latest} to reach all requested snapshots.')
    args.at = sorted(set(args.at))
    return args, train_args


def main():
    args, train_args = parse_args(sys.argv[1:])
    # Check the histogram dependency before starting training.
    import matplotlib.figure  # noqa: F401
    import moo
    import train
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(script=Path(__file__).name, started_at=STARTED_AT.isoformat(), train_args=train_args,
                    study=str(args.study), arm=args.arm,
                    requested_at=args.at, samples=args.samples, sample_seed=SAMPLE_SEED,
                    norm_eps=NORM_EPS, twin_threshold=TWIN_THRESHOLD,
                    numpy_version=np.__version__, torch_version=torch.__version__)
    manifest_path = args.out / 'run.json'
    if manifest_path.exists():
        raise FileExistsError(f'Output folder already contains a run: {manifest_path}')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    done = set()
    original, original_argv = moo.MooTD3.train_actor, sys.argv

    def patched(self, buf, rng, reward_matrix, step):
        due = [t for t in args.at if step >= t and t not in done]
        if due:
            snapshot(self, buf, reward_matrix, step, due, args, moo.TASK_NAMES)
            done.update(due)
        return original(self, buf, rng, reward_matrix, step)

    try:
        moo.MooTD3.train_actor = patched
        sys.argv = ['train.py'] + train_args
        train.main()
        missing = set(args.at) - done
        if missing:
            raise RuntimeError(f'Training ended before requested snapshots: {sorted(missing)}')
        log.info('completed all %d requested snapshots', len(done))
    finally:
        moo.MooTD3.train_actor = original
        sys.argv = original_argv


if __name__ == '__main__':
    main()
