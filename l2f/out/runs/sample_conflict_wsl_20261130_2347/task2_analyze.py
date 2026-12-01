"""Compute report tables from the four Task 2 runs, without changing training."""
from datetime import datetime
from itertools import combinations
from pathlib import Path
import csv
import json
import re
import sys

import numpy as np
import torch

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / 'l2f/py'), str(ROOT / 'l2f/sim')]
import run_log
from export import load_actor_h5
from networks import Actor, fast_tanh
from moo import TASK_NAMES
from sample_conflict import cosine, distribution, situation_masks

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()
OUT = ROOT / 'l2f/out/runs/sample_conflict_wsl_20261130_2347'
STEPS = (600000, 1200000, 2000000)
torch.set_num_threads(1)


def read_table(path):
    with path.open() as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith('#')))


def actor_gram(actor, x, slopes, expected):
    """Use the project's 1-y^2 backward rule; validate against saved batch gradients."""
    n = len(x)
    u = torch.from_numpy(slopes.transpose(1, 0, 2, 3).reshape(n, 8, 4)).float()
    with torch.no_grad():
        h1 = fast_tanh(actor.layers[0](x))
        h2 = fast_tanh(actor.layers[1](h1))
        action = fast_tanh(actor.layers[2](h2))
        d3 = -u * (1 - action[:, None, :] ** 2)
        d2 = (d3 @ actor.layers[2].weight) * (1 - h2[:, None, :] ** 2)
        d1 = (d2 @ actor.layers[1].weight) * (1 - h1[:, None, :] ** 2)
        gram = torch.zeros((n, 8, 8), dtype=torch.float64)
        layers = [(d1, x), (d2, h1), (d3, h2)]
        for delta, features in layers:
            gram += torch.bmm(delta.double(), delta.double().transpose(1, 2)) * (
                1 + features.double().square().sum(1))[:, None, None]
        errors = []
        for chunk, start in enumerate(range(0, n, 256)):
            flat = []
            for delta, features in layers:
                dd, ff = delta[start:start + 256, :4], features[start:start + 256]
                flat.extend([(torch.einsum('nko,ni->koi', dd, ff) / len(dd)).reshape(4, -1), dd.mean(0)])
            reconstructed = torch.cat(flat, 1).double()
            target = torch.from_numpy(expected[chunk])
            errors.extend(((reconstructed - target).norm(dim=1) / target.norm(dim=1).clamp_min(1e-30)).tolist())
    # Independent explicit autograd check on three states, including both twins.
    explicit_errors = []
    for i in (0, n // 2, n - 1):
        # Use the same forward batch shape as reconstruction. Float32 GEMM
        # rounding can differ for a one-state forward near saturation.
        action_i = actor(x)[i:i + 1]
        vectors = []
        for k in range(8):
            gradients = torch.autograd.grad(-(action_i * u[i, k]).sum(), tuple(actor.parameters()), retain_graph=k < 7)
            vectors.append(torch.cat([v.reshape(-1) for v in gradients]).double())
        jac = torch.stack(vectors)
        direct = jac @ jac.T
        explicit_errors.append(float((direct - gram[i]).norm() / direct.norm().clamp_min(1e-30)))
    assert max(errors) < 1e-5, max(errors)
    assert max(explicit_errors) < 1e-5, max(explicit_errors)
    norms = gram.diagonal(dim1=1, dim2=2).sqrt().numpy()
    denom = norms[:, :, None] * norms[:, None, :]
    valid = (norms[:, :, None] > 1e-12) & (norms[:, None, :] > 1e-12)
    cos = np.full(denom.shape, np.nan)
    np.divide(gram.numpy(), denom, out=cos, where=valid)
    return np.clip(cos, -1, 1), norms, max(errors), max(explicit_errors)


def main():
    for seed in (70, 71):
        for width in (64, 16):
            for step in STEPS:
                assert (OUT / f'width{width}_s{seed}/snapshot_{step}.json').is_file()
    rows, batches, checks, histograms = [], [], [], []
    for width in (64, 16):
        for seed in (70, 71):
            folder = OUT / f'width{width}_s{seed}'
            text = (OUT / f'width{width}_s{seed}.log').read_text()
            run_name = re.search(r'run (\S+): variant', text)[1]
            for step in STEPS:
                snap = json.loads((folder / f'snapshot_{step}.json').read_text())
                with np.load(folder / snap['files']['samples'], allow_pickle=False) as raw:
                    x = torch.from_numpy(raw['obs'])
                    slopes = raw['action_gradients']
                    expected = raw['parameter_gradients']
                    obs_p, tasks = raw['obs_p'], raw['tasks']
                actor = load_actor_h5(Actor(x.shape[1]), ROOT / 'l2f/out/checkpoints/multirotor_td3' / run_name / f'actor_{step:015d}.h5')
                actor_cos, actor_norms, error, explicit_error = actor_gram(actor, x, slopes, expected)
                masks, _ = situation_masks(obs_p, tasks, TASK_NAMES)
                twins = cosine(slopes[0], slopes[1])
                original = {(r['objective_a'], r['objective_b'], r['situation']): r for r in snap['rows']}
                for a, b in combinations(range(4), 2):
                    names = snap['names']
                    motor_cos = cosine(slopes[0, :, a], slopes[0, :, b])
                    pc0, pc1 = actor_cos[:, a, b], actor_cos[:, 4 + a, 4 + b]
                    motor_trust = (twins[:, a] > .9) & (twins[:, b] > .9)
                    actor_twins_a, actor_twins_b = actor_cos[:, a, 4 + a], actor_cos[:, b, 4 + b]
                    actor_trust = (actor_twins_a > .9) & (actor_twins_b > .9)
                    for label, mask in masks.items():
                        row = dict(width=width, seed=seed, step=step, **original[names[a], names[b], label])
                        for prefix, values, weights in [
                            ('motor', motor_cos, np.linalg.norm(slopes[0, :, a], axis=1) * np.linalg.norm(slopes[0, :, b], axis=1)),
                            ('actor', pc0, actor_norms[:, a] * actor_norms[:, b])]:
                            valid = mask & np.isfinite(values) & np.isfinite(weights) & (weights > 0)
                            row[prefix + '_norm_weighted_cosine_mean'] = float(np.average(values[valid], weights=weights[valid])) if valid.any() else None
                        for prefix, values in [('actor_', pc0[mask]), ('actor_twin2_', pc1[mask]),
                                               ('motor_trusted_actor_', pc0[mask & motor_trust]),
                                               ('actor_trusted_', pc0[mask & actor_trust]),
                                               ('actor_twin_a_', actor_twins_a[mask]), ('actor_twin_b_', actor_twins_b[mask])]:
                            row.update({prefix + k: v for k, v in distribution(values).items()})
                        valid = mask & np.isfinite(motor_cos) & np.isfinite(pc0)
                        row['motor_actor_sign_agreement'] = float(np.mean((motor_cos[valid] < 0) == (pc0[valid] < 0))) if valid.any() else None
                        rows.append(row)
                    if (a, b) == (1, 2):
                        histograms.append((width, seed, step, motor_cos, pc0, original[names[a], names[b], 'all']))
                for r in read_table(folder / snap['files']['batches']):
                    a, b = names.index(r['objective_a']), names.index(r['objective_b'])
                    start = int(r['batch']) * 256
                    vals = actor_cos[start:start + int(r['n_states']), a, b]
                    batches.append(dict(width=width, seed=seed, step=step, **r,
                                        **{'actor_state_' + k: v for k, v in distribution(vals).items()}))
                checks.append(dict(width=width, seed=seed, step=step, batch_gradient_max_relative_error=error,
                                   explicit_state_gram_max_relative_error=explicit_error,
                                   sample_count=snap['sample_count'], unique_sample_count=snap['unique_sample_count'],
                                   replay_size=snap['replay_size'], **snap['thresholds']))
                log.info('width%d seed%d step%d: batch reconstruction %.3g; explicit Gram check %.3g', width, seed, step, error, explicit_error)
    files = {}
    for kind, values in [('combined_summary', rows), ('combined_batches', batches)]:
        path = OUT / run_log.csv_path(kind, script=__file__, when=STARTED_AT).name
        run_log.write_csv(path, list(values[0]), [list(r.values()) for r in values], script=__file__)
        files[kind] = path.name
    (OUT / 'analysis_validation.json').write_text(json.dumps({'checks': checks, 'files': files}, indent=2) + '\n')
    figures(histograms, rows)


def figures(histograms, rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(13, 13), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 3)
    for index, (width, seed, step, motor, actor, pooled) in enumerate(histograms):
        ax = axes[index // 3, index % 3]
        bins = np.linspace(-1, 1, 41)
        ax.hist(motor[np.isfinite(motor)], bins=bins, density=True, color='0.7', alpha=.6, label='Per-state motor')
        ax.hist(actor[np.isfinite(actor)], bins=bins, density=True, histtype='step', color='C0', label='Per-state actor')
        ax.axvline(pooled['batch_motor_cos'], color='0.35', linestyle='--', label='Pooled motor')
        ax.axvline(pooled['batch_parameter_cos'], color='C0', linestyle='--', label='Pooled actor')
        ax.axvline(0, color='black', linewidth=.7)
        ax.set(title=f'Width {width}, seed {seed}, {step / 1e6:g}M steps', xlim=(-1, 1), xlabel='Gradient cosine', ylabel='Density')
        if index == 0:
            ax.legend(fontsize=7)
    fig.suptitle('Precision–efficiency conflict: state distributions and pooled directions')
    fig.savefig(OUT / 'precision_efficiency_histograms_all_runs.png', dpi=160)
    fig = Figure(figsize=(13, 4.2), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    selected = [r for r in rows if r['situation'] == 'all' and r['objective_a'] == 'precision' and r['objective_b'] == 'efficiency']
    for width in (64, 16):
        for seed in (70, 71):
            group = sorted([r for r in selected if r['width'] == width and r['seed'] == seed], key=lambda r: r['step'])
            for ax, key, scale in zip(axes, ['conflict_fraction', 'actor_conflict_fraction', 'batch_parameter_cos'], [100, 100, 1]):
                ax.plot([r['step'] / 1e6 for r in group], [r[key] * scale for r in group],
                        color='C0' if width == 64 else 'C1', linestyle='-' if seed == 70 else '--',
                        marker='o' if seed == 70 else 's', label=f'Width {width}, seed {seed}')
    for ax in axes:
        ax.set(xlabel='Training steps (millions)', xticks=[.6, 1.2, 2])
        ax.grid(alpha=.2)
    axes[0].set(title='Per-state motor conflict', ylabel='States in conflict (%)', ylim=(0, 100))
    axes[1].set(title='Per-state actor conflict', ylabel='States in conflict (%)', ylim=(0, 100))
    axes[2].set(title='Pooled actor-gradient cosine', ylabel='Cosine', ylim=(-1, 1))
    axes[2].axhline(0, color='black', linewidth=.8)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / 'precision_efficiency_training_comparison.png', dpi=160)


if __name__ == '__main__':
    main()
