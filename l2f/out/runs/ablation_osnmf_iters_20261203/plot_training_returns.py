"""Plot recorded training statistics for the four OS-NMF-PGA iteration caps.

R_s(t) is seed s's logged mean return over its last 200 completed episodes, in
reward units, at training step t. For eight seeds, mean(t) = sum_s R_s(t) / 8.
The median is the average of the fourth and fifth sorted seed returns at t.
These are training returns, not actor or critic losses. No smoothing is added.

Run with a Python environment that has numpy and matplotlib installed.
Use --gradient-stats for the 15 gradient metrics instead of training return.
These metrics are means within 50k-step bins, plotted at the bin midpoints.
Cosines are dot(g_a, g_b) / (norm(g_a) * norm(g_b)), and norms are L2 norms.
Weights are the coefficients w in the aggregated gradient sum_s w_s * g_s.
step_norm is that gradient's L2 norm, before the optimizer updates parameters.
All values retain the numerical scale recorded by moo.py.
"""
import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
import run_log

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()
CAPS = (10, 30, 100, 200)
SEEDS = tuple(range(70, 78))
GRADIENT_METRICS = (
    'cos_efficiency_safety', 'cos_precision_efficiency', 'cos_precision_safety',
    'cos_time_efficiency', 'cos_time_precision', 'cos_time_safety',
    'norm_efficiency', 'norm_precision', 'norm_safety', 'norm_time', 'step_norm',
    'weight_efficiency', 'weight_precision', 'weight_safety', 'weight_time',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--gradient-stats', action='store_true', help='plot all 15 recorded gradient metrics')
    args = parser.parse_args()
    metrics = GRADIENT_METRICS if args.gradient_stats else ('return',)
    source = HERE / 'results' / 'curves.csv'
    data = defaultdict(dict)
    with source.open() as f:
        for row in csv.DictReader(line for line in f if not line.startswith('#')):
            if row['metric'] in metrics:
                key = (row['metric'], row['arm'], int(row['seed']))
                step = int(row['step'])
                if step in data[key]:
                    raise ValueError(f'Duplicate metric value: {key}, step {step}')
                data[key][step] = float(row['value'])

    for metric in metrics:
        plot_metric(metric, data)


def plot_metric(metric, data):
    steps = (list(range(100_000, 2_000_001, 100_000)) if metric == 'return'
             else list(range(25_000, 2_025_001, 50_000)))
    values = {}
    for cap in CAPS:
        for seed in SEEDS:
            key = (metric, f'osnmf_i{cap}', seed)
            if set(data[key]) != set(steps):
                raise ValueError(f'Expected {len(steps)} aligned samples: {key}')
        values[cap] = np.array([[data[(metric, f'osnmf_i{cap}', seed)][t] for t in steps] for seed in SEEDS])
        if not np.isfinite(values[cap]).all():
            raise ValueError(f'Metric values must be finite: {metric}, cap {cap}')

    all_values = np.concatenate(list(values.values()))
    low, high = all_values.min(), all_values.max()
    padding = 0.06 * (high - low) if high > low else 0.06 * max(abs(high), 1)
    limits = (-1.05, 1.05) if metric.startswith('cos_') else (low - padding, high + padding)
    output = HERE / 'results' / 'plots'
    if metric != 'return':
        output /= metric
    output.mkdir(parents=True, exist_ok=True)
    if metric == 'return':
        ylabel = 'Mean episode return (reward units; higher is better)'
    elif metric.startswith('cos_'):
        ylabel = 'Gradient cosine similarity'
    elif metric.startswith('weight_'):
        ylabel = 'Gradient aggregation weight'
    else:
        ylabel = 'Aggregated gradient L2 norm' if metric == 'step_norm' else 'Objective gradient L2 norm'
    x = np.array(steps) / 1_000_000
    for cap in CAPS:
        fig, ax = plt.subplots(figsize=(11, 7))
        for seed, color, y in zip(SEEDS, plt.get_cmap('tab10').colors, values[cap]):
            ax.plot(x, y, color=color, linewidth=1.25, alpha=0.65, label=f'Seed {seed}')
        ax.plot(x, values[cap].mean(axis=0), color='#111827', linewidth=2.8, label='Mean (8 seeds)', zorder=10)
        ax.plot(x, np.median(values[cap], axis=0), color='#b51775', linestyle='--', linewidth=2.8,
                label='Median (8 seeds)', zorder=11)
        title = f'OS-NMF-PGA: max internal iterations = {cap}'
        if metric != 'return':
            title += f'\n{metric}'
        ax.set(title=title, xlabel='Training steps (millions)', ylabel=ylabel,
               xlim=(x[0], x[-1]), ylim=limits)
        ax.set_xticks([0.1, 0.5, 1.0, 1.5, 2.0] if metric == 'return' else [0, 0.5, 1.0, 1.5, 2.0])
        if metric.startswith(('cos_', 'weight_')):
            ax.axhline(0, color='#6b7280', linewidth=0.8, linestyle=':', zorder=0)
        ax.grid(alpha=0.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=9)
        detail = ('Each seed: last 200 completed episodes.' if metric == 'return'
                  else 'Each seed: 50k-step bin means, plotted at bin midpoints.')
        fig.text(0.5, 0.025, detail + ' Mean and median: across seeds. No added smoothing.',
                 ha='center', fontsize=8, color='#4b5563')
        fig.subplots_adjust(left=0.12, right=0.97, top=0.91, bottom=0.25)
        path = output / (f'training_return_max_iters_{cap}.png' if metric == 'return' else f'{metric}_max_iters_{cap}.png')
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)
        log.info('Saved %s (8 seeds, mean, median; %d samples per line)', path, len(steps))


if __name__ == '__main__':
    main()
