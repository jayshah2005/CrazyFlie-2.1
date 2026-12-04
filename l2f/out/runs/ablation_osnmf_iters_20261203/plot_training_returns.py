"""Plot the recorded training returns for the four OS-NMF-PGA iteration caps.

R_s(t) is seed s's logged mean return over its last 200 completed episodes, in
reward units, at training step t. For eight seeds, mean(t) = sum_s R_s(t) / 8.
The median is the average of the fourth and fifth sorted seed returns at t.
These are training returns, not actor or critic losses. No smoothing is added.

Run with a Python environment that has numpy and matplotlib installed.
"""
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


def main():
    source = HERE / 'results' / 'curves.csv'
    data = defaultdict(dict)
    with source.open() as f:
        for row in csv.DictReader(line for line in f if not line.startswith('#')):
            if row['metric'] == 'return':
                key = (row['arm'], int(row['seed']))
                step = int(row['step'])
                if step in data[key]:
                    raise ValueError(f'Duplicate training return: {key}, step {step}')
                data[key][step] = float(row['value'])

    steps = list(range(100_000, 2_000_001, 100_000))
    values = {}
    for cap in CAPS:
        for seed in SEEDS:
            key = (f'osnmf_i{cap}', seed)
            if set(data[key]) != set(steps):
                raise ValueError(f'Expected 20 training returns from 100k through 2M steps: {key}')
        values[cap] = np.array([[data[(f'osnmf_i{cap}', seed)][t] for t in steps] for seed in SEEDS])
        if not np.isfinite(values[cap]).all():
            raise ValueError(f'Training returns must be finite: cap {cap}')

    all_values = np.concatenate(list(values.values()))
    low, high = all_values.min(), all_values.max()
    padding = 0.06 * (high - low)
    output = HERE / 'results' / 'plots'
    output.mkdir(exist_ok=True)
    x = np.array(steps) / 1_000_000
    for cap in CAPS:
        fig, ax = plt.subplots(figsize=(11, 7))
        for seed, color, y in zip(SEEDS, plt.get_cmap('tab10').colors, values[cap]):
            ax.plot(x, y, color=color, linewidth=1.25, alpha=0.65, label=f'Seed {seed}')
        ax.plot(x, values[cap].mean(axis=0), color='#111827', linewidth=2.8, label='Mean (8 seeds)', zorder=10)
        ax.plot(x, np.median(values[cap], axis=0), color='#b51775', linestyle='--', linewidth=2.8,
                label='Median (8 seeds)', zorder=11)
        ax.set(title=f'OS-NMF-PGA: max internal iterations = {cap}',
               xlabel='Training steps (millions)', ylabel='Mean episode return (reward units; higher is better)',
               xlim=(0.1, 2.0), ylim=(low - padding, high + padding))
        ax.set_xticks([0.1, 0.5, 1.0, 1.5, 2.0])
        ax.grid(alpha=0.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=9)
        fig.text(0.5, 0.025, 'Each seed: last 200 completed episodes. Mean and median: across seeds at each step. No added smoothing.',
                 ha='center', fontsize=8, color='#4b5563')
        fig.subplots_adjust(left=0.12, right=0.97, top=0.91, bottom=0.25)
        path = output / f'training_return_max_iters_{cap}.png'
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)
        log.info('Saved %s (8 seeds, mean, median; 20 samples per line)', path)


if __name__ == '__main__':
    main()
