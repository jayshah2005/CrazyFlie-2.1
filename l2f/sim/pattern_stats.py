"""Significance tests for the zero-shot pattern test (pattern_test.py): every arm against a baseline.

The unit is the seed: each seed's median over its checkpoints (crash: mean, as crashes are rare), so the correlated checkpoints of one
run are not counted as independent samples (as study_stats.py). Per arm and metric: median
difference to the baseline with a bootstrap 95% interval (resampling seeds), a two-sided
Mann-Whitney U test, Cliff's delta (-1..1, sign as the difference) and the Holm-corrected p value.

Two levels:
  headline  per seed, the mean over the held-out patterns (every pattern but the trained circle)
            of each metric; Holm over arms x metrics within each condition and speed.
  pattern   per pattern; Holm over arms x patterns x metrics within each condition and speed.
Metrics (lower is better): err (mean tracking error, cm), max (max error, cm), peak (error peak
after corners and jumps, cm; polygons and square wave), du (mean motor command change per step),
crash (% of episodes).

Usage: python l2f/sim/pattern_stats.py --csv logs/pattern_test_patterns_20261129_142453.csv \
         --baseline td3 --out l2f/docs/results/patterns/stats.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_log  # noqa: E402
from study_stats import bootstrap_ci, cliffs_delta, holm  # noqa: E402

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()
METRICS = ['err', 'max', 'peak', 'du', 'crash']
TRAINED = 'circle'


def load(path: Path) -> list[dict]:
    """Rows of a pattern_test CSV (comment lines skipped), numbers parsed."""
    with path.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    for r in rows:
        r['seed'] = int(r['seed'])
        r['speed'] = float(r['speed'])
        for k in METRICS:
            r[k] = float(r[k])
    return rows


def seed_values(rows: list[dict], metric: str, patterns: list[str]) -> dict[str, dict[int, float]]:
    """{arm: {seed: value}}: per pattern the median over checkpoints, then the mean over patterns.
    Error metrics skip checkpoints where every episode crashed (-1); peak skips smooth patterns."""
    by = {}
    for r in rows:
        if r['pattern'] not in patterns:
            continue
        v = r[metric]
        if metric != 'crash' and v < 0:
            continue
        by.setdefault(r['arm'], {}).setdefault(r['seed'], {}).setdefault(r['pattern'], []).append(v)
    # crashes are rare, so the median over a seed's checkpoints is mostly 0: use their mean
    agg = st.mean if metric == 'crash' else st.median
    return {arm: {s: st.mean(agg(v) for v in pats.values()) for s, pats in seeds.items()}
            for arm, seeds in by.items()}


def compare(vals: dict[str, dict[int, float]], baseline: str, rng) -> list[dict]:
    """One result per arm against the baseline."""
    out = []
    b = np.array(list(vals.get(baseline, {}).values()))
    for arm, seeds in vals.items():
        if arm == baseline or len(b) < 2 or len(seeds) < 2:
            continue
        a = np.array(list(seeds.values()))
        lo, hi = bootstrap_ci(a, b, rng)
        out.append({'arm': arm, 'n': len(a), 'baseline_median': float(np.median(b)), 'arm_median': float(np.median(a)),
                    'diff': float(np.median(a) - np.median(b)), 'ci_lo': lo, 'ci_hi': hi,
                    'p': float(mannwhitneyu(a, b, alternative='two-sided').pvalue), 'cliff': cliffs_delta(a, b)})
    return out


def main() -> None:
    """Run the tests and log the results."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--csv', type=Path, required=True, help='pattern_test.py output CSV')
    ap.add_argument('--baseline', default='td3')
    ap.add_argument('--arms', nargs='+', help='compare only these arms with the baseline (default: all)')
    ap.add_argument('--out', type=Path, help='results CSV (default: logs/)')
    a = ap.parse_args()

    rows = load(a.csv)
    if a.arms:
        rows = [r for r in rows if r['arm'] in a.arms or r['arm'] == a.baseline]
    rng = np.random.default_rng(0)
    patterns = list(dict.fromkeys(r['pattern'] for r in rows))
    held_out = [p for p in patterns if p != TRAINED]
    results = []
    for cond in dict.fromkeys(r['condition'] for r in rows):
        for speed in dict.fromkeys(r['speed'] for r in rows):
            sel = [r for r in rows if r['condition'] == cond and r['speed'] == speed]
            for level, groups in (('headline', [('held_out', held_out)]), ('pattern', [(p, [p]) for p in patterns])):
                block = []
                for name, pats in groups:
                    for metric in METRICS:
                        vals = seed_values(sel, metric, pats)
                        if not any(vals.values()):
                            continue  # peak on a smooth pattern
                        block += [{'level': level, 'condition': cond, 'speed': speed, 'pattern': name,
                                   'metric': metric, **c} for c in compare(vals, a.baseline, rng)]
                for r, p in zip(block, holm([r['p'] for r in block])):
                    r['p_holm'] = p
                results += block

    for r in results:
        if r['level'] != 'headline':
            continue
        mark = '**' if r['p_holm'] < 0.05 else ('* ' if r['p'] < 0.05 else '  ')
        log.info('%s %-5s x%-3g | %-24s | %-5s | %s %8.4f -> %8.4f  diff %+8.4f [%+.4f, %+.4f]  p %.4f  holm %.4f  '
                 'cliff %+.2f', mark, r['condition'], r['speed'], r['arm'], r['metric'], a.baseline,
                 r['baseline_median'], r['arm_median'], r['diff'], r['ci_lo'], r['ci_hi'], r['p'], r['p_holm'], r['cliff'])
    sig = [r for r in results if r['level'] == 'pattern' and r['p_holm'] < 0.05]
    log.info('per pattern: %d of %d comparisons hold after Holm', len(sig), sum(r['level'] == 'pattern' for r in results))
    for r in sig:
        log.info('   %-5s x%-3g | %-24s | %-8s %-5s diff %+8.4f [%+.4f, %+.4f]  holm %.4f', r['condition'], r['speed'],
                 r['arm'], r['pattern'], r['metric'], r['diff'], r['ci_lo'], r['ci_hi'], r['p_holm'])

    fields = ['level', 'condition', 'speed', 'pattern', 'metric', 'arm', 'n', 'baseline_median', 'arm_median',
              'diff', 'ci_lo', 'ci_hi', 'p', 'p_holm', 'cliff']
    path = a.out or run_log.csv_path('stats', script=__file__, when=STARTED_AT)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_log.write_csv(path, fields, [[r[k] for k in fields] for r in results], script=__file__, generated_at=datetime.now().astimezone())
    log.info('** holds after Holm, * p < 0.05 before; results in %s', path)


if __name__ == '__main__':
    main()
