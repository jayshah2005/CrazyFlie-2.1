"""Check early_stop.py's patience rule on made-up validation sequences (no simulator needed).

Usage: python l2f/py/test_early_stop.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import run_log  # noqa: E402
from early_stop import EarlyStopper  # noqa: E402

log = run_log.setup(__file__)
K = 100_000


def run(seq, **kw):
    """Feed (crash %, error cm) per validation from step 1M; returns the stopper and the step it stopped at."""
    s = EarlyStopper(**kw)
    for i, (c, e) in enumerate(seq):
        step = 1_000_000 + i * K
        if s.update(step, c, e)['stop']:
            return s, step
    return s, None


def check(name, cond):
    log.info('%-58s %s', name, 'ok' if cond else 'FAILED')
    if not cond:
        raise SystemExit(1)


# 1. flat from the start: first smoothed score at 1.2M is the best; no improvement after; never before 2M
s, stop = run([(2.0, 6.0)] * 30)
check('flat: stops at min steps 2M, best = first smoothed (1.2M)', stop == 2_000_000 and s.best[0] == 1_200_000)

# 2. still improving 3% error per validation (above the 2% threshold): runs to the cap
s, stop = run([(2.0, 6.0 * 0.97 ** i) for i in range(40)])
check('steady 3% gains: never stops', stop is None and s.best[0] == 1_000_000 + 39 * K)

# 3. slow 1% gains: each one below 2%, but the best stays fixed, so the drift adds up and counts again
s, stop = run([(2.0, 6.0 * 0.99 ** i) for i in range(60)])
check('slow 1% gains: accumulated drift still counts as improvement', s.wait < 5)

# 4. crash rate falls 0.3 pp per validation, then plateaus from 2.4M: stop 5 validations after the last improvement
seq = [(max(0.5, 5.0 - 0.3 * i), 6.0) if i <= 14 else (0.8, 6.0) for i in range(30)]
s, stop = run(seq)
check('plateau after 2.4M: stops 5 validations after the best', stop == s.best[0] + 5 * K)

# 5. lower error but MORE crashes is not an improvement
s, stop = run([(1.0, 8.0)] * 3 + [(1.4, 4.0)] * 20)
check('more crashes with less error: no improvement', s.best[0] == 1_200_000)

# 6. one lucky validation does not count (smoothed over 3)
s, stop = run([(2.0, 6.0)] * 6 + [(0.0, 6.0)] + [(2.0, 6.0)] * 20)
check('single lucky validation: smoothed gain 0.67 pp counts once', s.best[0] == 1_600_000)
s, stop = run([(2.0, 6.0)] * 6 + [(1.0, 6.0)] + [(2.0, 6.0)] * 20)
check('single 1 pp blip: smoothed 0.33 pp is below 0.5, ignored', s.best[0] == 1_200_000)
log.info('all checks passed')
