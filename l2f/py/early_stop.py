"""Early stopping with patience for train.py --early-stop (learning-rate sweep, 2026-12-18).

RL has no validation loss, so a checkpoint is validated by flying it in the simulator (train.py runs the standard
mission test on it) and scored by its crash rate and its circle tracking error. The rule, fixed before the sweep:

  smoothing    each score is the mean of the last `smooth` validations (one validation is too noisy to decide on)
  improvement  against the best smoothed score so far: crash rate lower by at least `min_crash` (percentage
               points), or crash rate no higher and tracking error lower by at least `min_err` (a fraction, 0.02 =
               2 %). The first smoothed score is the first best.
  patience     stop once `patience` validations in a row brought no improvement, but not before `min_steps`
  best         the checkpoint that ends the best smoothed window; that is the run's result

The training cap is train.py --steps; this class only says when to stop earlier.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EarlyStopper:
    patience: int = 5
    min_steps: int = 2_000_000
    smooth: int = 3
    min_crash: float = 0.5   # percentage points
    min_err: float = 0.02    # relative
    history: list = field(default_factory=list)   # (step, crash %, error cm) per validation
    best: tuple | None = None                     # (step, smoothed crash %, smoothed error cm)
    wait: int = 0

    def update(self, step: int, crash_pct: float, err_cm: float) -> dict:
        """Add one validation; returns this validation's row (smoothed scores, improved, wait, stop)."""
        self.history.append((step, crash_pct, err_cm))
        window = self.history[-self.smooth:]
        row = {'step': step, 'crash_pct': crash_pct, 'err_cm': err_cm, 'crash_ma': None, 'err_ma': None,
               'improved': False, 'wait': self.wait, 'stop': False}
        if len(window) < self.smooth:
            return row   # not enough validations for a smoothed score yet: no decision
        c = sum(w[1] for w in window) / self.smooth
        e = sum(w[2] for w in window) / self.smooth
        row.update(crash_ma=c, err_ma=e)
        if self.best is None:
            improved = True
        else:
            _, bc, be = self.best
            improved = c <= bc - self.min_crash or (c <= bc and e <= be * (1 - self.min_err))
        if improved:
            self.best, self.wait = (step, c, e), 0
        else:
            self.wait += 1
        row.update(improved=improved, wait=self.wait,
                   stop=step >= self.min_steps and self.wait >= self.patience)
        return row
