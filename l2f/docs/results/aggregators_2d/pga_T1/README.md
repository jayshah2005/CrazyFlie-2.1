# PGA with T = 1 on the 2-D toy cases (PI question, 2026-12-08)

Question: with a single basis vector (T = 1), does PGA line up with the larger gradient or pick a direction in between?
Run: `python tools/aggregator_2d.py --methods SVD-PGA OS-NMF-PGA --pga-rank 1 --out l2f/docs/results/aggregators_2d/pga_T1`
(`--pga-rank` added 2026-12-08; default stays 2). Output vector d has unit length; c = weights with d = c1 g1 + c2 g2.

| Case | Method | T = 1: d (angle to g1 / g2), c | T = 2 (earlier plots): d (angle to g1 / g2) |
|---|---|---|---|
| 1: g1 = [6, 0], g2 = [-2, 1] (conflict, 153 deg) | SVD-PGA | [0.999, -0.051] (2.9 / 156.4 deg), c = [0.149, -0.051] | [0.525, 0.474] (42.1 / 111.4 deg) |
| | OS-NMF-PGA | [1.000, 0.000] (0.0 / 153.4 deg), c = [0.167, 0.000] | [0.469, 0.529] (48.5 / 105.0 deg) |
| 2: g1 = [0, 6], g2 = [1, 2] (aligned, 27 deg) | SVD-PGA | [0.051, 0.999] (2.9 / 23.6 deg), c = [0.149, 0.051] | [0.525, 0.474] (47.9 / 21.4 deg) |
| | OS-NMF-PGA | same as SVD-PGA | [0.500, 0.500] (45.0 / 18.4 deg) |

Result: at T = 1 the single basis vector lies almost on the larger gradient g1 (within 3 deg), not in between. In the
conflicting case OS-NMF-PGA (non-negative weights) puts weight 0 on g2 and returns exactly g1; SVD-PGA tilts 2.9 deg
away from g2 (negative weight on g2). In the aligned case both tilt 2.9 deg toward g2. With T = 2 (full rank in 2-D) both
methods give a direction in between the two gradients. Plots: aggregators_2d_case1*.png, aggregators_2d_case2*.png here.
