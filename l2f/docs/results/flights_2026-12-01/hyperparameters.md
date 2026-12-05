# Hyperparameters of the 2026-12-01 flight study

Sources: each flown policy's `l2f/policies/2026-11-30_*/run.txt`, `l2f/learning_to_fly/ablation_agg16_20261130/study.txt`,
`l2f/py/td3.py`, `l2f/py/networks.py`, `l2f/py/moo.py`, rl_trigger.py.

## Policies flown
| Method | Seed | Checkpoint | Critic |
|---|---|---|---|
| OS-NMF-PGA | 74 | 2,000,000 steps | 4 separate critics (one per reward group), 16 wide |
| Sum | 76 | 2,000,000 | same, gradients summed |
| SVD-PGA | 71 | 2,000,000 | same |
| Aligned-MTL | 72 | 2,000,000 | same |
| PCGrad | 75 | 2,000,000 | same |
| DualProj | 77 | 2,000,000 | same |
| CAGrad (c = 0.5) | 74 | 2,000,000 | same |
| UPGrad | 74 | 2,000,000 | same |
| Variant E (TD3 baseline) | 77 | 2,000,000 | single critic, 64 wide, tanh hidden activation |

Seed choice (fixed rule, applied before flying): lowest held-out pattern error at 1x speed in simulation among the 8 seeds
with at most 2% crashes in the pattern test (1x and 1.5x) and the standard circle test.
Aggregators: TorchJD fork (torchjd-pga) defaults. OS-NMF-PGA and SVD-PGA: rank None (all directions with eigenvalue
above 1e-10 x the largest, i.e. up to 4), OS-NMF max 30 iterations, tol 1e-9. UPGrad, DualProj, Aligned-MTL: preference
vector all ones.

## Training (TD3, same for all methods)
| Setting | Value |
|---|---|
| Steps | 2,000,000 (control step 10 ms) |
| Episode limit | 500 steps (5 s) |
| Batch | 256 |
| Discount (gamma) | 0.99 |
| Critic update | every 10 steps, after 15k steps |
| Actor update | every 20 steps, after 30k steps |
| Target smoothing (Polyak) | 0.995 |
| Exploration noise std | 0.1 (x0.9 every 100k from 500k) |
| Target policy noise | std 0.2, clip 0.5 (x0.9 every 100k from 500k) |
| Replay buffer | 700,000 |
| Optimiser | Adam, lr 1e-3, betas 0.9/0.999, eps 1e-8, weight decay 1e-4 (weights only) |
| Actor | 25 -> 64 -> 64 -> 4 motor commands, FAST_TANH on every layer |
| Critic (MOO arms) | 4 separate networks (31 + 4) -> 16 -> 16 -> 1, FAST_TANH hidden, linear output; twin critics (TD3) |
| Critic (variant E) | (31 + 4) -> 64 -> 64 -> 1, tanh hidden; twin critics |
| Observation normalisation | none |

**Actor inputs (25):** position error to the target (3), orientation as a rotation matrix (9), linear velocity (3), angular
velocity (3), measured rotor speeds (4), leaky integral of the position error (3; tau 5 s, clipped at 1).
The critic additionally gets privileged simulator state (31 inputs, asymmetric actor-critic).
Policy output: 4 motor commands; no action history (HISTORY = 0).

**Curriculum:** mission difficulty ramps up over the first 800k steps; every 100k steps the reward weights grow
(action x1.4 to max 1.0, position x1.2 to max 40, velocity x1.4 to max 1.0).

## Reward (4 objective groups for the MOO arms; one weighted sum for variant E)
| Group | Reward terms |
|---|---|
| Time | time-to-target term (weight 0.5) |
| Precision | position (Huber, quadratic within 0.2 m), linear velocity, progress |
| Efficiency | action size, action rate, zig-zag, angular acceleration, power / energy |
| Safety | survival (crash penalty 400), orientation, landing speed, speed limit (1.5 m/s) |

MOO arms: one critic per group, their actor gradients combined by the aggregator (`--moo parts --parts 4 --total 1`).

## Training episodes (what the policy saw)
Take-off 20%, landing 20%, horizontal circles 10%, straight lines 5%, target jumps up to 0.5 m 20%, random horizontal
cubic B-splines 15% (speed 0.2-1.0 m/s, acceleration 0.5-4 m/s^2), the rest hover/position holding.
None of the 11 flown trajectories, and no combined horizontal + vertical motion, were in training.

## Domain randomisation (simulation)
| Setting | Value |
|---|---|
| Randomisation scale | 0.3 (mass +-3%, inertia scaled likewise) |
| Motor gain | +-10% all motors, +-5% per motor |
| Motor offset / idle | 500 rpm / 2,500 rpm |
| Motor time constant | 45-90 ms |
| Control delay | 0-20 ms |
| Drag | up to 0.03 |
| Gain random walk | 0.03 |
| Position-estimate glitches | 0.3% of steps |
| Crash condition | angular rate > 34.9 rad/s (gyro clipped at 34.9) |
| Observation noise | on |

## Hardware and deployment
Crazyflie 2.1 Brushless (drone A), 41.3 g measured, Lighthouse V2 positioning (2 base stations at about 2.3 m,
geometry estimated with height samples), Kalman estimator. Firmware: Crazyflie 2026.08 with the learning-to-fly
controller, policy compiled in (HISTORY = 0, RPM_OBS = 1), policy runs on board at 100 Hz.
Brushless model used in training: thrust coefficient 3.86e-8 N/(rad/s)^2, motor lag 0.06 s, hover about 15,460 rpm.

## Flight protocol
Take-off 0.25 m/s, hover 2 s, move to the start 2 s, pattern, return, hover 1 s, landing 0.25 m/s, motors cut near the
floor. Flat patterns at 0.75 m, height-change patterns (helix, vertical circle, descending helix, vertical sine) at
1.0 m; size 1, speed 1x (peak 0.3-0.5 m/s), 1 lap (vertical circle and vertical sine 2). One flight per method and
pattern, full battery where possible. Telemetry: state 20 ms, motors/attitude 40 ms.

## Metrics
Pattern error: mean 3D distance to the moving target during the pattern. Whole-mission error: the same from take-off to
landing. Motor change per step: mean |change| of the motor command between samples. Stability grade (rule fixed during
the study, before the last four methods flew): clean = tilt rms < 6 deg and < 1% of the time above 20 deg; unstable =
tilt rms > 12 deg, > 10% above 20 deg, any tilt > 45 deg, or a crash; unsteady in between.
Errors are measured against the onboard (Lighthouse) estimate, not motion capture.
