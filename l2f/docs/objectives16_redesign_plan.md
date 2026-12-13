# Redesigning the 16-objective reward (plan, 2026-12-06)

Status: proposal, nothing implemented. Written after the 2026-12-06 flight day
(`l2f/docs/results/flights_2026-12-06/`).

## Why

The current 16 objectives are the 9 active terms plus:

- 4 exact splits of existing terms (`L2F_SPLIT_PARTS=1`): height out of position, vertical
  velocity out of velocity, the yaw part of angular acceleration, the yaw part of orientation.
  The reward is unchanged by them; they only add critics and gradients for the aggregator.
- 3 new penalties at about 2% of the cost each: angular velocity (`L2F_W_ANG_VEL=0.03`), linear
  acceleration (`L2F_W_LIN_ACC=0.01`), motor headroom (`L2F_W_HEADROOM=20`).

What the flights showed:

- The 16-objective policies never tracked better than the 9-objective ones.
- OS-NMF16 was the steadiest policy on the most extreme tasks (lissa32, spiro, fast circle)
  and recovered from yaw offsets without overshoot. This is what the angular velocity and
  linear acceleration penalties ask for, so the 3 new penalties had an effect.
- The headroom penalty did not transfer: on hardware the 16-objective policies cut motors to
  near zero 4-9% of the time, the opposite of what it asks for (smooth in simulation).
- Likely, but not yet tested: the 4 splits add gradient noise without information. The
  splits and the new penalties were always switched on together.

## Proposal: replace the 4 splits with 4 objectives aimed at the observed failures

| # | Objective | Flight problem | Cost | Effort |
|---|---|---|---|---|
| 1 | Anti-rocking | Rocking that grows was behind most crashes on 12-06 (DualProj x3, CAGrad, PCGrad, variant E, UPGrad spiro, Sum16 lissa32) | Squared high-frequency tilt: tilt minus its low-pass value (the wobble metric) | Medium: needs a low-pass tilt in the state |
| 2 | Height bias | Policies fly 5-15 cm low for the whole flight (UPGrad, PCGrad, the 16-objective policies) | Squared low-pass height error (about 1 s), separate from the instantaneous position cost | Medium: needs a low-pass height error in the state |
| 3 | Motor chatter | Motor twitching and motors near zero (Aligned-MTL, UPGrad, DualProj, PCGrad, all 16-objective policies) | Squared second difference of the action, a_t - 2a_{t-1} + a_{t-2} | Low: exists as `zigzag` in `squared.h`, weight 0 now |
| 4 | Overshoot | Waypoint overshoot 17-27 cm; overshoot at height peaks | For a static target, max(0, e . v) with e = position error, v = velocity: moving away from the target after passing it | Low: a few lines in `squared.h` |

Start weights: about 2% of the per-step cost each, like the current new penalties.

## Not fixable with an objective (pair these with the new objectives)

- Lag behind the target at speed: the largest sim-to-real gap on 12-06 (about +1 cm error at
  1.5x, +3-6 cm at 2.5x, +9-13 cm at 3x; overshoot 20-30 cm real vs 3-7 cm in simulation).
  The velocity cost already uses velocity relative to the target velocity. The cause is a
  slower real response and no knowledge of the target's next position. Fixes: randomize the
  response delay more widely in training; give the actor a short target look-ahead.
- Lighthouse dropouts and position snaps (20-50 cm) tipped several crashes over. Fix: inject
  position noise and occasional jumps in training.

## Test plan (simulation first)

1. Confirm the splits hypothesis: 9 objectives; 9 + 3 penalties (12, no splits);
   9 + 4 splits (13, no penalties); the current 16. If 12 matches or beats 16, the splits are noise.
2. New 16: 9 + 3 penalties + the 4 objectives above.
3. Aggregators: OS-NMF-PGA rank 4 and sum, split critics, 8 seeds, same recipe as
   `l2f/sim/ablation_agg16_split.txt`.
4. Score on the 12-06 failures, not only tracking error: crash rate at the limit (spiro 1.75x,
   lissa32 and helix at 3x), wobble, height bias, motor jitter, waypoint overshoot; and the
   throw test (`l2f/sim/throw_test.py`).
5. Fly only the arms that beat the 9-objective policies in simulation on these scores.

## Implemented 2026-12-07: second 16-objective set and a 20-objective set

User decision: choose the new terms from failure modes seen across the aggregators in the 12-06 flights (lag at
speed, overshoot at waypoints, attitude rocking), and train every compared method on the same set and weights (fair
comparison). The weights were scaled with a reference policy (the flown OS-NMF9 actor) to measure each term's typical
size; this fixes only the scale of each term, not which method it favours.

| Set | Objectives |
|---|---|
| Base (12) | the 9 active terms + angular velocity 0.03, linear acceleration 0.01, motor headroom 20 (the 4 splits dropped) |
| 16 = base + 4 | along-track lag, acceleration matching, overshoot, rocking |
| 20 = 16 + 4 | motor chatter (zig-zag), power above hover, height bias, yaw bias |

Definitions (`squared.h` `objective_terms`; e = position error, v = velocity, t = unit target velocity):

| Term | Cost | Active on | Weight |
|---|---|---|---|
| lag | (e . t)^2 | moving targets | 18 |
| acc_match | \|a - a_target\|^2, a from the velocity change per step | moving targets | 0.02 |
| overshoot | max(0, e . v) | static targets | 23 |
| rocking | \|b - b_lp\|^2, b = world x/y of the body z axis, b_lp its 0.25 s low-pass | always | 3 |
| zigzag | \|a_t - 2 a_t-1 + a_t-2\|^2 (existing) | always | 0.11 |
| power | rotor power above hover (existing) | always | 0.48 |
| height_bias | z_lp^2, 1 s low-pass of the height error clipped to +-0.2 m | always | 27 |
| yaw_bias | yaw_lp^2, 1 s low-pass of sin(yaw) | always | 0.6 |

Weights: 2 % of the mean per-step cost each (0.515), measured by rolling the flown OS-NMF9 actor
(obj9_osnmfpga_r4_s75) through the training episode mix at full curriculum (64 envs, 3000 steps, no crashes).

Code: low-pass filters in the state (`StateBase::tilt_lp`, `z_lp`, `yaw_lp`, updated in post-integration);
critic input +4 with `-DL2F_REWARD_FILTERS` (actor input unchanged, 25, so the firmware is unchanged); reward
parts 21-26 in `sim_binding.cpp` (weights `L2F_W_LAG`, `L2F_W_ACC_MATCH`, `L2F_W_OVERSHOOT`, `L2F_W_ROCKING`,
`L2F_W_HEIGHT_BIAS`, `L2F_W_YAW_BIAS`, and `L2F_W_ZIGZAG`); new parts optional in `train.py` (older recipes
unchanged). Build `l2f/out/builds/py/E_nb200_obj20` (E_nb200 flags + `-DL2F_ZIGZAG_WEIGHT=0 -DL2F_REWARD_FILTERS`).

Studies (methods: OS-NMF-PGA rank 4, sum, Aligned-MTL, UPGrad with 16-wide split critics, and variant E; seeds 70-77):
- `l2f/sim/ablation_obj16b.txt` on the Mac (--jobs 8), out `l2f/out/runs/ablation_obj16b_20261207`
- `l2f/sim/ablation_obj20.txt` on the workstation (--jobs 40), out `l2f/out/runs/ablation_obj20_20261207`

Not done from the test plan above: the splits check (12 vs 13 vs 16 objectives) and delay / Lighthouse-jump
training changes.

Higher-rank test (user, 2026-12-07): OS-NMF-PGA at rank 6 on the 16-objective set (`l2f/sim/ablation_obj16b_r6.txt`)
and rank 8 on the 20-objective set (`l2f/sim/ablation_obj20_r8.txt`), seeds 70-77, both on the workstation (out
`l2f/out/runs/ablation_obj16b_r6_20261207`, `..._obj20_r8_20261207`). The main comparison stays rank 4 (all methods
untuned); the higher rank is reported as a separate test, since it is extra tuning for OS-NMF-PGA only.

Other aggregators (user, 2026-12-07 13:08): PCGrad, CAGrad, DualProj and SVD-PGA rank 4 on both new sets, same recipe
and build, seeds 70-77, all 64 runs on the workstation (`l2f/sim/ablation_obj16b_more.txt`, `ablation_obj20_more.txt`;
out `l2f/out/runs/ablation_obj16b_more_20261207`, `..._obj20_more_20261207`).

Results of the first studies (simopts 12 ms, all seeds, checkpoints 1.2M-2M; circle error / crash rate):
OS-NMF-PGA r4 16: 5.6 cm / 9.8 % (s70 55 %, others 1-8 %), 20: 5.6 / 1.4 %; sum 6.8 / 2.8, 6.0 / 1.8; Aligned-MTL
12.6 / 31, 11.8 / 25; UPGrad 8.6 / 20, 12.6 / 31; variant E 6.0 / 1.8, 6.0 / 1.2; OS-NMF r6 (16) 6.8 / 3.2, r8 (20)
7.3 / 10.2 (s70 42 %). 9 objectives for reference: OS-NMF 4.5 / 2.4, sum 5.0 / 1.5, Aligned-MTL 5.5 / 2.9, UPGrad
6.3 / 3.7, variant E 4.8 / 7.0.
