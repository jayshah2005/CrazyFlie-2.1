# Flight day 2026-12-06: harder tasks, OS-NMF-PGA with 9 vs 16 objectives

Drone A (Crazyflie 2.1 Brushless, EA), Lighthouse V2. Policies: OS-NMF-PGA rank 4 with separate 16-wide
critics, 9 objectives (seed 75, trained on the Mac) and 16 objectives (seed 74, trained on the Dell),
final checkpoint (2M steps). Seeds chosen in simulation before flying by one rule for every arm
(`seed_selection.txt`). Every flight: `flights.csv` (40 rows, logs in `logs/`); task settings:
`harder_tasks_checklist.md`; trajectory plots: `plots/`.

Metrics: pattern error = mean distance to the moving target during the pattern (cm); wobble = pattern
tilt minus its 0.5 s moving average, rms (deg), i.e. rocking rather than deliberate lean. No stability
grade is given for this day (user decision: set one after all aggregators have flown these tasks).
One seed per objective count and one flight per task.

## 1. 16-objective policies jitter on hardware

Both 16-objective OS-NMF seeds flown (s74, Dell-trained; s73, Mac-trained) show the same motor behaviour
on every flight, in hover too: motor command spread about 24% (9-objective and earlier 4-group policies:
5-8%), single motors cut to near zero 4-9% of the time (others: 0%), jitter 0.22-0.25 (others 0.04-0.08),
and a constant height offset of -4 to -8 cm. In simulation the same checkpoints are as smooth as the
4-group policy (motor change per step 0.058 vs 0.062). The Mac-trained s73 rules out the training machine.
The cause within the 16-objective setup is open.

## 2. Harder tasks, OS-NMF 9 vs 16 objectives

| Task | Error 9-obj | Error 16-obj | Wobble 9 / 16 | Max tilt 9 / 16 |
|---|---|---|---|---|
| vcircle, size 1.5, 1.5x | **7.8** | 11.0 | 1.3 / 2.1 | 9.5 / 10.0 |
| dhelix, size 1.5, 1.5x | **9.7** | 11.9 | 2.7 / 2.8 | 17.8 / 18.7 |
| vsine, size 1.5, 1.5x | **10.5** | 13.9 | 3.7 / 3.2 | 30.6 / 27.0 |
| circle, size 1.5, 2.5x, 2 laps | **20.6** | 23.1 | 4.3 / 3.2 | 29.4 / 20.2 |
| lissa32, size 1.5, 2.5x, 2 laps | **18.4** | 21.7 | 5.6 / 3.4 | 45.1 / 28.4 |
| spiro, 1.75x | 15.3 | 15.8 | 9.5 / 6.5 | 58.9 / 31.3 |
| 3D figure-eight, size 1.5, 2.5x, 2 laps | **14.9** | 20.5 | 3.4 / 4.1 | 27.9 / 23.6 |
| helix, size 1.5, 3x, 2 laps | **21.5** | 29.5 | 3.8 / 4.9 | 29.6 / 29.8 |
| waypoints (5 legs, 0.45-0.89 m, 3.5 s each) | **5/5** legs within 10 cm | 3/5 | | 23.2 / 22.4 |

Yaw-offset start (drone placed rotated on the floor; never in training: mission take-off episodes start
at yaw 0, near-hover episodes within +-10 deg), then the fast circle:

| Start | 9-obj: back within 15 deg / take-off tilt max / circle | 16-obj: back within 15 deg / take-off tilt max / circle |
|---|---|---|
| -90 deg | 0.62 s, **72 deg** (yaw overshoot to +47 deg, 0.43 m slide at 0.16 m height) / 18.8 cm | 1.36 s, 40 deg, no overshoot / 24.5 cm |
| +90 deg | 1.06 s, 44 deg / 18.6 cm | 1.26 s, 25 deg / 22.7 cm |
| -134 deg | not flown | **crash** in the first 0.8 s of take-off |
| +178 deg | not flown | **crash** in the first 0.8 s of take-off |

## 3. Findings

- Tracking: the 9-objective policy was more accurate on every task (2-8 cm lower error, or more
  waypoints reached).
- Steadiness: the 16-objective policy was calmer on the most extreme tasks (lissa32 and circle at 2.5x,
  spiro at 1.75x, vsine) and recovered from a rotated start much more gently, with no yaw overshoot; the
  9-objective policy overshot and came close to the floor at 72 deg tilt. Consistent with simulation,
  where only OS-NMF16 crashes less at the limit (spiro 1.75x: 2% vs 7-11%).
- Generalisation: both recover from +-90 deg yaw offsets without training on them; the 16-objective
  policy fails at 135 and 180 deg.
- Sim-to-real gap grows with speed for both policies (about +1 cm at 1.5x, +3-6 cm at 2.5x, +9-13 cm at
  3x) and shows as lag behind the target and overshoot at height peaks and waypoints (20-30 cm vs 3-7 cm
  in simulation). This points to more response delay on the real drone than in training.

## 4. Caveats

- One seed per objective count, one flight per task.
- Lighthouse reception varied between flights (both stations 34-91% of the pattern; several position
  jumps of 20-38 cm on the 16-objective random-path flights). Some differences may come from positioning.
- Task settings were chosen during the day (sizes and speeds raised after the first flights); the
  random-path tests (rand3d seeds 7/11/23, isine seeds 7/21; 16-objective only) were dropped from the
  comparison and are kept in `flights.csv` for reference.
- Seed rule: first applied with the last 3 checkpoints (picked a seed with 30% training crashes), then
  corrected to the 11-30 rule plus a training-stability filter before any flight.
