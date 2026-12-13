# Plan: the 11 hard tasks for every aggregator (9 and 16 objectives) and variant E

User decision 2026-12-06: fly both objective counts and include variant E. OS-NMF-PGA (both counts) is
done (`summary.md`). Remaining: 16 policies, 11 tasks each (about 170 flights; more than one day).
Task settings: `harder_tasks_checklist.md` (tasks 1-10 and 18; same `--height` per task for every policy).

## Policies (seed chosen in sim before flying, `seed_selection.txt`)

| Order | Policy label (`--policy`) | Firmware (`~/l2f_firmware/firmware-cf21bl-2026.08-l2f-<...>-mac.zip`) |
|---|---|---|
| 1 | `E_spl_td3_ctanh_s77` (variant E, 9-obj study) | `E_spl_td3_ctanh_s77_2000k` |
| 2 | `obj9_sum_s76` | `obj9_sum_s76_2000k` |
| 3 | `obj9_svdpga_r4_s75` | `obj9_svdpga_r4_s75_2000k` |
| 4 | `obj9_alignedmtl_s77` | `obj9_alignedmtl_s77_2000k` |
| 5 | `obj9_upgrad_s77` | `obj9_upgrad_s77_2000k` |
| 6 | `obj9_dualproj_s71` | `obj9_dualproj_s71_2000k` |
| 7 | `obj9_pcgrad_s73` | `obj9_pcgrad_s73_2000k` |
| 8 | `obj9_cagrad_s73` | `obj9_cagrad_s73_2000k` |
| 9 | `obj16_E_td3_ctanh_s75` (variant E, 16-obj reward) | `obj16_E_td3_ctanh_s75_2000k` |
| 10 | `obj16_sum_s76` | `obj16_sum_s76_2000k` |
| 11 | `obj16_svdpga_r4_s76` | `obj16_svdpga_r4_s76_2000k` |
| 12 | `obj16_alignedmtl_s77` | `obj16_alignedmtl_s77_2000k` |
| 13 | `obj16_upgrad_s74` | `obj16_upgrad_s74_2000k` |
| 14 | `obj16_dualproj_s77` | `obj16_dualproj_s77_2000k` |
| 15 | `obj16_pcgrad_s74` | `obj16_pcgrad_s74_2000k` |
| 16 | `obj16_cagrad_s72` | `obj16_cagrad_s72_2000k` |

Flash: `python tools/flash_cold.py ~/l2f_firmware/firmware-cf21bl-2026.08-l2f-<name>-mac.zip --wait 60`,
then check the first flight's hover motor spread (about 5% for 9-objective policies) before going on.

## Sim screen (crash %, flown seed, the task settings; 3 checkpoints x 50 episodes)

| | vcircle | dhelix | vsine | circle | lissa32 | eight3d | helix | spiro 1.75x |
|---|---|---|---|---|---|---|---|---|
| E9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 |
| Sum9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| SVD9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **61** |
| AMTL9 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| UPG9 | 1 | 2 | 2 | 2 | 1 | 2 | 2 | 14 |
| DP9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **24** |
| PCG9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **21** |
| CAG9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **27** |
| E16 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 15 |
| Sum16 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | **36** |
| SVD16 | 1 | 3 | 0 | 1 | 2 | 1 | 1 | **32** |
| AMTL16 | 0 | 0 | 0 | 1 | 3 | 2 | 0 | 6 |
| UPG16 | 0 | 1 | 1 | 1 | 3 | 3 | 1 | 3 |
| DP16 | 0 | 1 | 0 | 1 | 5 | 4 | 1 | 7 |
| PCG16 | 0 | 2 | 0 | 0 | 2 | 1 | 1 | 7 |
| CAG16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| (OS-NMF9, flown) | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 7 |
| (OS-NMF16, flown) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |

Yaw-offset starts and waypoints are not screened (no sim test of a rotated floor start; waypoint jumps
match the study's wp08L test).

## Rules for the remaining flights

- Spiro 1.75x: skip where sim crashes exceed 15% (SVD9, DP9, PCG9, CAG9, E9, Sum16, SVD16); mark
  "skipped (sim)" in the checklist. E16 (15%) and UPG9 (14%) fly it last for their policy.
- Yaw-offset starts: +-90 deg only; Ctrl-C if the take-off tilts hard near the floor (the 9-objective
  OS-NMF reached 72 deg at 0.16 m at -90 deg).
- Same task order for every policy: vcircle, dhelix, vsine, circle, lissa32, eight3d, helix, waypoints,
  yaw -90, yaw +90, spiro (if not skipped).

## Progress

- Variant E (9-obj study, s77), 2026-12-06: vcircle 8.4 cm, dhelix 8.0, vsine 9.0, fast circle 22.1 (wobble
  10.0, tilt max 51), fast lissa32 CRASH (rocking grew until it flipped; sim 0%), waypoints 4/5 legs.
  Skipped after the crash (user: "one more", then stop): 3D figure-eight, helix 3x, yaw -90/+90, spiro.
  Flown later but EXCLUDED (user: manual PID assistance): yaw +87 deg (15:23) and helix 3x (15:24).
  Variant E's result stands as above: fast lissa32 crash; eight3d, helix, yaw and spiro not flown.
- Sum 9-obj (s76), 2026-12-06: all 11 tasks flown, no crash. vcircle 8.0, dhelix 8.4, vsine 12.8 (wobble 6.0),
  fast circle 14.6 (best), lissa32 15.9 (best), eight3d 14.9 (tie), helix 20.5 (best valid), waypoints 5/5,
  yaw -96: tilt 30 / circle 16.7, yaw +86: tilt 21 / circle 17.6, spiro 1.75x 14.1 (wobble 9.5, tilt 50).
- SVD-PGA 9-obj (s75), 2026-12-06: oscillates on hardware, in hover too (hover tilt rms 14-20 deg, about
  0.8 s period). vcircle 9.5 (wobble 7.5), dhelix 11.2 (wobble 8.2, tilt max 62, 35 jumps), fast circle 15.3
  (wobble 7.8, tilt max 40, no crash). Stopped after one fast task (user); lissa32, eight3d, helix,
  waypoints, yaw -90/+90 not flown; spiro skipped (sim 61%).
- Aligned-MTL 9-obj (s77), 2026-12-06: all 11 tasks flown. Motors twitch like the 16-objective policies
  (hover motor sd 15-24%, near zero up to 4.5%, jitter 0.15-0.23, height -5 to -7 cm; firmware confirmed).
  vcircle 9.6 (wobble 1.4), dhelix 9.5, vsine 11.1, fast circle 17.4, lissa32 18.1 (user: looked much worse
  than OS-NMF9 by eye; logged tilt similar), eight3d 16.8 (wobble 6.9, tilt max 48.8, roughest), helix 3x
  20.7 (valid re-fly after a new Lighthouse deck; the two helix flights before had no Lighthouse at all,
  the second CRASHED on the return: growing rocking, then flip; invalid), waypoints 4/5 (peak 2.0 m/s),
  yaw +88: 1.10 s / tilt 18 / circle 17.5, yaw -90: 1.26 s / tilt 26.5 / circle 18.7 (gentlest yaw
  recoveries), spiro 1.75x 13.7 (best; wobble 7.5, tilt max 42). Hardest tilt is usually on the return
  to centre after fast tasks.
- OS-NMF9 lissa32 repeated 16:20 (user check): 17.3 cm, tilt and wobble as the 12:20 flight, motors smooth.
- UPGrad 9-obj (s77), 2026-12-06: all 11 tasks flown. Strongest motor twitching of the day (motor sd
  29-33%, a motor near zero 10-15% of the time, jitter 0.29-0.32) and flies 7-9 cm low throughout.
  Least accurate on the slow tasks (vcircle 12.8, dhelix 14.2, vsine 18.2) but calm; fast circle 21.9
  and lissa32 20.2 steady (lowest return tilts); eight3d 18.1 (return disturbed by Lighthouse snaps);
  helix 24.3 rockiest (wobble 7.3); waypoints 4/5; yaw -90 FAILED twice (17:20 Ctrl-C at ~90 deg tilt
  near the floor; 17:22 crash, flipped); yaw +87 fine (1.28 s, tilt 33.8, circle 22.1); spiro 1.75x
  CRASH (rocking grew, flipped at ~3 s; sim 14%).
- DualProj 9-obj (s71), 2026-12-06: vcircle 10.3 (calm, wobble 2.1), dhelix 14.7 (rocked throughout, wobble
  6.4, kept rocking after the pattern), vsine CRASH (rocking grew, flipped; motors kept running upside down,
  no auto cut-off in rl_trigger), fast circle CRASH (user Ctrl-C on the return, about to crash; pattern 19.6),
  lissa32 CRASH on the return (pattern 20.7; rocking then a Lighthouse dropout and ~50 cm snap). Rest skipped
  (user, after 3 crashes in a row): eight3d, helix, waypoints, yaw -90/+90 not flown; spiro skipped (sim 24%).
  Motors twitch (sd 21-23%, near zero 3-5%). Sim predicted 0% crashes on all these tasks.
- PCGrad 9-obj (s73), 2026-12-06: 9 of 10 non-spiro tasks completed, 1 crash. Motors twitch like UPGrad (sd
  28-32%, a motor near zero 9-14%), flies 7-11 cm low, heading drifts +10..+18 deg. vcircle 11.5, dhelix 14.3,
  vsine 18.7 (rockiest on this task, wobble 8.8), fast circle 24.4 (wobble 6.1), lissa32 22.3 (rough landing),
  eight3d CRASH (rocking + a ~40 cm Lighthouse position snap, flipped ~3 s in), helix 3x 24.0 (calmest helix of
  the day: wobble 3.2, tilt max 27.7), waypoints 4/5 (peak 2.18 m/s), yaw -93: 0.98 s / tilt 36.6 / circle
  20.9, yaw +88: 1.26 s / tilt 38.4 / circle 22.2. Spiro skipped (sim 21%). Least accurate policy overall.
- CAGrad 9-obj (s73), 2026-12-06: rocked from the first flight, hover included (like SVD9). vcircle 10.0
  (wobble 9.1, hover tilt rms 13), dhelix 11.9 (wobble 7.4), vsine CRASH (rocking grew, hit the floor; good
  Lighthouse; sim 0%). Rest skipped (user): fast circle, lissa32, eight3d, helix, waypoints, yaw -90/+90;
  spiro skipped (sim 27%). Motors sd 16-21%, near zero ~3%; holds height.
- 9-objective set complete 2026-12-06 ~18:30. 16-objective set (8 policies) not yet flown.

## Decisions 2026-12-06 evening

- ~21:20 (user): all metrics weighted equally when picking the overall winner (MOO: the winner handles
  all objectives). Same rule for every policy.
- ~21:55 (user): yaw-offset starts (+-90 deg) DROPPED from all comparisons and from future rounds. The
  flights stay in flights.csv, marked "DROPPED TASK". 9 tasks remain: vcircle, dhelix, vsine, fast circle,
  lissa32, eight3d, helix 3x, waypoints, spiro 1.75x.
- Round 2 (and round 3 for OS-NMF9) of the same tasks: labels R2-/R3- in flights.csv.
- ~22:05 (user): spiro 1.75x DROPPED from all comparisons (too small and short: 0.78 m wide, ~6 s per lap, at
  0.75 m). 8 tasks remain. A larger spiro (h1.0, size 1.5, 2 laps) could be a new task later, screened in sim
  first and flown for every policy.

## Round 2 progress (23:35)

- Complete, 8/8, no crashes: OS-NMF9, Sum9, Aligned-MTL9, UPGrad9, PCGrad9 (PCGrad completed the eight3d it crashed on in round 1).
- CAGrad9: stopped after 5 tasks, 3 crashes (vcircle, fast circle, lissa32); dhelix and vsine completed but very rocky in the hover and landing.
- DualProj9: stopped by the user after 4 tasks, 3 crashes (vcircle, vsine, fast circle); dhelix completed (least accurate dhelix, 15.7 cm).
- Crashes: mostly growing rocking that starts with both Lighthouse stations visible; Lighthouse losses and position jumps tipped some over (CAGrad fast circle, DualProj vsine).
- SVD-PGA9: all 8 tasks, 3 crashes (vsine, lissa32 after the pattern, waypoints last leg); best fast circle of the day (13.5 cm), but the rockiest policy on dhelix, eight3d and helix (wobble 8.7-10.8); smoothest motors and holds height; yaw offset about +20 deg.
- Variant E: all 8 tasks (00:00-00:17 on 12-07), 3 crashes (dhelix, vsine, waypoints leg 2); completed fast circle 20.9, lissa32 20.3 (crashed in r1), eight3d 17.4, helix 23.2, vcircle 10.8; rocks more than the top five (wobble 5.1-7.3); Lighthouse one station in most hovers during its flights.
- Round 2 total: 12 crashes in 65 flights, all from SVD-PGA9, CAGrad9, DualProj9 and variant E (3 each).

## Round 3 (12-07 00:21-01:10)

- Flown: Aligned-MTL9, UPGrad9, PCGrad9 (8 tasks each, all completed, no crashes, no re-flies). OS-NMF9 and Sum9 flew round 3 on 12-06.
- Skipped by the user: SVD-PGA9, variant E, CAGrad9, DualProj9 (3 crashes each in round 2).
- Lighthouse weaker than in rounds 1-2 (both stations 24-88% of the pattern, often one station in the hover).
