# Harder tasks, 2026-12-06: OS-NMF 16 objectives (s74) vs 9 objectives (s75)

Drone A (EA). Every task uses `--mode mission --descent-rate 0.25 --slow-telemetry`; the `--policy` label
must match the flashed firmware (`obj16_osnmfpga_r4_s74` or `obj9_osnmfpga_r4_s75`). Results and notes per
flight: `flights.csv`. Error = pattern error (cm); wobble = tilt minus its 0.5 s moving average, rms (deg).

| # | Task | Settings | 16-obj | 9-obj |
|---|---|---|---|---|
| 1 | vcircle | `--height 0.85 --pattern vcircle --pattern-size 1.5 --pattern-speed 1.5` | done 11.0 cm, 2.1 | done 7.8 cm, 1.3 |
| 2 | dhelix | `--height 1.0 --pattern dhelix --pattern-size 1.5 --pattern-speed 1.5` | done 11.9 cm, 2.8 | done 9.7 cm, 2.7 |
| 3 | vsine | `--height 1.0 --pattern vsine --pattern-size 1.5 --pattern-speed 1.5` | done 13.9 cm, 3.2 | done 10.5 cm, 3.7 |
| 4 | fast circle | `--height 1.0 --pattern circle --pattern-size 1.5 --pattern-speed 2.5 --pattern-laps 2` | done 23.1 cm, 3.2 | done 20.6 cm, 4.3 |
| 5 | fast lissa32 | `--height 1.0 --pattern lissa32 --pattern-size 1.5 --pattern-speed 2.5 --pattern-laps 2` | done 21.7 cm, 3.4 | done 18.4 cm, 5.6 |
| 6 | spiro 1.75x | `--height 0.75 --pattern spiro --pattern-speed 1.75` | done 15.8 cm, 6.5 | done 15.3 cm, 9.5 |
| 7 | waypoints | `--height 0.8 --waypoints "0.7,0,0.1;0.1,0.5,0;-0.5,0,-0.1;0.1,-0.4,0.05;0,0,0" --dwell 3.5` | done 3/5 legs within 10 cm | done 5/5 legs within 10 cm |
| 8 | yaw-offset start -90 deg, then fast circle | task 4 settings plus `--max-yaw-deg 190`, drone turned 90 deg clockwise (seen from above) | done (-92): 24.5 cm, recovered in 1.36 s | done (-91): 18.8 cm; violent takeoff, tilt 72, yaw overshoot to +47 |
| 9 | yaw-offset start +90 deg, then fast circle | as 8, drone turned 90 deg counterclockwise | done (+89): 22.7 cm, recovered in 1.26 s | done (+86): 18.6 cm; takeoff tilt 44, 1.06 s |
| 10 | 3D figure-eight | `--height 1.0 --pattern eight3d --pattern-size 1.5 --pattern-speed 2.5 --pattern-laps 2` | done 20.5 cm, 4.1 | done 14.9 cm, 3.4 |
| 11 | random 3D curve, seed 7 | `--height 1.0 --pattern rand3d --pattern-seed 7 --pattern-size 1.5 --pattern-speed 2.5 --pattern-laps 2` | done 19.4 cm, 5.2 | dropped |
| 12 | random 3D curve, seed 11 | as 11 with `--pattern-seed 11` | done 18.4 cm, 6.2 | dropped |
| 13 | random 3D curve, seed 23 | as 11 with `--pattern-seed 23` | done 21.0 cm, 4.5 | dropped |
| 14 | random isine, seed 7 | `--height 0.75 --pattern isine --pattern-seed 7 --pattern-speed 2 --pattern-laps 3` | flown 20.6 cm, 6.4 (then dropped) | dropped |
| 15 | random isine, seed 21 | as 14 with `--pattern-seed 21` | dropped | dropped |
| 16 | random isine, seed 42 | as 14 with `--pattern-seed 42` | dropped | dropped |
| 18 | helix 3x | `--height 1.0 --pattern helix --pattern-size 1.5 --pattern-speed 3 --pattern-laps 2` | done 29.5 cm, 4.9 | done 21.5 cm, 3.8 |

Dropped (user, 2026-12-06): off-centre coin and spiro 2x; then the random-path tests (rand3d seeds 7/11/23 and
random isines, after isine seed 7 at 14:30). The 16-objective flights of those stay in flights.csv for reference.

Not repeated on the 9-objective policy: yaw-offset starts of 135 and 180 deg (the 16-objective policy
crashed at -134 and +178 deg; flights 13:23 and 13:14).

Other 16-objective flights today (not part of the comparison): control circle 11:27, vcircle size 1.5 at
1x 11:32, vcircle size 1 11:38, Mac-trained s73 diagnostic circle 11:54, mis-set waypoints 13:01 (excluded).
The 9-objective policy also flew a control circle (11:49) and a size-1 circle at 2x (12:11, replaced by task 4).
