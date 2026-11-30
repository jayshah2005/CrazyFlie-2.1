<!-- group: Start | reviewed: 2026-11-29 -->
# Overview

The project replaces the drone's flight controller with a neural network. Normally a Crazyflie
flies with a cascade of PID controllers: position to attitude to body rates to motor commands.
Here one small network maps what the drone knows about itself straight to the four motor speeds,
and it flies the whole mission: it takes off from the floor, hovers, flies a circle, comes back
and lands. Nothing else runs in the loop.

The network is trained with **TD3**, an off-policy actor-critic algorithm (it learns from stored
past flights, with a critic network that scores actions and an actor network that flies;
[RL foundations](02-rl-foundations.md)), in a simulator of this exact drone, then compiled into the drone's firmware and run onboard at 100 Hz. The approach
follows *Learning to Fly in Seconds* (Eschmann, Albani and Loianno, RA-L 2024,
[arXiv 2311.13081](https://arxiv.org/abs/2311.13081)); most of the work here is about making it
work on the heavier, brushless Crazyflie 2.1 Brushless with its real sensors, and then about
**multi-objective training**: learning to trade precision, speed, smoothness and safety without
hand-tuning every reward weight.

## The approach in one picture

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        A["System identification<br/>(stock-PID flights)"] --> B["Simulator of this drone<br/>(C++, 100 Hz)"] --> C["TD3 training<br/>(PyTorch, 2M steps)"]
    end
    subgraph R2[" "]
        direction LR
        D["Checkpoint tests<br/>(simulated missions)"] --> E["Firmware build<br/>(network compiled in)"] --> F["Real flight<br/>(rl_trigger.py); logs and surveys<br/>improve the simulator"]
    end
    R1 --> R2
```

1. **Measure the drone** (mass, motor lag, thrust per rotor speed, sensor noise) and put the
   numbers in the simulator ([Simulator](04-simulator.md)). This is **system identification**:
   fitting a model's parameters to logs of real flights, here flown with the stock PID controller.
2. **Train in simulation** with randomized physics, delays and noise, so the policy works on a
   drone that is never exactly the simulated one ([TD3](07-td3.md), [Reward](06-reward.md)).
3. **Test every late checkpoint** (a copy of the actor saved every 100k training steps) in
   simulated missions and pick one: TD3's quality swings
   between checkpoints, so the last one is never trusted blindly.
4. **Compile the chosen network into the firmware** and fly it, supervised by a script on the
   laptop ([Firmware and flights](11-flight.md)).
5. **Compare real flights with the simulator** and close the gaps (sensor noise, delays, motor
   behaviour), then train again.

## The drone

How to read it: one row per part of the drone; "Value" is the measured or official figure, "Why it
matters" what it changes for the learned controller.

| Item | Value | Why it matters |
| --- | --- | --- |
| Platform | Crazyflie 2.1 Brushless (`cf21bl`), firmware 2026.08 | Brushless motors with ESCs (electronic speed controllers); images built for the older `cf2` do not boot |
| Mass | 41.3 g with battery, Lighthouse deck and Flow deck | Heavier than the paper's Crazyflie 2.1; hovering needs 15,469 of the motors' 24,000 rpm |
| Positioning | Lighthouse deck and two Lighthouse V2 base stations; Flow deck (optical flow and range) | The onboard Kalman filter fuses them; its estimate is what the policy sees |
| Motor feedback | Bidirectional DShot (the digital protocol between the flight controller and the ESCs, here with replies) reports each motor's speed | The policy can **measure** its rotor speeds, which the paper's drone could not ([why it matters](05-policy-io.md#why-measured-rotor-speeds-replaced-the-action-history)) |
| Link | Crazyradio 2.0 | Flight script sends targets and receives logs |
| Compute | STM32F405 microcontroller | One pass of the network takes about 0.7 ms, so it runs at 100 Hz, not the paper's 500 Hz |

## What made it work

Each of these was a problem first; the pages linked explain the cause and the fix.

1. **Measured sensor noise in training.** The first flown policy, trained with the paper's noise,
   made the motors chatter between almost 0% and 100%. The real gyro noise was about 35 times
   the paper's; training with it, plus a cost on angular acceleration, fixed the chatter
   ([Reward](06-reward.md#every-cost-term)).
2. **Mission training with a curriculum.** Take-off, landing, circles and lines are ramped into
   the episode mix over 800k steps; without the ramp, training never learned to fly
   ([Simulator](04-simulator.md#episodes)).
3. **Estimate-delay randomization.** The first policies collapsed with more than about 5 ms of
   delay between the drone's motion and its estimate; training with 0-12 ms (later 0-20 ms) of
   random delay removed most of the real jitter ([Simulator](04-simulator.md#delays-and-disturbances)).
4. **Measured rotor speeds as inputs** (variant E). With motor mismatch in training, 25 inputs
   with measured speeds flew as well as 149 inputs with a 32-step action history
   ([Policy I/O](05-policy-io.md)).
5. **A crash penalty instead of a survival bonus.** Equal in theory, clearly better in practice:
   fewer crashes and better tracking ([Reward](06-reward.md#crash-penalty-against-survival-bonus)).
6. **A reward check before every study.** With every reward a cost, crashing can pay; the check
   finds where in seconds ([Reward](06-reward.md#the-crash-incentive)).
7. **One critic per objective** for multi-objective training, where each objective (time,
   precision, efficiency, safety) gets its own value and gradient, and an **aggregator** combines
   the gradients into one update. A shared critic (one network with an output per objective)
   either destabilized the total value or merged the objectives into one, and no fix repaired it; separate critics let
   the aggregators work, even at half the shared critic's size
   ([Multi-objective TD3](09-moo.md#critic-designs)).

## Timeline

How to read it: dates are 2026; each row is a milestone, with the page that explains it.

| Date | Milestone | Read |
| --- | --- | --- |
| 9-14 Oct | Scripts on the stock firmware (flips, figure eight) and the shared `run_log` module | [How-to](14-howto.md) |
| 1 Nov | First learned hover; motor chatter traced to too little sensor noise in training, fixed with measured noise and an angular-acceleration cost | [Reward](06-reward.md#every-cost-term) |
| 4 Nov | First full mission with no PID (policy I1, 4-8 cm tracking error) | [Flights](11-flight.md#2026-11-01-to-11-06-first-flights) |
| 6 Nov | Measured rotor speeds as inputs; variants C and E flown | [Policy I/O](05-policy-io.md#variants-action-history-or-measured-speeds) |
| 18-21 Nov | Multi-objective critic and gradient aggregators (C++, then TorchJD) | [MOO](09-moo.md) |
| 21-22 Nov | PyTorch trainer; sensor path with the flown Kalman filter; sensor survey and calibration | [TD3](07-td3.md#pytorch-against-c), [Sensor path](08-sensor-path.md) |
| 22 Nov | Sensor-path policies flown (they shook); old-path reference policies | [Sensor path](08-sensor-path.md#findings) |
| 23 Nov | Waypoint (time-to-target) study collapses; crashing found to pay; the reward check | [Waypoints](10-waypoints.md) |
| 23-24 Nov | Reward studies 1-10, one change at a time; the shared critic found to hide the conflict | [Experiments](12-experiments.md#2026-11-23-to-25-one-change-at-a-time-mac-8-seeds) |
| 24-25 Nov | One critic network per reward group; aggregators beat the plain sum | [MOO](09-moo.md#on-split-critics-the-aggregators-beat-the-sum) |
| 25 Nov | 28 real flights of seven methods | [Flights](11-flight.md#2026-11-25-seven-methods-28-flights) |
| 25-27 Nov | No fix makes a shared critic work; split critics work at half its size | [MOO](09-moo.md#repairing-a-shared-critic-no-fix-works) |

## Current status

How to read it: one row per area, its state on 2026-11-29 in a few words, and where the details
are. Tracking error is the mean 3D distance between the drone and its moving target.

| Area | State (2026-11-29) | Read |
| --- | --- | --- |
| Hover, circle, landing on the real drone | **Works.** Several policies track a 0.6 m circle within about 6-8 cm | [Flights](11-flight.md#flight-history) |
| Fast circles (0.63 m/s) | Works; tracking errors 12-21 cm; the multi-objective picks (the one checkpoint chosen per method for flight) beat TD3 | [Flights](11-flight.md#2026-11-25-seven-methods-28-flights) |
| Waypoint jumps (0.4-0.7 m) | Works for short jumps; slow settling (several seconds to get within 5 cm) | [Waypoints](10-waypoints.md) |
| Sensor path (policy sees the simulated Kalman estimate) | Trains as well as the old path; its policies shook in flight; calibration incomplete | [Sensor path](08-sensor-path.md) |
| Multi-objective training | Split critics: aggregators beat the sum, SVD-PGA matches TD3 in simulation; a shared critic cannot be repaired; split critics work at half its size; untuned test not run | [MOO](09-moo.md) |
| Statistics | Only the smoothness gain survives a correction for multiple comparisons | [Issues](13-issues.md#evidence-and-statistics) |

The [Issues](13-issues.md) page lists what is broken, unexplained or untested, and the
[Experiment log](12-experiments.md) has every study with its result.
