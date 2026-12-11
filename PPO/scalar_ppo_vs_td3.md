# Scalar PPO vs. scalar TD3

Scalar PPO crashed in all 10,800 mission episodes in the matched 12 ms comparison. The historical scalar TD3 baseline crashed in 0.8% of episodes. PPO also had a median 10 cm waypoint arrival rate of 0% in both waypoint tests.

## Matched comparison

The December 8, 2026 PPO run used variant E, seeds 70–73, two million simulator steps per seed, the TD3 study’s tuned scalar reward and simulator settings, and a single value function. PPO used the starter hyperparameters in this folder with gradient aggregation disabled. The historical TD3 results come from the four-seed split-critic study’s scalar TD3 baseline. PPO used the WSL build with matching simulator compile flags. [TD3 results](../l2f/docs/moo_findings.md#13-finding-9-with-separate-critics-the-aggregators-beat-sum-and-svd-pga-matches-variant-e) · [PPO study settings](out/runs/scalar_td3_comparison/scalar_study.txt)

Mission results use the plain simulator at 12 ms delay and nine checkpoints per seed from 1.2M through 2.0M steps. Circle error and jitter are medians across clean runs. Uneven-motor circle error is the median in the randomized condition. Crash rate is $100 \times \text{crashes}/\text{episodes}$ across the clean, randomized, and 1% jump conditions, with 100 episodes per checkpoint and condition. Waypoint arrival rates are medians across the same checkpoint window, with 50 episodes per checkpoint and a 3.5 s time limit per leg.

| Metric | Scalar TD3 | Scalar PPO |
| --- | ---: | ---: |
| Circle error, clean | 4.9 cm | 109.0 cm |
| Circle error, uneven motors | 8.6 cm | 144.1 cm |
| Mission crash rate | 0.8% | 100.0% |
| Crash-free checkpoints | 12/36 | 0/36 |
| Hover jitter, evaluator metric | 0.124 | 0.042 |
| 10 cm waypoint arrival, 0.5 m test | 84.0% | 0.0% |
| 10 cm waypoint arrival, 0.8 m test | 73.5% | 0.0% |

PPO’s lower jitter occurred alongside universal mission crashes, so it gives no evidence of more stable hover on completed missions.

## Results by seed

| Seed | TD3 mission crashes | PPO mission crashes | PPO clean circle error | PPO uneven-motor circle error |
| --- | ---: | ---: | ---: | ---: |
| 70 | 0.5% | 100.0% | 106.2 cm | 118.1 cm |
| 71 | 0.6% | 100.0% | 112.5 cm | 189.2 cm |
| 72 | 1.9% | 100.0% | 109.9 cm | 403.6 cm |
| 73 | 0.3% | 100.0% | 99.4 cm | 115.4 cm |

PPO also crashed in 100% of scored mission episodes in the other three combinations of simulator settings and delay. This result applies to the PPO recipe tested here. [Full sweep log](out/runs/scalar_td3_comparison/sweep.log) · [Checkpoint evaluation logs](out/runs/scalar_td3_comparison/eval)
