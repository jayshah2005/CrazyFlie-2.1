# PPO and TD3 with OS-NMF-PGA in Crazyflie simulation

PPO with OS-NMF-PGA crashed in all **10,800** scored mission episodes in the matched benchmark. The historical TD3 run with the same gradient aggregator had a **2.5%** crash rate. TD3 also tracked the circle more closely and reached more waypoints.

## Experimental setup

Both configurations trained a brushless Crazyflie controller in simulation on seeds 70–73, with two million simulator steps per seed. They used the same tuned reward recipe, known as variant E, with four objectives covering time, precision, efficiency, and safety. In both configurations, OS-NMF-PGA combines the four objective gradients into one policy update. Proximal Policy Optimization (PPO) uses state-value estimates and a clipped policy loss. Twin Delayed Deep Deterministic Policy Gradient (TD3) uses twin action-value estimates and a replay buffer. TD3 figures come from the earlier four-seed benchmark. The PPO run used a Windows Subsystem for Linux build with matching simulator compile flags.

The comparison uses nine checkpoints per seed, from 1.2 million through 2.0 million steps at 100,000-step intervals. Mission tests used a 12 ms state-estimation delay and 100 episodes per checkpoint under each of the clean, uneven-motor, and 1% state-estimate jump conditions. The crash rate is $100 \times \text{crashed episodes}/\text{evaluated episodes}$. A crash-free checkpoint completed all 300 of its mission episodes without a crash. The circle errors and clean-condition hover jitter are medians across checkpoints.

Waypoint tests used 50 episodes per checkpoint and allowed 3.5 seconds per leg. The table reports median arrival rates within 10 cm of the target for the two jump distances, labeled by their upper bounds of 0.5 m and 0.8 m.

## Results across four seeds

| Metric | PPO + OS-NMF-PGA | TD3 + OS-NMF-PGA |
| --- | ---: | ---: |
| Mission crash rate | 100.0% | 2.5% |
| Crash-free checkpoints | 0/36 | 8/36 |
| Clean circle tracking error | 102.2 cm | 4.5 cm |
| Circle tracking error with uneven motors | 105.1 cm | 10.5 cm |
| Hover jitter, evaluator metric | 0.045 | 0.078 |
| 10 cm waypoint arrival, 0.5 m test | 0.0% | 75.0% |
| 10 cm waypoint arrival, 0.8 m test | 0.0% | 69.0% |

## Results by seed

| Seed | PPO mission crash rate | TD3 mission crash rate | PPO clean circle error | PPO circle error with uneven motors |
| --- | ---: | ---: | ---: | ---: |
| 70 | 100.0% | 1.4% | 102.9 cm | 103.1 cm |
| 71 | 100.0% | 3.8% | 100.0 cm | 107.2 cm |
| 72 | 100.0% | 2.8% | 102.5 cm | 115.2 cm |
| 73 | 100.0% | 1.9% | 101.2 cm | 102.6 cm |

## Interpretation

Every PPO seed crashed in every scored mission episode. PPO's lower jitter was measured during missions that ended in a crash. In a separate clean-hover check of the final PPO checkpoints, zero of 128 starts completed five seconds, and median survival was 0.46 seconds. The results characterize the two training recipes at the tested simulator budget. The benchmark used one PPO configuration, with 2,048 transitions per rollout, four optimization epochs, and actor and value learning rates of 0.0003. The effect of tuning those settings remains unmeasured.
