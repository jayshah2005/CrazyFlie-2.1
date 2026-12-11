# Crazyflie PPO and TD3 simulation results

Both tested PPO recipes crashed in all 10,800 scored mission episodes per recipe. The historical TD3 crash rates were 0.8% for scalar TD3 and 2.5% for TD3 with OS-NMF-PGA.

## Matched benchmark

The PPO runs used variant E, seeds 70–73, and two million training steps per seed. The mission comparison uses the plain simulator with a 12 ms estimate delay and nine checkpoints per seed from 1.2M through 2.0M steps. The crash rate is $100 \times \text{crashes}/\text{episodes}$ across clean, randomized, and 1% jump conditions. Circle error, hover jitter, and waypoint arrival rates are medians over the scored checkpoints. [Scalar experiment](scalar_ppo_vs_td3.md) · [OS-NMF-PGA experiment](osnmf_pga_ppo_vs_td3.md)

| Metric | Scalar PPO | Scalar TD3 | PPO + OS-NMF-PGA | TD3 + OS-NMF-PGA |
| --- | ---: | ---: | ---: | ---: |
| Mission crash rate | 100.0% | 0.8% | 100.0% | 2.5% |
| Crash-free checkpoints | 0/36 | 12/36 | 0/36 | 8/36 |
| Clean circle error | 109.0 cm | 4.9 cm | 102.2 cm | 4.5 cm |
| Circle error with uneven motors | 144.1 cm | 8.6 cm | 105.1 cm | 10.5 cm |
| Hover jitter, evaluator metric | 0.042 | 0.124 | 0.045 | 0.078 |
| 10 cm waypoint arrival, 0.5 m test | 0.0% | 84.0% | 0.0% | 75.0% |
| 10 cm waypoint arrival, 0.8 m test | 0.0% | 73.5% | 0.0% | 69.0% |

The PPO run with OS-NMF-PGA had 6.8 cm lower clean circle error and 39.0 cm lower uneven-motor circle error than scalar PPO. Both PPO recipes had the same crash and waypoint arrival rates. The scalar PPO run used a single value network. The OS-NMF-PGA recipe used four separate value networks, so the tracking difference reflects a comparison of the two full recipes.
