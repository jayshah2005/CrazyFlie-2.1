# OS-NMF-PGA with PPO vs. TD3

PPO with OS-NMF-PGA crashed in all 10,800 mission episodes in the matched 12 ms comparison. The historical TD3 OS-NMF-PGA arm crashed in 2.5% of episodes. PPO's median 10 cm waypoint arrival rate was 0% in both waypoint tests.

## Matched setup

The December 8, 2026 PPO study ran only OS-NMF-PGA, on seeds 70–73 for two million simulator steps each. It used variant E's tuned reward with four objectives, separate 64-wide value networks, and `--total 1`. These settings follow the historical four-seed TD3 OS-NMF-PGA arm, which uses TD3's twin action-value critics. PPO uses state-value networks and aggregates its clipped policy-loss gradients. The WSL simulator build uses the historical study's compile flags. [Historical TD3 study](../l2f/docs/moo_findings.md#13-finding-9-with-separate-critics-the-aggregators-beat-sum-and-svd-pga-matches-variant-e) · [PPO study settings](out/runs/osnmf_pga_td3_comparison/osnmf_pga_study.txt)

Mission results use the plain simulator at 12 ms estimate delay and nine checkpoints per seed from 1.2M through 2.0M steps. Circle errors and jitter are medians across checkpoints. The crash rate is $100 \times \text{crashes}/\text{episodes}$ across clean, randomized, and 1% jump conditions, with 100 episodes per checkpoint and condition. Waypoint arrival rates are medians over the same checkpoints, with 50 episodes per test and checkpoint and 3.5 s per leg.

## Pooled results

| Metric | TD3 + OS-NMF-PGA | PPO + OS-NMF-PGA |
| --- | ---: | ---: |
| Clean circle error | 4.5 cm | 102.2 cm |
| Circle error with uneven motors | 10.5 cm | 105.1 cm |
| Mission crash rate | 2.5% | 100.0% |
| Crash-free checkpoints | 8/36 | 0/36 |
| Hover jitter, evaluator metric | 0.078 | 0.045 |
| 10 cm waypoint arrival, 0.5 m test | 75.0% | 0.0% |
| 10 cm waypoint arrival, 0.8 m test | 69.0% | 0.0% |

The lower PPO jitter was measured on missions that ended in a crash. The three other tested combinations of simulator settings and delay also produced 100% PPO mission crashes. [Full sweep log](out/runs/osnmf_pga_td3_comparison/sweep.log)

## Per-seed mission results

| Seed | TD3 crash rate | PPO crash rate | PPO clean circle error | PPO circle error with uneven motors |
| --- | ---: | ---: | ---: | ---: |
| 70 | 1.4% | 100.0% | 102.9 cm | 103.1 cm |
| 71 | 3.8% | 100.0% | 100.0 cm | 107.2 cm |
| 72 | 2.8% | 100.0% | 102.5 cm | 115.2 cm |
| 73 | 1.9% | 100.0% | 101.2 cm | 102.6 cm |

The earlier scalar PPO run also had a 100% mission crash rate under these conditions. Scalar TD3 had a 0.8% crash rate. [Scalar comparison](scalar_ppo_vs_td3.md) · [OS-NMF-PGA checkpoint evaluation logs](out/runs/osnmf_pga_td3_comparison/eval)
