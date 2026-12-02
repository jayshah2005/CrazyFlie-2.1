# Task 2: First two runs — seed 70

**The main finding: batch averages can hide substantial per-state conflict, especially with the 16-wide critic.** These are preliminary results from seed 70 only.

Both runs used split critics and `sum` aggregation. For **precision versus efficiency**, each snapshot sampled 4,096 replay states:

| Critic width | Training step | States in conflict | Pooled motor cosine | Pooled actor-gradient cosine |
|---|---:|---:|---:|---:|
| 64 | 1.2M | 86.2% | −0.335 | −0.412 |
| 64 | 2M | 86.4% | −0.772 | −0.777 |
| 16 | 1.2M | 74.4% | +0.400 | +0.287 |
| 16 | 2M | 81.9% | −0.484 | +0.019 |

Cosine measures direction agreement:

$$
c(u,v)=\frac{u^\top v}{\|u\|\|v\|}.
$$

Here $u$ and $v$ are two objective gradients in the same space. Cosine is dimensionless: negative means opposing directions; positive means aligned directions.

The fraction of states in conflict is

$$
p_{\mathrm{conflict}}=\frac{\#\{i:c(u_i,v_i)<0\}}{N_{\mathrm{valid}}}.
$$

Here $i$ identifies a sampled state, $u_i$ and $v_i$ are its two motor-space objective gradients, and $N_{\mathrm{valid}}$ counts states with a defined cosine. The fraction is dimensionless and the table expresses it as a percentage. The script excludes zero or nonfinite gradients. Both pooled columns use all 4,096 sampled states; the actor-gradient column measures gradients with respect to actor parameters, whose geometry can differ from motor space.

The key observations are:

- **64-wide:** precision and efficiency strongly conflict, and the batch average already exposes that conflict.
- **16-wide at 1.2M:** about **74% of states conflict**, yet the pooled gradients—and **all 16 sampled batches of 256 states** in actor-parameter space—look aligned. This is the clearest evidence of hidden conflict.
- **That finding survives the twin check:** among 2,337 states where both objectives' twin agreement exceeded 0.9, **76.9% still conflicted**. Twin agreement measures consistency between critics, not proof of correctness.
- **Situation matters:** for the 16-wide critic at 1.2M, conflict affected **65% of near-target states** versus **83% of far-target states**. Near means position error below 0.05 m; far means above 0.20 m. That relationship changed later in training.

The analysis and thresholds come from [`sample_conflict.py`](../../../sim/sample_conflict.py). These results support investigating per-state aggregation. They do **not yet establish improved flight performance**, and the remaining seed-71 runs are needed to check reproducibility. Per-state gradients were measured in motor space; the actor-parameter comparisons are batch averages.

## Source results

- [64-wide, 1.2M snapshot](width64_s70/snapshot_1200000.json)
- [64-wide, 2M snapshot](width64_s70/snapshot_2000000.json)
- [16-wide, 1.2M snapshot](width16_s70/snapshot_1200000.json)
- [16-wide, 2M snapshot](width16_s70/snapshot_2000000.json)
- [16-wide, 1.2M batch comparisons](width16_s70/sample_conflict_batches_1200000_20261130_185317.csv)
- [Training completion and memory report](completion.json)
