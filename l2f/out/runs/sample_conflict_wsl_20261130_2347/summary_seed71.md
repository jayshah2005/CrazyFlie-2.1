# Task 2: Seed-71 results

**Seed 71 provides another clear example of batch averaging hiding per-state conflict. This time it occurs with the 64-wide critic at 1.2M steps.** Both seed-71 runs completed all three snapshots. Actor hidden width is 64 in both runs; the width labels below describe the critics.

For precision versus efficiency, each snapshot sampled 4,096 replay entries:

| Critic width | Seed | Steps | Motor-state conflict | Actor-state conflict | Pooled motor cosine | Pooled actor cosine |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 71 | 0.6M | 68.8% | 64.5% | -0.153 | -0.348 |
| 64 | 71 | 1.2M | 65.7% | 58.4% | 0.991 | 0.730 |
| 64 | 71 | 2M | 73.3% | 71.7% | -0.337 | -0.440 |
| 16 | 71 | 0.6M | 60.7% | 54.2% | -0.617 | -0.197 |
| 16 | 71 | 1.2M | 79.6% | 76.2% | -0.786 | -0.725 |
| 16 | 71 | 2M | 85.1% | 83.1% | -0.695 | -0.735 |

Negative cosine means opposing gradient directions. Positive cosine means aligned directions:

$$
c(u,v)=\frac{u^\top v}{\|u\|\|v\|},\qquad
F=\frac{\#\{i:c(u_i,v_i)<0\}}{N_{\mathrm{valid}}}.
$$

Here $u,v$ are objective gradients in the same space, $i$ identifies a sampled replay entry, and $N_{\mathrm{valid}}$ counts entries with defined cosines. Cosine and conflict fraction $F$ are dimensionless; the table expresses $F$ as a percentage. Motor gradients are with respect to four normalized action commands. Actor gradients are with respect to the actor parameters, reconstructed offline from saved slopes and matching actor checkpoints. Both pooled columns average all 4,096 entries. Zero or nonfinite gradients are excluded from per-state fractions.

The key findings are:

- **Hidden conflict at 64-wide / 1.2M:** 65.7% of motor-space states and 58.4% of actor-space states conflict, while pooled cosines are +0.991 and +0.730. All sixteen sampled batches of 256 entries also have positive actor-gradient cosine.
- **The twin check supports that example:** among 547 entries where both objectives' motor-space twin cosines exceed 0.9, conflict remains 80.6% in motor space and 71.7% in actor space. This subset covers 13.4% of the sample. Consistency between critics does not establish correctness.
- **Both final policies still show substantial precision–efficiency conflict:** at 2M, actor-space conflict affects 71.7% of states for the 64-wide critic and 83.1% for the 16-wide critic. Their pooled gradients expose that final conflict.
- **The width-specific story changes between seeds:** seed 70's clear midpoint example was 16-wide; seed 71's is 64-wide. Averaging can hide conflict in both seeds, without a consistent rule that only narrow critics do this.

These measurements support a controlled test of per-state aggregation. They do not show that it improves tracking, crash rate, or real flight. There are only two independent training seeds per critic width.

## Files

- [Detailed analysis of all four runs](analysis_all_seeds.md)
- [Seed-70 summary](summary_seed70.md)
- [64-wide seed-71 snapshots](width64_s71/): [600k](width64_s71/snapshot_600000.json), [1.2M](width64_s71/snapshot_1200000.json), [2M](width64_s71/snapshot_2000000.json)
- [16-wide seed-71 snapshots](width16_s71/): [600k](width16_s71/snapshot_600000.json), [1.2M](width16_s71/snapshot_1200000.json), [2M](width16_s71/snapshot_2000000.json)
- [Completion and resource report](completion.json)
