# Task 2: per-state conflict

Four completed runs use the unchanged spline-mix recipe, split critics of width 64 or 16,
seeds 70 and 71, and `sum` aggregation. Every actor remains 64-wide. Each run has snapshots
at 600k, 1.2M, and 2M steps, with 4,096 replay draws per snapshot and sixteen sampled
256-entry batches. The independent replication is **two training seeds per width**.

| Critic width | Seed | Status | Snapshots |
| --- | --- | --- | --- |
| 64 | 70 | Complete | 600k, 1.2M, 2M |
| 16 | 70 | Complete | 600k, 1.2M, 2M |
| 64 | 71 | Complete | 600k, 1.2M, 2M |
| 16 | 71 | Complete | 600k, 1.2M, 2M |

## Review guide

1. Read [the concise findings, section 22](../../moo_findings.md#22-task-2-per-state-conflict-2026-11-30).
2. Read [the detailed four-run analysis](../../../out/runs/sample_conflict_wsl_20261130_2347/analysis_all_seeds.md)
   for the mechanism, all-pair comparisons, twin coverage, context effects, and figures.
3. Inspect [the measurement script](../../../sim/sample_conflict.py) and
   [the study recipe](../../../sim/ablation_sample_conflict.txt).

**Verdict:** averaging hides majority per-state actor-gradient conflict in both seeds, at different
critic widths. At 1.2M, this occurs for width 16 / seed 70 and width 64 / seed 71. Every sampled
256-entry batch in those two snapshots looks aligned. This supports a controlled per-state
aggregation pilot; it establishes neither a width-specific failure nor improved flight performance.

## Statistics

These are byte-identical copies of the final combined CSVs in the archived study. Original
`run_log` script and generation-time metadata are retained.

| File | Rows | Contents |
| --- | --- | --- |
| [Combined summary](task2_analyze_combined_summary_20261130_224306.csv) | 1,152 | Six objective pairs × sixteen situation groups × twelve snapshots; original motor-space statistics and reconstructed actor-space statistics |
| [Update-sized batch comparisons](task2_analyze_combined_batches_20261130_224306.csv) | 1,152 | Six pairs × sixteen sampled batches × twelve snapshots; pooled motor and actor directions plus within-batch state distributions |

The summary key is `(width, seed, step, objective_a, objective_b, situation)`. Width refers
to the critic; step is a training-step count. The batch-table key replaces `situation` with
`batch`, the zero-based sampled-batch index. These batches are analysis samples at a frozen
checkpoint, not the complete history of training updates.

For vectors $u,v$ in the same gradient space, cosine and conflict fraction are

$$
c(u,v)=\frac{u^\top v}{\|u\|\|v\|},\qquad
F=\frac{\#\{i:c_i<0\}}{N_{\mathrm{valid}}}.
$$

Here $i$ identifies a sampled replay entry. Both quantities are dimensionless; CSV fractions
are in `[0,1]`, not percentages. `n_states` counts draws in the situation, while `n` and
`actor_n` count valid motor and actor cosines. Norms at or below `1e-12` and nonfinite vectors
give undefined cosines. Empty groups have count zero and blank statistics.

- `mean`, `q25`, `median`, `q75`, `conflict_fraction`: per-state motor-space distribution.
- `batch_motor_cos`: cosine after pooling the entries in that row's situation. Only
  `situation=all` pools all 4,096 entries.
- `batch_parameter_cos`: actor-gradient cosine after pooling all 4,096 entries. It is
  present only for `situation=all`; subgroup parameter pooling was not measured.
- `trusted_*`: original motor-space results restricted to entries where **both** objectives'
  twin cosines exceed 0.9. `twin_a_*` and `twin_b_*` describe that agreement for each objective.
- `actor_*`: per-state actor-parameter results reconstructed from stored slopes and matching
  actor checkpoints. `motor_trusted_actor_*` applies the original motor-space twin filter;
  `actor_trusted_*` uses actor-space twin agreement instead. Always inspect valid counts and coverage.
- `motor_norm_weighted_cosine_mean`, `actor_norm_weighted_cosine_mean`: cosine means weighted
  by the product of the two per-state gradient norms. The full report gives the formula and interpretation.

Near/far bins use position error below 0.05 m or above 0.20 m. The risk proxy uses the union
of strict upper-5% tilt and angular-speed tails, with thresholds recomputed per snapshot.
It is not an observed crash label. Task and risk groups can overlap.

## Provenance and reproduction

- [Study archive and reproduction instructions](../../../out/runs/sample_conflict_wsl_20261130_2347/README.md)
- [Numerical reconstruction validation](../../../out/runs/sample_conflict_wsl_20261130_2347/analysis_validation.json)
- [Training completion and checkpoint locations](../../../out/runs/sample_conflict_wsl_20261130_2347/completion.json)
- [Handoff regression checks](../../../out/runs/sample_conflict_wsl_20261130_2347/handoff_validation.json)

The archive includes raw slopes and observations, actor checkpoints, figures, per-snapshot tables,
and the offline analysis code. Actor reconstruction follows the project's custom FAST_TANH
backward rule. It describes raw training-gradient geometry before Adam preconditioning and decay.
No new aggregation method, critic-value-fit study, or held-out flight-performance comparison was run.
