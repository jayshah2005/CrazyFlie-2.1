# Parallel tasks (2026-11-30)

Three self-contained tasks that can run while the main line of work is flight testing. Each one
answers an open question from the multi-objective (MOO) study on branch `feat/moo`. None of them
needs the drone.

| # | Task | Question it answers | Type | Size |
|---|---|---|---|---|
| 1 | Shared critic with tanh | Is FAST_TANH saturation a cause of the shared-critic collapse? | Training study + measurement, no code changes | ½ day of work, about 2 h of training |
| 2 | Per-sample conflict measurement | Do the objectives conflict differently state by state than the batch average shows? | New analysis script | 1–2 days |
| 3 | TorchJD autogram port | Can the aggregation use the Gramian engine, with the same result, and is it faster? | Code change in `l2f/py/moo.py` + tests | 1–2 days |

Tasks 2 and 3 build on each other: if task 2 finds that per-state conflict differs from the batch
average, task 3's engine is what makes per-sample aggregation cheap enough to try.

Background reading, in this order:
- `documentation/09-moo.md`: the MOO setup (reward groups, split critics, aggregators).
- `l2f/docs/moo_findings.md`, sections 12–15: the shared-critic collapse and the critic-architecture study.
- `reports/Shared critic collapse and reward design.md`: why the shared critic collapses (the research report behind task 1).

---

## Before you start (all tasks)

1. **Setup.** Follow `documentation/14-howto.md`: Python 3.11+, `pip install torch numpy pybind11 h5py
   scipy quadprog`, the TorchJD fork with the PGA aggregators
   (`git clone -b feat/pga-aggregators https://github.com/rkhosrowshahi/torchjd ../torchjd` then
   `pip install -e "../torchjd[quadprog_projector]"`), and `pip install cvxpy clarabel` for CAGrad.
2. **Build** the simulator exactly as in `documentation/14-howto.md` into
   `l2f/out/builds/py/E_nb200` (targets `l2f_sim evaluate_robustness h5_to_header`). All MOO
   studies use this build (the "old path", no `-DL2F_SENSOR_SIM`).
3. **Branch.** Pull the latest `feat/moo` and work on your own branch, named by the git skill
   (`.agents/skills/git/SKILL.md`), for example `feat/moo-shared-tanh`.
4. **Check reproducibility on your machine.** Training is seeded, but floating-point results can
   differ between machines. Never mix runs from different machines in one comparison: train the
   baseline arm and your arm on the same machine.

Rules that apply to every task:
- Experiments go through `l2f/sim/ablation.py` study files (templates: `l2f/sim/ablation_*.txt`), with
  the study's `common` recipe unchanged and seeds 70, 71, … . The study file header says what is
  tested and why; copy that style.
- Script output and CSVs go through `run_log.py` (`.agents/skills/run-log/SKILL.md`). CSV rows are lists.
- A new option must leave old recipes bit-identical when it is off. Check this by training one short
  run with the option off and comparing its log with a run on the old code (rule in
  `l2f/docs/reward_studies.md`).
- Seed-level statistics: `l2f/sim/study_stats.py` for the standard tests, `l2f/sim/pattern_stats.py`
  for the pattern test. The unit is the seed, never the checkpoint.

---

## Task 1: Shared critic with tanh

### Why

The MOO policy needs one value per objective group (time, precision, efficiency, safety). There are two
ways to get them:

- **Shared critic:** one network, shared hidden layers, 4 output heads.
- **Split critic:** 4 separate small networks.

The shared critic fails. Its 4 heads collapse into near-copies of one value: their correlation is 0.89–0.99,
while the true per-group returns, measured by Monte Carlo along stored trajectories, correlate only
−0.19 to +0.19. That hides the conflict between objectives from the aggregators, so they cannot work.
The split critic does not collapse, and it flies better in sim and on the real drone.

Why the shared critic collapses is paper 2's main question. One suspect is the activation function.
The critic uses FAST_TANH, a hard-clipped tanh that passes **zero gradient** once its input passes ±3.
At 2M steps:

| Measurement (layer 2) | Shared critic | Split critic |
|---|---|---|
| Saturated pre-activations | 41 % | 29 % |
| Dead units (saturated on ≥ 99 % of states) | 39 % | 18 % |
| Effective feature rank (srank) | 11 / 64 | – |

A dead unit never learns again, so the shared critic loses features, and with fewer features all 4 heads
read the same few directions. The research report lists "a non-saturating critic activation" as the
untested fix.

We now have that option: `--critic-act tanh` uses `torch.tanh`, which never has exactly zero gradient.
On variant E's single critic it helped a lot (pattern error 12.9 → 10.2 cm, holds after Holm
correction). On the split critics it did nothing at 64 wide and hurt at 16 wide. **The shared critic
was never tested with it.**

Either outcome is useful for the paper:
- **The heads stop collapsing:** saturation is a main cause of the collapse, which is a mechanism
  result.
- **The heads still collapse:** the shared trunk itself is the cause (the safety group's rare −400 crash
  penalty dominating the shared layers), which strengthens the architectural argument for split critics.

### How

**Step 1: a study file.** Create `l2f/sim/ablation_shared_tanh.txt`. Copy the four `common` lines and the
`test` / `wtest` lines from `l2f/sim/ablation_critic_arch.txt` unchanged (that is the recipe the collapse
was measured on), and use these arms:

```
arm  moo4osnmfpga                   --moo parts --parts 4 --total 1 --agg osnmf_pga
arm  moo4osnmfpga_ctanh             --moo parts --parts 4 --total 1 --agg osnmf_pga --critic-act tanh
arm  moo4sum                        --moo parts --parts 4 --total 1 --agg sum
arm  moo4sum_ctanh                  --moo parts --parts 4 --total 1 --agg sum --critic-act tanh
```

No `--split-critic`, so these are shared 4-head critics. `--total 1` keeps the total-value loss term,
without which every critic crashes about 40 % of the time. The `sum` pair checks that the effect does
not depend on the actor aggregator. Write a header comment saying what is tested and why, as in the
other study files.

**Step 2: train.** Start with 2 seeds; go to 8 only if the tanh arms look different:

```
python l2f/sim/ablation.py --study l2f/sim/ablation_shared_tanh.txt \
    --build l2f/out/builds/py/E_nb200/src --seeds 70 71 --jobs 4 \
    --out l2f/out/runs/ablation_shared_tanh_<date>
```

A run takes about 15–25 minutes at 8 in parallel on an M-series Mac; set `--jobs` to what your machine
handles. Finished runs are skipped, so an interrupted study continues where it stopped.

**Step 3: measure the critic.** `l2f/sim/critic_snapshot.py` re-runs one training and, at chosen steps,
records the head correlation, the share of variance along one direction ("top share", 1.0 = copies),
each head's fit to its own target (R²), saturation, dead units, srank, the cosines between the groups'
action-gradients and the twins' agreement. Run it for both activations, seed 70:

```
python l2f/sim/critic_snapshot.py --out snap_fasttanh_s70.json --at 200000 1200000 2000000 -- \
    --seed 70 --moo parts --parts 4 --total 1 --agg osnmf_pga --env <the common KEY=VALUE options>
python l2f/sim/critic_snapshot.py --out snap_tanh_s70.json --at 200000 1200000 2000000 -- \
    --seed 70 --moo parts --parts 4 --total 1 --agg osnmf_pga --critic-act tanh --env <same options>
```

Everything after `--` goes to `train.py`. Read the script's docstring for the exact options.

### What to report

Shared OS-NMF-PGA critic. Critic rows are seed 70 at 2M steps (`snap_fasttanh_s70.json`,
`snap_tanh_s70.json`). Flight rows are seeds 70 and 71, simopts 12 ms, the ALL line in
`ablation_log.txt`. Waypoints are the share of legs within 10 cm on wp05L (0.5 m) and wp08L
(0.8 m). R^2 heads are time, precision, efficiency, safety. The saturated number is the fraction
of layer-2 pre-activations with |z| >= 3; dead units are the fraction of the 64 units with
|z| >= 3 on at least 99% of states.

| | Shared FAST_TANH | Shared tanh |
|---|---|---|
| Head correlation (min-max over pairs) | 0.885..0.998 | 0.875..0.983 |
| Top share | 0.947 | 0.942 |
| R^2 per head (time, precision, efficiency, safety) | 0.998, 0.997, 0.989, 0.998 | 0.998, 0.997, 0.990, 0.999 |
| Saturated (abs(z) >= 3) / dead units, layer 2 | 0.386 / 0.266 (17/64) | 0.416 / 0.328 (21/64) |
| srank | 15 / 64 | 16 / 64 |
| Circle error, crashes, jitter (simopts 12 ms) | 8.6 cm, 8.2%, 0.110 | 10.1 cm, 3.2%, 0.090 |
| Waypoints within 10 cm (0.5 m / 0.8 m) | 52.5% / 46.5% | 45.0% / 44.5% |

Sum, same seeds and the same flight tests. The critic snapshot was the OS-NMF-PGA pair. This
second table is the flight under the other actor aggregator.

| | Sum FAST_TANH | Sum tanh |
|---|---|---|
| Circle error, crashes, jitter (simopts 12 ms) | 5.5 cm, 0.4%, 0.144 | 5.3 cm, 0.4%, 0.119 |
| Waypoints within 10 cm (0.5 m / 0.8 m) | 76.5% / 65.5% | 79.5% / 77.5% |

The collapse stayed. At 2M the shared OS-NMF-PGA heads correlate 0.885..0.998 (FAST_TANH) and
0.875..0.983 (tanh), with top share 0.947 and 0.942, while the Monte Carlo group returns correlate
-0.24..+0.12 and -0.05..+0.23. The layer-2 fraction with |pre-activation| >= 3 is 0.386 for
FAST_TANH and 0.416 for tanh (dead units 17/64 and 21/64, srank 15/64 and 16/64). FAST_TANH's
gradient is 0 on that set; tanh's gradient is at most sech^2(3) = 0.00987, so dead became nearly
dead. Steps 200k and 1.2M give the same answer: at 1.2M tanh's layer-2 |z| >= 3 fraction is 0.648
and its srank is 12, and both activations are already near-copies. Seeds 72-77 were left
unstarted. The write-up is section 22 of `l2f/docs/moo_findings.md`.

---

## Task 2: Per-sample conflict measurement

### Why

The actor gets one gradient per objective. Today each is the **average over a batch of 256 states**:

  g_k = (1/B) Σᵢ g_{i,k}

The aggregator (UPGrad, SVD-PGA, …) sees only these 4 averaged vectors and picks one set of weights for
the whole batch. Our headline conflict number comes from those averages: precision and efficiency point
in opposite directions in 82 % of updates.

But a batch mixes very different situations: hovering, circles, waypoint legs, random splines, take-off,
landing. The conflict probably depends on the situation:

| Situation | Likely conflict |
|---|---|
| Near the target, hovering | precision wants sharp corrections, efficiency wants calm motors |
| Far from the target | time wants to tilt hard and go, safety wants small tilt |
| Steady circle | the objectives mostly agree |

Averaging can hide this. If two objectives conflict one way in half the states and the opposite way in
the other half, the averages can look aligned. The aggregator then sees no conflict, although every
single state had one.

If per-state conflict differs a lot from the batch picture, a new method becomes worth building:
**aggregate per state, then average** (each state gets its own weights). If it does not differ, that
idea can be dropped. This task decides which.

In our TD3 actor, a per-state gradient is

  g_{i,k} = J_π(sᵢ)ᵀ · ∇ₐQ_k(sᵢ, a)

∇ₐQ_k is a 4-vector, one entry per motor. So at each state the conflict is between **4 objective
directions in 4-dimensional motor space**. That is cheap to compute and is what this task measures.

### How

**Where to start.** `slope_stats()` in `l2f/sim/critic_snapshot.py` already computes the per-state
action-gradients f_k · ∂Q_k/∂a for every group, at the policy's actions, and then **averages** their
cosines over the batch. You need the per-state values that it currently throws away.

Training runs save only the actor (`actor_*.h5`), not the critic, so the analysis must run inside a
training process, as `critic_snapshot.py` does: it re-runs training to the chosen steps and measures
there. Either extend `critic_snapshot.py` with a new option (keep its existing output unchanged), or
write `l2f/sim/sample_conflict.py` using the same pattern.

**What to compute** at each `--at` step, on about 4,096 replay states:

1. **Per-state cosines.** For every pair of groups (6 pairs), the cosine between ∇ₐQ_k and ∇ₐQ_l at each
   state. Report the distribution (mean, quartiles, fraction below 0 = "in conflict"), not just the mean.
2. **Batch-level comparison.** For the same states, the cosine of the averaged gradients (what the
   aggregator actually sees), both in motor space (mean of ∇ₐQ_k) and in parameter space (the actor's
   per-objective gradients, as `MooTD3.gradient_stats()` logs them). The key number is the fraction of
   states in conflict against the batch-level conflict.
3. **By situation.** Split the states and repeat step 1 per group:
   - by training task: the replay buffer stores a task id per transition (`buf.task`, names in
     `TASK_NAMES` in `l2f/py/moo.py`);
   - near the target vs far from it (position error under 5 cm vs over 20 cm);
   - near-crash vs normal (for example, top 5 % of tilt or angular rate).
4. **Direction flips.** For each pair, does the sign of the cosine depend on the situation? A pair that is
   positive in one situation and negative in another is exactly the case that averaging hides.

**Which runs.** The split critic, where values are trustworthy (R² 0.98–1.00): one 64-wide arm and one
16-wide arm, aggregator `sum` (so the measurement is not shaped by a reweighting aggregator), seeds 70
and 71, at 600k, 1.2M and 2M steps. Use the spline-mix recipe from `l2f/sim/ablation_agg16.txt`
(`common` lines, plus `--split-critic`, `--critic-hidden 16` for the narrow arm).

**Mind the noise.** Per-state critic slopes are noisy: the twin critics' action-gradients agree only at
cosine 0.71–0.92. Report the twins' per-state agreement next to the conflict numbers. A "conflict"
where the twins themselves disagree is noise, not a real conflict. A useful extra column: conflict
measured only on states where both twins agree (twin cosine > 0.9).

### What to report

- A table per pair: batch-level cosine, per-state mean cosine, fraction of states in conflict, and the
  same split by situation.
- One figure: histogram of per-state cosines for the precision–efficiency pair, with the batch-level
  value marked.
- A short verdict: **does per-state conflict differ materially from the batch view?** If yes, which
  pairs and situations, which tells us where per-sample aggregation could help.

---

## Task 3: TorchJD autogram port

### Why

Today `l2f/py/moo.py` builds the full Jacobian: one gradient row per objective, over every parameter.
It then hands it to an aggregator:

```python
backward(losses, inputs=params)                       # train_actor, line ~410
weights = jac_to_grad(params, aggregator, retain_jac=log_now)
```

The same route is used on the critic side when `--critic-agg` is set (`train_critic`, line ~357).

Every aggregator we use (sum, UPGrad, DualProj, Aligned-MTL, PCGrad, CAGrad, SVD-PGA, OS-NMF-PGA)
computes its weights from the **Gramian** G = J Jᵀ alone (the matrix of dot products between the
objective gradients). TorchJD's autogram engine computes G directly, without building J, then
backpropagates the weighted losses. The installed fork has a Gramian "weighting" class for each of our
aggregators (`aggregation.SumWeighting`, `UPGradWeighting`, `DualProjWeighting`, `AlignedMTLWeighting`,
`PCGradWeighting`, `CAGradWeighting`, `SVDPGAWeighting`, `OSNMFPGAWeighting`).

Two reasons to port:

1. **Speed and memory where the Jacobian is large:** the critic side and any shared-trunk design. For
   the small actor alone (4 objectives × a few thousand parameters) expect little gain; most time goes to
   the simulator and the critic updates.
2. **It enables per-sample aggregation.** With `batch_dim=0`, the engine can compute the
   (batch × 4) × (batch × 4) Gramian cheaply, which a Jacobian of about 1,024 rows × all parameters is not.
   That is the method task 2 may justify.

### How

**Step 1: read the API.** `torchjd.autogram.Engine(*modules, batch_dim=None)` and
`engine.compute_gramian(output)`; the docstring in the fork (`src/torchjd/autogram/_engine.py`) explains
both. The intended use:

```python
engine = Engine(self.actor, batch_dim=None)          # once, in __init__ (when the option is on)
G = engine.compute_gramian(torch.stack(losses))      # 4 x 4
w = weighting(G)                                     # e.g. aggregation.SVDPGAWeighting()
torch.autograd.backward(torch.stack(losses), grad_tensors=w, inputs=params)
```

Keep `inputs=params`: the actor losses also run through the critic, and the critic must not receive
these gradients.

**Step 2: implement it behind a flag.** Add `--autogram` to `train.py` (off by default) and pass it to
`MooTD3`:
- add a `make_weighting(name, m)` next to `make_aggregator()` in `moo.py`, with the same names and
  options (CAGrad's `c`, the PGA options);
- in `train_actor`, use the engine path when the flag is on;
- on the critic side (`train_critic` with `--critic-agg`), the engine covers the shared hidden layers
  (`critic.layers[:-1]`) and the output layer keeps its plain summed gradient, as today. The two twin
  critics need one engine each.

**Step 3: keep the logging.** `log_row()` / `gradient_stats()` log per-objective norms, pairwise cosines,
the weights, the step norm and `check_rel_error` (it checks Jᵀw = step). All of it except the last
follows from G and w:
- norm_k = √G_kk;
- cos_kl = G_kl / √(G_kk G_ll);
- step norm = √(wᵀ G w).

`check_rel_error` needs the real Jacobian. On logging steps only, either compute it the old way, or
write NaN and document it.

**Step 4: verify.** Add tests to `l2f/py/test_moo.py`:
- for every aggregator, on a fixed batch, the engine path's parameter update equals the Jacobian path's
  (relative error under 1e-5);
- the logged norms, cosines and weights match;
- with the flag off, training is bit-identical to the old code (train one short run each and compare the
  logs).

Run the existing tests (`python -m pytest l2f/py/test_moo.py l2f/py/test_networks.py`) before and after.

**Step 5: time it.** Per actor update and per critic update, and for a whole run, at 64 and 16 wide, with
`sum`, `upgrad` and `svd_pga`. Also check the engine's hooks do not slow the actor's forward pass during
rollouts: they are registered on the module, and the rollouts call the same actor. If they do, enable
the engine only around the update.

**Step 6 (optional, after task 2): per-sample aggregation.** With `Engine(self.actor, batch_dim=0)` and
the per-sample losses (shape `[B, 4]` instead of the batch means), compute the per-state 4 × 4 Gramian
blocks, a weighting per state, and one backward pass with the `[B, 4]` weight matrix. Sum must still
give exactly today's update (summing per state then over the batch equals summing the batch averages).
That is the first check. Only start this if task 2 shows per-state conflict differs from the batch view.

### What to report

- The tests pass, including the bit-identity check with the flag off.
- A timing table: old path vs engine, per update and per run, actor and critic side.
- Whether any aggregator cannot be expressed as a Gramian weighting in the fork. If so, keep the old path
  for it and say so in the `--autogram` help text.

---

## Handing results back

- One study folder or script output per task, plus a short write-up (a section appended to
  `l2f/docs/moo_findings.md` in its style: what was run, the numbers, what it means).
- Statistics CSVs under `l2f/docs/results/<task>/`.
- A pull request into `feat/moo` per task, with the commit format from the git skill.
