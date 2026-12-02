# Task 2: Per-state conflict analysis across all four runs

## Findings and decision

**Per-state conflict differs materially from the batch view.** The clearest precision–efficiency examples occur at 1.2M steps: seed 70 with the 16-wide critic, and seed 71 with the 64-wide critic. In both, most sampled states have opposing actor-parameter gradients even though every sampled 256-entry batch has aligned averaged gradients. Offline reconstruction confirms this within actor-parameter space, closing the geometry uncertainty in the first seed-70 summary.

The result supports a controlled per-state aggregation pilot. It does not establish better flight performance or a general advantage for one critic width. The affected width changes between seeds, conflict changes during training, and reliability varies by objective. Two training seeds per width provide descriptive replication, not a reliable estimate of population effects.

## Completed runs and resources

| Critic width | Seed | Status | Training time (min) | Saved snapshot steps |
| --- | --- | --- | --- | --- |
| 64 | 70 | Complete | 58.6 | 600k, 1.2M, 2M |
| 16 | 70 | Complete | 49.6 | 600k, 1.2M, 2M |
| 64 | 71 | Complete | 58.8 | 600k, 1.2M, 2M |
| 16 | 71 | Complete | 49.7 | 600k, 1.2M, 2M |

Each run saved 21 actor checkpoints and three analysis snapshots. All twelve snapshots contain finite stored action and batch-parameter gradients. The concurrent batches retained at least **5.46 GiB of available RAM**; maximum observed combined training-process RSS was **1.51 GiB**, with no observed swap growth. Resource monitoring sampled every 30 seconds, so these are observed resource extrema. Timings describe these concurrent runs, not a controlled speed benchmark.

## Precision–efficiency over training

The per-state fractions below use each geometry separately. The pooled columns describe all 4,096 sampled entries, not a single normal training update.

| Critic width | Seed | Steps | Motor-state conflict | Actor-state conflict | Pooled motor cosine | Pooled actor cosine |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 70 | 0.6M | 25.1% | 31.6% | 0.956 | 0.746 |
| 64 | 70 | 1.2M | 86.2% | 79.1% | -0.335 | -0.412 |
| 64 | 70 | 2M | 86.4% | 85.0% | -0.772 | -0.777 |
| 64 | 71 | 0.6M | 68.8% | 64.5% | -0.153 | -0.348 |
| 64 | 71 | 1.2M | 65.7% | 58.4% | 0.991 | 0.730 |
| 64 | 71 | 2M | 73.3% | 71.7% | -0.337 | -0.440 |
| 16 | 70 | 0.6M | 41.0% | 45.1% | 0.276 | 0.248 |
| 16 | 70 | 1.2M | 74.4% | 70.8% | 0.400 | 0.287 |
| 16 | 70 | 2M | 81.9% | 73.3% | -0.484 | 0.019 |
| 16 | 71 | 0.6M | 60.7% | 54.2% | -0.617 | -0.197 |
| 16 | 71 | 1.2M | 79.6% | 76.2% | -0.786 | -0.725 |
| 16 | 71 | 2M | 85.1% | 83.1% | -0.695 | -0.735 |

![Precision–efficiency conflict over training, both seeds and widths](precision_efficiency_training_comparison.png)

Lines connect the three measured snapshots for visibility. They are not measurements of the intervening training trajectory or confidence bands.

### Two cases where averaging hides a majority of conflicting actor gradients

| Critic / seed | Valid actor entries | Actor states in conflict | Mean actor cosine | Norm-weighted actor cosine | Pooled actor cosine | Positive 256-entry batches |
| --- | --- | --- | --- | --- | --- | --- |
| 16 / 70 | 4095 | 70.8% | -0.324 | -0.341 | 0.287 | 16/16 |
| 64 / 71 | 4096 | 58.4% | -0.110 | -0.223 | 0.730 | 16/16 |

For actor gradients $g_{i,k}$, the pooled inner product includes cross-state terms:

$$
\bar g_k^\top\bar g_\ell
=\frac{1}{N^2}\sum_{i=1}^{N}\sum_{j=1}^{N}g_{i,k}^\top g_{j,\ell}.
$$

Here $N=4096$ is the number of sampled entries, $k,\ell$ label objectives, and the bar denotes their sample mean. Inner products have squared gradient units in the code's parameter coordinates. Per-state conflict examines only matching-state directions, while the pooled inner product also includes $i\ne j$.

The norm-weighted mean in the table is

$$
\widetilde c=\frac{\sum_{i\in V}\|g_{i,k}\|\|g_{i,\ell}\|c(g_{i,k},g_{i,\ell})}
{\sum_{i\in V}\|g_{i,k}\|\|g_{i,\ell}\|}.
$$

$V$ contains entries with defined cosines, and $\widetilde c$ is dimensionless. It remains negative in both examples. Thus the matching-state dot products average negative while the pooled dot product is positive: cross-state terms reverse the sign. The reconstruction confirms the result within the geometry used by actor training. Seed 70 / width 16 has one undefined actor-space entry here; the table uses 4,095 valid entries for its conflict fraction, while pooling retains all 4,096 entries.

At 2M, precision–efficiency remains predominantly conflicting in every run. Seed 70 / width 16 has pooled actor cosine +0.019, which is close to orthogonal, and its sixteen batch cosines split 8 positive and 8 negative. That case should not be described as strongly aligned. The other three final snapshots have negative pooled actor cosine and all sixteen sampled batches negative.

## Twin-critic consistency and coverage

The original filter requires motor-space twin cosine greater than 0.9 for **both** objectives. The additional actor filter applies the same threshold after pulling slopes back through the actor. These select different populations. Coverage uses 4,096 sampled entries as its denominator. The motor-filter column lists motor-valid and actor-valid counts separately, with motor-valid coverage in parentheses. Restricted fractions use the corresponding valid count; an actor gradient can be zero even when its motor slope is nonzero.

| Critic / seed / steps | Mean motor twin cosine: precision / efficiency | Motor-filter n: motor / actor (motor coverage) | Motor-filter conflict: motor / actor | Actor-filter n (coverage) | Actor-filter actor conflict |
| --- | --- | --- | --- | --- | --- |
| 64 / 70 / 0.6M | 0.690 / 0.882 | 939 / 939 (22.9%) | 15.5% / 21.7% | 1435 (35.0%) | 26.6% |
| 64 / 70 / 1.2M | 0.738 / 0.804 | 542 / 542 (13.2%) | 96.9% / 92.4% | 728 (17.8%) | 90.5% |
| 64 / 70 / 2M | 0.900 / 0.731 | 1241 / 1241 (30.3%) | 89.6% / 88.2% | 1315 (32.1%) | 86.8% |
| 64 / 71 / 0.6M | 0.753 / 0.848 | 1000 / 1000 (24.4%) | 84.4% / 76.7% | 1425 (34.8%) | 71.6% |
| 64 / 71 / 1.2M | 0.687 / 0.887 | 547 / 547 (13.4%) | 80.6% / 71.7% | 594 (14.5%) | 81.5% |
| 64 / 71 / 2M | 0.954 / 0.793 | 1551 / 1551 (37.9%) | 79.9% / 79.3% | 1750 (42.7%) | 78.4% |
| 16 / 70 / 0.6M | 0.823 / 0.737 | 620 / 617 (15.1%) | 38.7% / 37.9% | 1336 (32.6%) | 47.2% |
| 16 / 70 / 1.2M | 0.944 / 0.857 | 2337 / 2336 (57.1%) | 76.9% / 74.2% | 2132 (52.1%) | 74.1% |
| 16 / 70 / 2M | 0.715 / 0.728 | 295 / 295 (7.2%) | 76.6% / 70.5% | 455 (11.1%) | 75.8% |
| 16 / 71 / 0.6M | 0.818 / 0.849 | 1316 / 1315 (32.1%) | 58.4% / 52.0% | 1730 (42.2%) | 49.1% |
| 16 / 71 / 1.2M | 0.937 / 0.657 | 1327 / 1327 (32.4%) | 86.8% / 84.0% | 1580 (38.6%) | 83.7% |
| 16 / 71 / 2M | 0.932 / 0.499 | 593 / 593 (14.5%) | 85.3% / 84.7% | 629 (15.4%) | 82.0% |

The two midpoint examples retain majority actor-space conflict after either filter. That supports consistency of the measured conflict in those selected states. Coverage is uneven: the original precision–efficiency filter retains only 295 entries (7.2%) at width 16 / seed 70 / 2M. At width 16 / seed 71 / 2M, mean motor-space twin agreement for efficiency is about 0.499, so its all-state slopes need particular caution. Agreement between two critics can also reflect shared bias. No critic-value R² was measured in these runs.

## All six objective pairs at 2M

Percentages below are per-state conflict fractions. The last column reports the number of valid actor gradients selected by the **motor-space** twin filter, followed by actor-space conflict within that subset. Small selected populations should not be treated as representative of every replay state. Full means, quartiles, both twins, and all earlier snapshots are available in the combined tables linked below.

### Critic width 64, seed 70

| Pair | Motor conflict | Actor conflict | Actor mean cosine | Pooled motor | Pooled actor | Twin subset: n / actor conflict |
| --- | --- | --- | --- | --- | --- | --- |
| time–precision | 63.0% | 63.6% | -0.198 | -0.355 | -0.460 | 2449 / 67.0% |
| time–efficiency | 54.4% | 53.2% | -0.041 | -0.243 | -0.081 | 1484 / 51.2% |
| time–safety | 52.0% | 56.2% | -0.067 | 0.228 | -0.008 | 3211 / 59.1% |
| precision–efficiency | 86.4% | 85.0% | -0.492 | -0.772 | -0.777 | 1241 / 88.2% |
| precision–safety | 59.8% | 60.2% | -0.110 | -0.249 | -0.110 | 2674 / 65.3% |
| efficiency–safety | 54.3% | 50.6% | 0.007 | 0.049 | 0.031 | 1569 / 49.2% |

### Critic width 64, seed 71

| Pair | Motor conflict | Actor conflict | Actor mean cosine | Pooled motor | Pooled actor | Twin subset: n / actor conflict |
| --- | --- | --- | --- | --- | --- | --- |
| time–precision | 37.4% | 39.8% | 0.173 | 0.685 | 0.555 | 3077 / 42.5% |
| time–efficiency | 83.4% | 82.4% | -0.486 | -0.897 | -0.902 | 1394 / 81.3% |
| time–safety | 59.3% | 59.4% | -0.142 | -0.204 | -0.156 | 2033 / 65.2% |
| precision–efficiency | 73.3% | 71.7% | -0.324 | -0.337 | -0.440 | 1551 / 79.3% |
| precision–safety | 68.8% | 68.3% | -0.248 | -0.602 | -0.491 | 2146 / 71.4% |
| efficiency–safety | 41.2% | 39.6% | 0.135 | 0.037 | 0.092 | 1134 / 28.5% |

### Critic width 16, seed 70

| Pair | Motor conflict | Actor conflict | Actor mean cosine | Pooled motor | Pooled actor | Twin subset: n / actor conflict |
| --- | --- | --- | --- | --- | --- | --- |
| time–precision | 43.5% | 53.5% | -0.015 | -0.295 | -0.732 | 755 / 27.4% |
| time–efficiency | 70.1% | 61.3% | -0.184 | -0.605 | -0.353 | 931 / 49.3% |
| time–safety | 59.0% | 65.4% | -0.204 | 0.381 | 0.007 | 1954 / 82.3% |
| precision–efficiency | 81.9% | 73.3% | -0.346 | -0.484 | 0.019 | 295 / 70.5% |
| precision–safety | 53.4% | 63.2% | -0.186 | 0.514 | -0.075 | 789 / 84.8% |
| efficiency–safety | 69.0% | 56.3% | -0.106 | -0.751 | -0.554 | 764 / 58.2% |

### Critic width 16, seed 71

| Pair | Motor conflict | Actor conflict | Actor mean cosine | Pooled motor | Pooled actor | Twin subset: n / actor conflict |
| --- | --- | --- | --- | --- | --- | --- |
| time–precision | 24.5% | 27.2% | 0.308 | 0.742 | 0.749 | 1764 / 18.7% |
| time–efficiency | 69.9% | 68.8% | -0.270 | -0.627 | -0.721 | 390 / 66.7% |
| time–safety | 63.7% | 62.6% | -0.196 | -0.680 | -0.556 | 1434 / 76.1% |
| precision–efficiency | 85.1% | 83.1% | -0.521 | -0.695 | -0.735 | 593 / 84.7% |
| precision–safety | 88.8% | 88.7% | -0.544 | -0.746 | -0.831 | 2150 / 92.2% |
| efficiency–safety | 31.1% | 29.7% | 0.244 | 0.462 | 0.537 | 463 / 11.9% |

Precision–efficiency is the broad late-training conflict across all four runs. Other relationships vary substantially with seed: for example, final efficiency–safety actor conflict is 56.3% for width 16 / seed 70 but 29.7% for width 16 / seed 71. Final time–efficiency actor conflict is 53.2% for width 64 / seed 70 and 82.4% for seed 71. A single fixed conflict graph would lose these changes. These contrasts also involve different learned policies and replay distributions, so they do not isolate critic capacity as their cause.

## Dependence on situation

### Near/far position and high-risk proxy at 2M

Position error is $e_i=\|s_i^p[0:3]\|_2$, the norm of the first three privileged-observation values, in metres. These values are true target-relative position. Near means error below 0.05 m; far means above 0.20 m. Entries between these thresholds are in neither position bin. These bins identify position error, not a hovering or steady-motion phase. The high-risk proxy is defined below and is not an observed crash label.

| Critic | Seed | Situation | Sample entries | Motor conflict | Actor conflict | Motor-twin subset: n / actor conflict |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 70 | position:near | 231 | 87.0% | 83.5% | 53 / 90.6% |
| 64 | 70 | position:far | 1111 | 83.8% | 82.5% | 319 / 86.2% |
| 64 | 70 | risk:high | 318 | 60.7% | 61.0% | 52 / 59.6% |
| 64 | 70 | risk:normal | 3778 | 88.5% | 87.0% | 1189 / 89.4% |
| 64 | 71 | position:near | 250 | 59.2% | 56.8% | 83 / 65.1% |
| 64 | 71 | position:far | 911 | 82.7% | 81.4% | 317 / 87.7% |
| 64 | 71 | risk:high | 318 | 70.1% | 69.2% | 96 / 79.2% |
| 64 | 71 | risk:normal | 3778 | 73.6% | 71.9% | 1455 / 79.3% |
| 16 | 70 | position:near | 339 | 85.8% | 72.9% | 14 / 57.1% |
| 16 | 70 | position:far | 823 | 74.0% | 69.5% | 98 / 72.4% |
| 16 | 70 | risk:high | 341 | 66.3% | 65.4% | 65 / 53.8% |
| 16 | 70 | risk:normal | 3755 | 83.4% | 74.0% | 230 / 75.2% |
| 16 | 71 | position:near | 288 | 77.4% | 76.4% | 43 / 58.1% |
| 16 | 71 | position:far | 982 | 85.6% | 84.9% | 142 / 90.8% |
| 16 | 71 | risk:high | 340 | 71.8% | 74.1% | 38 / 81.6% |
| 16 | 71 | risk:normal | 3756 | 86.3% | 83.9% | 555 / 84.9% |

For both widths, seed 70 has slightly more actor-space precision–efficiency conflict near the target than far away; seed 71 has the opposite ordering. Thus “near means more conflict” is not a stable rule in this sample. High-risk-proxy states have lower actor-space precision–efficiency conflict than normal states in all four final snapshots, although both groups still have a majority in conflict. The size of that difference varies across runs.

### Training-task labels at 2M

Each cell shows actor-space precision–efficiency conflict, with the valid entry count in parentheses. These are replay-state shares; they are not episode success rates.

| Task | 64 / seed 70 | 64 / seed 71 | 16 / seed 70 | 16 / seed 71 |
| --- | --- | --- | --- | --- |
| free_flight | 76.4% (271) | 68.8% (375) | 71.6% (328) | 81.3% (375) |
| takeoff | 88.0% (789) | 66.9% (774) | 74.4% (827) | 84.3% (871) |
| landing | 85.7% (915) | 71.6% (768) | 69.2% (827) | 85.6% (803) |
| circle | 86.3% (372) | 71.5% (376) | 71.3% (429) | 81.8% (357) |
| line | 86.5% (244) | 69.9% (272) | 75.1% (217) | 85.8% (212) |
| waypoint | 84.8% (887) | 73.3% (836) | 75.7% (782) | 79.2% (818) |
| spline | 83.0% (618) | 77.4% (695) | 75.7% (686) | 84.4% (660) |

Circle-tagged replay states show 71.3–86.3% actor-space precision–efficiency conflict. A circle label includes transients and does not isolate steady-state circling. The `eight`, `fast_circle`, `p2p`, and `gust` categories contain no sampled entries in this recipe; their empty rows are not evidence of agreement.

### A situation-dependent sign flip seen in both seeds

At width 16 / 600k, time–safety switches from positive mean cosine in the high-risk proxy to negative mean cosine in normal states, in both seeds. The actor reconstruction preserves this sign change.

| Seed | High / normal entries | Mean motor cosine: high / normal | Mean actor cosine: high / normal | Motor-filter valid actor n: high / normal | Selected actor means: high / normal |
| --- | --- | --- | --- | --- | --- |
| 70 | 287 / 3809 | 0.270 / -0.245 | 0.222 / -0.389 | 101 / 1321 | 0.307 / -0.462 |
| 71 | 290 / 3806 | 0.246 / -0.182 | 0.147 / -0.310 | 92 / 1297 | 0.144 / -0.492 |

This is an early-training context effect, not a universal rule for every checkpoint. Near/far sign reversals occur elsewhere too, but some have very small twin-consistent near-target subsets. For example, width 64 / seed 71 / 1.2M has precision–efficiency motor means +0.170 near and −0.288 far, but only one near-target entry passes the motor twin filter. That filtered near-target result cannot support a strong conclusion.

The proxy uses

$$
\theta_i=\arccos(\operatorname{clip}(R_{zz,i},-1,1)),\quad
\Omega_i=\|\omega_i\|,\quad
H_i=\mathbf1[\theta_i>q_{.95}(\theta)\ \lor\ \Omega_i>q_{.95}(\Omega)].
$$

$R_{zz,i}$ is the dimensionless rotation-matrix entry at privileged-observation column 11, $\theta_i$ is tilt in radians, $\omega_i$ is body angular velocity from columns 15–17 in rad/s, and $\Omega_i$ is its norm in rad/s. $q_{.95}$ is the snapshot's 95th percentile. Strict inequalities exclude ties. The union of two tails usually exceeds 5% of entries, and thresholds change with the replay distribution. It is unsuitable as a fixed crash-severity scale across training.

| Critic | Seed | Final tilt q95 (rad) | Final angular-speed q95 (rad/s) | High-risk proxy count / share |
| --- | --- | --- | --- | --- |
| 64 | 70 | 0.402 | 2.568 | 318 / 7.8% |
| 64 | 71 | 0.401 | 2.895 | 318 / 7.8% |
| 16 | 70 | 0.334 | 2.714 | 341 / 8.3% |
| 16 | 71 | 0.347 | 2.634 | 340 / 8.3% |

## Methods and limits of interpretation

The design comprises four training runs: split-critic hidden widths 64 and 16, each with seeds 70 and 71. Actor hidden width remains 64 throughout. Both arms use four reward objectives—time, precision, efficiency, and safety—plain `sum` actor aggregation, `--split-critic`, and `--total 1`, retaining the total-value critic-loss term with coefficient 1. The [study file](../../../sim/ablation_sample_conflict.txt) supplies the same spline-mix recipe to both arms. All runs use the same WSL simulator build, `l2f/out/builds/py/E_nb200_wsl/src`, without `L2F_SENSOR_SIM`. This comparison changes critic width; it does not compare aggregators.

The [measurement wrapper](../../../sim/sample_conflict.py) samples live critics at 600,000, 1,200,000, and 2,000,000 training steps. Each snapshot draws 4,096 replay entries uniformly **with replacement**, using its own NumPy generator with seed 7. Repeated entries remain in the sample; unique-entry counts are recorded. The same entries support motor-space and actor-parameter comparisons. They are partitioned into sixteen disjoint groups of 256 sampled entries, matching the training batch size. These groups can contain repeated underlying replay entries.

For sampled state $i$, objective $k$, and critic twin $t\in\{1,2\}$, the scaled action gradient is

$$
u^{(t)}_{i,k}=f_k\left.\nabla_a Q_{t,k}(s_i^{p},a)\right|_{a=\pi_\theta(s_i)}.
$$

Here $s_i$ is the actor observation, $s_i^p$ the privileged critic observation, $a\in[-1,1]^4$ the dimensionless motor command, $\pi_\theta$ the actor, and $\theta$ its parameter vector. Observations contain mixed physical units; the critic input layout is defined in the simulator. $Q_{t,k}$ predicts discounted reward return for objective $k$. The factor $f_k$ follows [MooTD3](../../../py/moo.py); it is 1 for all four objectives in these unnormalized runs. Thus $u$ has reward-return units per normalized action unit.

The actor minimizes the first twin's objective loss on batch $\mathcal B$:

$$
L_{\mathcal B,k}=-\frac1B\sum_{i\in\mathcal B}f_k Q_{1,k}(s_i^p,\pi_\theta(s_i)),\qquad
g_{i,k}=-J_i^\top u^{(1)}_{i,k},\qquad
\bar g_{\mathcal B,k}=\frac1B\sum_{i\in\mathcal B}g_{i,k}.
$$

$B=256$ is the batch entry count and $J_i=\partial\pi_\theta(s_i)/\partial\theta$ the actor's $4\times P$ Jacobian, with $P$ actor parameters. The minus sign converts return maximization to loss minimization. Parameter gradients have return units per parameter unit; network parameters use the code's numerical parameterization. The aggregator sees $\bar g_{\mathcal B,k}$, rather than averaged motor slopes.

For two vectors $v,w$, conflict is summarized by

$$
c(v,w)=\frac{v^\top w}{\|v\|\|w\|},\qquad
F=\frac{\sum_{i\in V}\mathbf1[c_i<0]}{|V|}.
$$

Cosine $c$ and conflict fraction $F$ are dimensionless. $V$ contains states with finite vectors and both norms above $10^{-12}$; undefined cases are excluded and valid counts reported. Negative cosine denotes opposing directions. Tables include means and quartiles. The pooled 4,096-entry gradient measures one large-sample direction; the sixteen 256-entry comparisons describe sampled update-sized batches. Neither should be substituted for the other or interpreted as the complete training-update history.

Original motor-space trust requires **both** objectives' twin cosines to exceed 0.9:

$$
T_{i,k\ell}=\mathbf1[c(u^{(1)}_{i,k},u^{(2)}_{i,k})>0.9]
\mathbf1[c(u^{(1)}_{i,\ell},u^{(2)}_{i,\ell})>0.9].
$$

This selects a twin-consistent subset, not verified ground truth. Actor-space twin agreement is computed separately; its threshold selects a potentially different population. Coverage accompanies restricted conflict fractions.

Per-state parameter geometry is reconstructed from stored slopes and matching actor checkpoints. For affine layer $j$, let $h_{i,j-1}$ denote its input features and $\delta_{i,j,k}$ its backpropagated objective derivative. The within-state Gramian is

$$
G_{i,k\ell}=g_{i,k}^{\top}g_{i,\ell}
=\sum_{j=1}^{3}(1+\|h_{i,j-1}\|^2)
\delta_{i,j,k}^{\top}\delta_{i,j,\ell}.
$$

The added 1 includes biases; $h_{i,0}=s_i$. Gram entries have squared parameter-gradient units under the code's Euclidean metric. [FAST_TANH](../../../py/networks.py) uses the custom backward rule $dy/dz=1-y^2$, with preactivation $z$ and output $y$; reconstruction follows this training rule, not a finite-difference derivative of the rational forward expression. Motor and parameter cosines can differ because the actor Jacobian changes geometry.

[Training](../../../py/train.py) saves the actor before each checkpoint step's update. The measurement hook runs after critic updates and before that step's actor update, so these actor parameters match. Verification compares reconstructed 256-entry gradients against stored gradients and reconstructed Gramians against explicit autograd on selected states, requiring relative error below $10^{-5}$.

The independent replication is two seeds per width. States, batches, and snapshots are correlated descriptive subsamples, not additional replicates. Task and risk strata overlap; risk uses snapshot-specific tilt/angular-speed percentiles, not observed crash labels. Raw parameter gradients precede Adam preconditioning and weight decay. This study measures conflict geometry, not flight performance, critic-value $R^2$, or causal benefit from per-state aggregation.

### Observed numerical verification

All twelve reconstructions passed. Maximum relative error against stored objective batch gradients was **3.97e-08**, across 16 batches × 4 objectives × 12 snapshots. Maximum relative error against explicit autograd Gramians was **6.50e-09**, using three selected entries per snapshot and both twins. Both are below the required 1e-5. Explicit autograd used the same forward batch shape as reconstruction to avoid float32 GEMM-shape rounding differences near saturation.

The checks use

$$
\epsilon_g=\frac{\|\widehat g-g\|_2}{\max(\|g\|_2,10^{-30})},\qquad
\epsilon_G=\frac{\|\widehat G-G\|_F}{\max(\|G\|_F,10^{-30})}.
$$

Hats denote reconstructed quantities. The references are stored objective batch gradients $g$ and explicit-autograd Gramians $G$. The Frobenius norm $\|\cdot\|_F$ is the square root of the sum of squared matrix entries. Both errors are dimensionless. The numerical floor is $10^{-30}$ in the corresponding reference-norm units.

The actor has **6,084 parameters**. The reconstruction calculates the per-state Gramian directly without retaining a 4,096 × 4 × 6,084 parameter Jacobian. The validation records are in [analysis_validation.json](analysis_validation.json).

## Implications for the next experiment

The evidence justifies a small controlled pilot of aggregation per state, with the existing batch-level method as the comparison. It does not justify claiming that a narrower critic uniquely causes hidden conflict, that every context needs different weights, or that reduced gradient conflict guarantees improved control.

For dimensionless per-state objective weights $w_{i,k}$ held fixed during an update, the proposed aggregated actor gradient is

$$
g_{\mathrm{state}}=\frac1B\sum_{i=1}^{B}\sum_{k=1}^{4}w_{i,k}g_{i,k}.
$$

$B=256$, and $g_{i,k}$ is the per-state loss gradient defined in Methods. A required control sets every $w_{i,k}=1$:

$$
g_{\mathrm{state,sum}}=\sum_{k=1}^{4}\bar g_{\mathcal B,k},
$$

which must reproduce the current `sum` gradient, subject to floating-point summation order. The pilot should keep the recipe and evaluation conditions fixed, use matched training seeds, and distinguish weights based on motor geometry from those based on actor-parameter geometry. Held-out tracking error, crashes, jitter, and waypoint arrival would determine usefulness. None of those performance comparisons was run here. More seeds are needed before claiming a dependable width or aggregator advantage.

## Distribution details and source artifacts

The following precision–efficiency quartiles describe valid entries. Counts distinguish undefined actor gradients from the fixed 4,096 replay draws. Q1 / median / Q3 and means are dimensionless cosines. Full six-pair distributions for every situation are in the combined summary CSV.

| Critic / seed / steps | Valid motor / actor n | Motor mean | Motor Q1 / median / Q3 | Actor mean | Actor Q1 / median / Q3 |
| --- | --- | --- | --- | --- | --- |
| 64 / 70 / 0.6M | 4096 / 4094 | 0.348 | -0.003 / 0.493 / 0.796 | 0.293 | -0.261 / 0.537 / 0.903 |
| 64 / 70 / 1.2M | 4096 / 4096 | -0.532 | -0.870 / -0.703 / -0.321 | -0.468 | -0.902 / -0.699 / -0.153 |
| 64 / 70 / 2M | 4096 / 4096 | -0.501 | -0.816 / -0.638 / -0.317 | -0.492 | -0.842 / -0.655 / -0.269 |
| 64 / 71 / 0.6M | 4096 / 4095 | -0.223 | -0.662 / -0.355 / 0.158 | -0.193 | -0.787 / -0.373 / 0.379 |
| 64 / 71 / 1.2M | 4096 / 4096 | -0.155 | -0.527 / -0.226 / 0.168 | -0.110 | -0.564 / -0.142 / 0.307 |
| 64 / 71 / 2M | 4096 / 4096 | -0.343 | -0.806 / -0.489 / 0.040 | -0.324 | -0.834 / -0.485 / 0.097 |
| 16 / 70 / 0.6M | 4096 / 4082 | 0.115 | -0.281 / 0.133 / 0.530 | 0.085 | -0.696 / 0.201 / 0.851 |
| 16 / 70 / 1.2M | 4096 / 4095 | -0.374 | -0.820 / -0.521 / 0.014 | -0.324 | -0.865 / -0.462 / 0.109 |
| 16 / 70 / 2M | 4096 / 4096 | -0.450 | -0.830 / -0.603 / -0.194 | -0.346 | -0.840 / -0.528 / 0.059 |
| 16 / 71 / 0.6M | 4095 / 4094 | -0.161 | -0.704 / -0.249 / 0.349 | -0.079 | -0.894 / -0.199 / 0.767 |
| 16 / 71 / 1.2M | 4096 / 4096 | -0.451 | -0.884 / -0.640 / -0.143 | -0.441 | -0.952 / -0.741 / -0.045 |
| 16 / 71 / 2M | 4096 / 4096 | -0.541 | -0.896 / -0.723 / -0.327 | -0.521 | -0.903 / -0.733 / -0.288 |

![All precision–efficiency state distributions and pooled cosines](precision_efficiency_histograms_all_runs.png)

Gray bars show motor-space state-cosine density; blue outlines show actor-parameter state-cosine density. Dashed lines mark the pooled cosine in the corresponding geometry. Each panel uses one run and one snapshot.

- [Combined summary: all six pairs, all situations, both geometries](task2_analyze_combined_summary_20261130_224306.csv) — 1,152 rows.
- [Combined update-sized batch comparisons](task2_analyze_combined_batches_20261130_224306.csv) — 1,152 rows.
- [Reconstruction checks and thresholds](analysis_validation.json).
- [Offline analysis code](task2_analyze.py). Run it from the repository root in the recorded Python environment; it reads saved artifacts and does not train policies. It reproduces the combined CSVs, reconstruction checks, and comparison figures.
- [Run completion, checkpoint directories, and memory](completion.json).
- [Seed-70 environment](environment.json) and [seed-71 environment and source hashes](environment_seed71.json). Package-version equality was checked before seed 71 started.
- [Seed-70 short summary](summary_seed70.md) and [seed-71 short summary](summary_seed71.md).

The combined CSV keeps the original `trusted_*` motor-filter columns. `motor_trusted_actor_*` describes actor gradients within that original filter; `actor_trusted_*` uses actor-space twin agreement instead. Empty groups have count zero and blank statistics. Individual snapshot JSONs list the original CSV, raw NPZ, and histogram filenames.

| Critic | Seed | 600k source | 1.2M source | 2M source |
| --- | --- | --- | --- | --- |
| 64 | 70 | [0.6M](width64_s70/snapshot_600000.json) | [1.2M](width64_s70/snapshot_1200000.json) | [2M](width64_s70/snapshot_2000000.json) |
| 64 | 71 | [0.6M](width64_s71/snapshot_600000.json) | [1.2M](width64_s71/snapshot_1200000.json) | [2M](width64_s71/snapshot_2000000.json) |
| 16 | 70 | [0.6M](width16_s70/snapshot_600000.json) | [1.2M](width16_s70/snapshot_1200000.json) | [2M](width16_s70/snapshot_2000000.json) |
| 16 | 71 | [0.6M](width16_s71/snapshot_600000.json) | [1.2M](width16_s71/snapshot_1200000.json) | [2M](width16_s71/snapshot_2000000.json) |
