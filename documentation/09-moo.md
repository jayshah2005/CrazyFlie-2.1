<!-- group: Research | reviewed: 2026-11-29 -->
# Multi-objective TD3

The reward is a weighted sum of costs, and its weights were tuned by hand: they decide how much
precision is worth against smoothness, speed and safety. Multi-objective (MOO) training keeps the
objectives apart, learns one value per objective, and combines their gradients with an
**aggregator** instead of a fixed sum. The research question: **can an aggregator find a good
trade-off on its own, and does it beat the hand-tuned sum?**

This page explains the method, every aggregator TorchJD offers (with a playground to try them),
the critic designs, how conflict is measured, and the results in the order they were found. The detailed record is
[`l2f/docs/moo_findings.md`](../l2f/docs/moo_findings.md).

## Objectives: reward groups

The simulator returns the reward split into parts ([Reward](06-reward.md#reward-parts-and-groups-for-moo)).
MOO groups them into objectives (`train.py --moo parts --parts K`).

How to read it: each `--parts` setting and the objectives it makes; the parts inside one objective
are added with their usual weights. $K$ is the number of objectives.

| Setting | Objectives |
| --- | --- |
| `--parts 4` (current) | **time**; **precision** (position, velocity); **efficiency** (action, action rate, angular acceleration); **safety** (crash penalty, tilt, landing speed) |
| `--parts 3` | tracking; smoothness; safety (2026-11-22 studies) |
| `--parts 8` | each original part on its own (C++ era and first PyTorch round) |
| `--parts 0` | ungrouped: every weighted part on its own (11 objectives, time-to-target study) |
| `--parts 4 --grouping regroup` | crash; progress; effort; limits (time-to-target study) |
| `--parts 1` | everything in one objective: the MOO code path on the scalar reward; must equal TD3 (it does) |
| `--moo tasks` (framing B) | one objective per episode type: no conflict found (cosines +0.87 to +0.99), dropped |

Each group keeps the tuned weights of its parts, so the groups' natural sizes encode the tuned
priorities. The **untuned** test rescales them to equal shares (`--group-scale`).

## The vector critic

Each critic outputs one value per group, $Q_{\theta}(s,a) = (Q_1, \dots, Q_K)$, and each output
learns its own TD target:

$$
y_k = r_k + \gamma\,(1-d)\, Q'_{j^*,k}(s', \tilde a'), \qquad
j^* = \arg\min_{j \in \{1,2\}} \sum_k Q'_{j,k}(s', \tilde a')
$$

- $r_k$: group $k$'s reward on the step (the sum of its weighted parts); $\gamma = 0.99$; $d = 1$
  after a crash or landing, else 0; $s'$ the next state and $\tilde a'$ the smoothed target action,
  as in [TD3](07-td3.md#the-critic-update).
- $Q'_{j,k}$: output $k$ of target critic $j$ (the twins $j = 1, 2$); $j^*$ the twin whose outputs add
  up to the smaller total.

The twin with the smaller **summed** value supplies all $K$ targets, so the summed target equals
plain TD3's. The critic loss (`--total`) is

$$
\mathcal{L} = \operatorname{mean}_{\text{batch}}\Big[\Big(\sum_k e_k\Big)^2 + \text{total} \cdot \sum_k e_k^2\Big], \qquad e_k = Q_k(s, a) - y_k
$$

where $e_k$ is group $k$'s TD error (how far its value is from its target) and "total" the weight
of the per-group term. The first term, the **total-value term**, fits the summed value: it is
exactly TD3's loss on the sum of the groups. The second fits each group on its own. Passing
`--total T` turns the total-value term on and sets the second term's weight to $T$ (1 in every
current recipe); without `--total` only the per-group term is used. Without the total-value term
(fitting each part on its own) the C++ trainer learned far slower; with it the summed value stays
as accurate as TD3's. "No total term" on this page means that option is left out.

## The actor's gradients and the aggregator

The actor gets one loss per group, $L_k = -\operatorname{mean}_{\text{batch}} Q_{1,k}(s, \mu_\phi(s))$,
and one gradient per group, the rows of the [Jacobian](https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant)
$J = [g_1; \dots; g_K]$ (each $g_k$ has one entry per actor weight, 6,084 here). The Jacobian is
just the $K$ gradients stacked as the rows of one matrix; training with it instead of with one
summed gradient is what TorchJD calls *Jacobian descent*. An aggregator
turns $J$ into one update, usually through weights computed from the
[Gram matrix](https://en.wikipedia.org/wiki/Gram_matrix) $M = J J^\top$ (all pairwise dot
products):

$$
d = J^\top \mathbf{w} = \sum_k w_k\, g_k, \qquad \mathbf{w} = \text{aggregator}(M)
$$

Here $\phi$ are the actor's weights, $Q_{1,k}$ output $k$ of critic 1 and $g_k = \nabla_\phi L_k$ the
gradient of loss $k$; the optimizer steps against $d$, which lowers the losses and so raises the
values. $M_{ij} = g_i \cdot g_j$, $\mathbf{w} = (w_1, \dots, w_K)$ the weights and $d$ the combined
update that Adam then applies. On this page "$g_k$ points the way objective $k$ improves" means the
direction of that step.

With **sum** ($\mathbf{w} = \mathbf{1}$), $d$ is the gradient of the summed value: exactly TD3's
update in expectation. Any other aggregator re-weights or re-directs it. The code is
[`l2f/py/moo.py`](../l2f/py/moo.py), using [TorchJD](https://github.com/TorchJD/torchjd)
(Quinton and Rey, [arXiv 2406.16232](https://arxiv.org/abs/2406.16232)) with all-ones preference
vectors (a **preference vector** is a fixed weight per objective that some aggregators accept to
favour one objective over another; all ones means no preference).

```mermaid
flowchart TB
    subgraph F["Forward"]
        direction LR
        B["batch of 256 states"] --> A["actor μ(s)"] --> C["critic 1:<br/>Q₁ … Q_K"] --> L["K losses<br/>L_k = −mean Q_k"]
    end
    subgraph G["Combine"]
        direction LR
        J["Jacobian J<br/>(K × 6,084)"] --> M["Gram matrix<br/>M = J Jᵀ"] --> W["aggregator:<br/>weights w"] --> D["update d = Jᵀ w,<br/>Adam step"]
    end
    F --> G
```

## The aggregators

### Notation

Every aggregator below turns the $K$ objective gradients into one update. The symbols:

- $K$: the number of objectives (4 groups here; TorchJD calls it $m$); $n$: the number of actor
  weights (6,084).
- $g_k$: objective $k$'s gradient (a vector of $n$ numbers), the rows of the Jacobian $J$;
  $\lVert g_k \rVert$ its length; $g_i \cdot g_j$ a dot product; $\cos(g_i, g_j) = \frac{g_i \cdot g_j}{\lVert g_i \rVert \lVert g_j \rVert}$.
- $M = J J^\top$: the $K \times K$ Gram matrix, $M_{ij} = g_i \cdot g_j$.
- $\mathbf{w} = (w_1, \dots, w_K)$: the weights; $d = \sum_k w_k g_k$: the update; $\mathbf{1}$: the
  vector of $K$ ones.
- $\Delta = \{\mathbf{w} : w_k \ge 0, \sum_k w_k = 1\}$: the probability simplex (weights that are
  non-negative and add up to 1).
- $C = \{x : g_k \cdot x \ge 0 \text{ for every } k\}$: the **dual cone**
  ([dual cone](https://en.wikipedia.org/wiki/Dual_cone_and_polar_cone)), the updates that improve
  every objective at once, to first order (for a small enough step: a positive dot product
  $g_k \cdot x$ means a small step along $x$ improves objective $k$, ignoring curvature); $\Pi_C(x)$ the point of $C$ closest to $x$.
- $M = V \Lambda V^\top$: the [eigendecomposition](https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix)
  of $M$, eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots$ on the diagonal of $\Lambda$ and the
  matching eigenvectors $v_j$ (unit length, $K$ entries) as the columns of $V$; $r$ the number of
  eigenvalues above $10^{-10} \lambda_1$ (the gradients' rank). The unit vectors
  $u_j = J^\top v_j / \sqrt{\lambda_j}$ are the gradients' **principal directions** (left singular
  vectors, [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition)): the axes at right
  angles to each other along which the $K$ gradients spread, ordered from the strongest
  ($\lambda_1$) to the weakest. The rank $r$ is how many such axes the gradients really span.

### Used in this project

These ten are the choices of `train.py --agg` ([`moo.py`](../l2f/py/moo.py)), all TorchJD's, with
all-ones preference vectors where TorchJD has one (TorchJD's default is $1/K$, which only scales
the update).

**Sum** (plain TD3: linear scalarization, $\mathbf{w} = \mathbf{1}$) and **Mean** ($\mathbf{w} = \mathbf{1}/K$, the same direction, shorter):

$$
d_{\text{sum}} = \sum_k g_k, \qquad d_{\text{mean}} = \frac{1}{K} \sum_k g_k
$$

**PCGrad** ([Yu et al. 2020](https://arxiv.org/abs/2001.06782)): every gradient loses its component
along each gradient it conflicts with ([vector projection](https://en.wikipedia.org/wiki/Vector_projection)),
then they are added. For each $k$, start from $\tilde g_k = g_k$ and visit the other objectives $j$
in a random order:

$$
\text{if } \tilde g_k \cdot g_j < 0: \quad \tilde g_k \leftarrow \tilde g_k - \frac{\tilde g_k \cdot g_j}{\lVert g_j \rVert^2}\, g_j, \qquad\qquad d = \sum_k \tilde g_k
$$

$\tilde g_k$ is objective $k$'s modified gradient; it is projected against the original $g_j$.

**MGDA** ([Sener and Koltun 2018](https://arxiv.org/abs/1810.04650)): the shortest vector in the
convex hull of the gradients (every weighted average $\sum_k w_k g_k$ with $\mathbf{w} \in \Delta$),
the common descent direction; if it is 0 the point is **Pareto stationary**: no small step
improves every objective at once, so only trade-offs remain:

$$
\mathbf{w} = \arg\min_{\mathbf{w} \in \Delta} \Big\lVert \sum_k w_k g_k \Big\rVert^2
$$

TorchJD solves it with [Frank-Wolfe](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm),
an iterative method that moves $\mathbf{w}$ a little toward one corner of the simplex at a time (at
most 100 steps, stopping when a step changes $\mathbf{w}$ by less than $10^{-3}$).

**UPGrad** ([TorchJD paper](https://arxiv.org/abs/2406.16232)): project every gradient onto the dual
cone, then add ([quadratic programming](https://en.wikipedia.org/wiki/Quadratic_programming) solves
each projection); **DualProj** projects the sum instead, the smallest change to the sum that hurts no
objective:

$$
d_{\text{UPGrad}} = \sum_k \Pi_C(g_k), \qquad d_{\text{DualProj}} = \Pi_C\Big(\sum_k g_k\Big)
$$

**Aligned-MTL** ([Senushkin et al. 2023](https://arxiv.org/abs/2305.19000)): make the gradients'
principal components equally strong, all as strong as the weakest:

$$
\mathbf{w} = \sqrt{\lambda_r}\; V_r \Lambda_r^{-1/2} V_r^\top \mathbf{1}
$$

where $V_r$, $\Lambda_r$ keep the $r$ non-zero eigenpairs and $\lambda_r$ is the smallest of them.

**SVD-PGA** (principal gradient averaging; [whitening](https://en.wikipedia.org/wiki/Whitening_transformation)):
average the gradients' principal directions with equal weight, each turned to point "with" the
gradients:

$$
\mathbf{w} = \frac{1}{r} \sum_{j=1}^{r} \frac{o_j\, v_j}{\sqrt{\lambda_j}}, \qquad d = \frac{1}{r} \sum_{j=1}^{r} o_j\, u_j
$$

$o_j = \pm 1$ flips $v_j$ so that its positive entries carry most of its squared length. The $u_j$
are unit vectors at right angles, so $\lVert d \rVert = 1/\sqrt{r}$ whatever the gradients' sizes:
SVD-PGA ignores how large each objective's gradient is.

**OS-NMF-PGA** (orthogonal semi-non-negative matrix factorization, [NMF](https://en.wikipedia.org/wiki/Non-negative_matrix_factorization)):
like SVD-PGA, but the directions are fitted so that every gradient is a **non-negative**
combination of them:

$$
\min_{W, H} \big\lVert J^\top - W H \big\rVert^2 \ \text{ with } W^\top W = I,\ H \ge 0, \qquad d = \frac{1}{r} \sum_{j=1}^{r} W_{:,j}
$$

$W$ ($n \times r$) holds $r$ orthonormal directions as columns ($W^\top W = I$, the identity), $H$
($r \times K$) the non-negative coordinates of each gradient in them, and $\lVert \cdot \rVert$ the Frobenius norm (square root of the
sum of squared entries). TorchJD starts from SVD-PGA's directions and alternates $H = \max(0, W^\top J^\top)$
and the best orthonormal $W$ for that $H$, at most 30 times. The PGA aggregators come from
R. Khosrowshahi's TorchJD fork (branch `feat/pga-aggregators`).

**CAGrad** ([Liu et al. 2021](https://arxiv.org/abs/2110.14048); `--agg cagrad`, added 2026-11-27
for the critic study): among updates within a ball around the mean gradient $g_0 = \frac1K \sum_k g_k$,
take the one that improves the worst objective most:

$$
\max_{d}\ \min_k\ g_k \cdot d \quad \text{subject to} \quad \lVert d - g_0 \rVert \le c\, \lVert g_0 \rVert
$$

with $c = 0.5$ (the paper's default). Its solution is $d = g_0 + c\,\frac{\lVert g_0 \rVert}{\lVert g_u \rVert}\, g_u$,
$g_u = \sum_k u_k g_k$, where $\mathbf{u} \in \Delta$ minimizes $g_0 \cdot g_u + c \lVert g_0 \rVert \lVert g_u \rVert$
(TorchJD solves it with cvxpy). $c = 0$ gives the mean; a large $c$ approaches MGDA.

### Other TorchJD aggregators

Not used in training, but available in TorchJD and in the playground below. Six of them keep a
state between steps (marked ¹); the playground shows their first step from a fresh state. Two use
random draws (²).

How to read it: "Update" gives the formula with the symbols of the [notation](#notation); the
"Idea" column defines any new symbol and says what the method aims for.

| Aggregator | Update | Idea |
| --- | --- | --- |
| IMTL-G ([Liu et al. 2021](https://discovery.ucl.ac.uk/id/eprint/10120667/)) | $\mathbf{w} \propto M^{+} \mathbf{s}$, scaled so $\sum_k w_k = 1$ | $\mathbf{s} = (\lVert g_1 \rVert, \dots, \lVert g_K \rVert)$, $M^{+}$ the pseudo-inverse; $d$ makes the same projection onto every unit gradient $g_k / \lVert g_k \rVert$ ("impartial") |
| ConFIG ([Liu et al. 2024](https://arxiv.org/abs/2408.11104)) | $d = \big(\sum_k g_k \cdot u\big)\, u$ | $u$: the unit vector along $U^{+} \mathbf{1}$, where the rows of $U$ are the unit gradients; $u$ makes the same angle with every gradient, the length is the sum of the projections |
| Nash-MTL ¹ ([Navon et al. 2022](https://arxiv.org/abs/2202.01017)) | $w_k (M\mathbf{w})_k = 1$ for every $k$, $\mathbf{w} > 0$; then $\lVert d \rVert$ clipped to 1 | the Nash bargaining solution: each objective's improvement $g_k \cdot d = 1/w_k$; since $\lVert d \rVert^2 = K$ before the clip, the update always has length 1 |
| FairGrad ([Ban and Ji 2024](https://arxiv.org/abs/2402.15638)) | $(M\mathbf{w})_k = w_k^{-1/\alpha}$, $\mathbf{w} \ge 0$ | $\alpha$-fair allocation of improvement; $\alpha = 1$ is Nash-MTL before its clip, $\alpha \to 0$ the mean; playground default $\alpha = 1$ |
| GradVac ¹ ([Wang et al. 2021](https://arxiv.org/abs/2010.05874)) | PCGrad, but $\tilde g_k \leftarrow \tilde g_k + \omega\, g_j$ whenever $\cos(\tilde g_k, g_j) < \hat\phi_{kj}$ | $\hat\phi_{kj}$: a target cosine, the running average (rate $\beta = 0.5$) of past cosines; $\omega$ raises the cosine to exactly $\hat\phi_{kj}$. Its first step ($\hat\phi = 0$) equals PCGrad |
| GradDrop ² ([Chen et al. 2020](https://arxiv.org/abs/2010.06808)) | per weight $i$: keep only the positive or only the negative $g_{k,i}$, positive with probability $P_i$ | $P_i = \frac12 \big(1 + \sum_k g_{k,i} / \sum_k \lvert g_{k,i} \rvert\big)$, $g_{k,i}$ entry $i$ of $g_k$; $d_i$ adds the kept entries |
| Random ² ([Lin et al. 2021](https://arxiv.org/abs/2111.10603)) | $\mathbf{w} = \operatorname{softmax}(\mathbf{z})$, $\mathbf{z} \sim \mathcal{N}(0, I)$ | new random positive weights every step; $\operatorname{softmax}(z)_k = e^{z_k} / \sum_j e^{z_j}$ |
| Krum ([Blanchard et al. 2017](https://proceedings.neurips.cc/paper/2017/file/f4b9ec30ad9f68f89b29639786cb62ef-Paper.pdf)) | $d = g_{k^*}$, $k^*$ minimizing the sum of $\lVert g_k - g_j \rVert^2$ over its $K - f - 2$ nearest $g_j$ | for federated learning with $f$ faulty senders ($f = 0$ here); needs $K \ge f + 3$ |
| Trimmed mean ([Yin et al. 2018](https://proceedings.mlr.press/v80/yin18a/yin18a.pdf)) | per weight $i$: drop the $t$ largest and $t$ smallest $g_{k,i}$, average the rest | robust averaging ($t = 1$ here); needs $K \ge 2t + 1$ |
| ExcessMTL ¹ ([He et al. 2024](https://proceedings.mlr.press/v235/he24n.html)) | $\mathbf{w} \leftarrow \operatorname{softmax}(\log \mathbf{w} + \eta\, \mathbf{e})$, from $\mathbf{w} = \mathbf{1}/K$ | $e_k = \sum_i g_{k,i}^2 / \sqrt{G_{k,i} + 10^{-7}}$ estimates objective $k$'s excess risk ($G_{k,i}$: running sum of $g_{k,i}^2$; from the second step $e_k$ is divided by its first value); step size $\eta = 1$ |
| PCD ¹ ([TMLR 2026](https://openreview.net/forum?id=HT01yGHLEt)) | $\tilde d = \arg\min_d \frac12 \lVert d - \hat g_1 \rVert^2$ s.t. $\hat g_j \cdot d \ge \tau \lVert \hat g_j \rVert^2$ for $j \ge 2$; $d = \tilde d$ rescaled to $\lVert g_1 \rVert$ | objective 1 has priority; $\hat g_k = g_k / \sqrt{\hat v_k + 10^{-8}}$ with $\hat v_k$ a running average of $\lVert g_k \rVert^2$; every other objective gets at least a share $\tau = 0.02$ of the progress its own step would give |
| MoDo ¹ ([Chen et al., JMLR 2024](https://www.jmlr.org/papers/volume25/23-1287/23-1287.pdf)) | $\mathbf{w} \leftarrow \Pi_\Delta\big(\mathbf{w} - \gamma (M\mathbf{w} + \rho \mathbf{w})\big)$, from $\mathbf{1}/K$ | one projected-gradient step per update toward MGDA's weights; $\Pi_\Delta$ projects onto the simplex; $\gamma = 0.1$, $\rho = 0.1$; meant for $M = J_1 J_2^\top$ from two independent batches |
| SDMGrad ¹ ([Xiao et al. 2023](https://arxiv.org/abs/2305.18409)) | 20 momentum steps of projected gradient on $\min_{\mathbf{w} \in \Delta} \frac12 \lVert J^\top(\mathbf{w} + \lambda \mathbf{1}/K) \rVert^2$; weights $(\mathbf{w} + \lambda \mathbf{1}/K)/(1 + \lambda)$ | MGDA pulled toward the mean by $\lambda = 0.3$; meant for two independent batches |

Two more TorchJD pieces are not aggregators of their own: **Constant** applies fixed weights (moo.py's
`task_share` uses it, with each episode type's share of the buffer, framing B), and **CR-MOGM**
smooths any other method's weights over steps, $\mathbf{w}_t = \beta \mathbf{w}_{t-1} + (1 - \beta)\hat{\mathbf{w}}_t$,
so its first step equals the method it wraps.

<div data-widget="aggregator-playground" data-preset="opposed">

> **Interactive:** in the viewer, drag two or three gradients and see the update of every aggregator above (the 10 of this project and TorchJD's 13 others), which objectives it improves, and its weights. Every formula is checked against TorchJD by `documentation/tools/check_widgets.py`.

</div>

Things to try in the playground:

- **Big against small, opposed** (the default): the crash gradient is large, smoothing small and
  almost opposite. PCGrad and UPGrad add a large multiple of the small gradient (projecting the
  big one off the small one adds $\lVert g_{\text{big}} \rVert \lvert\cos\rvert / \lVert g_{\text{small}} \rVert$
  small gradients, with $\cos$ the cosine between the two). This is how UPGrad raised the smoothing
  weight to 7-18 times and made policies too careful to fly in the first rounds.
- **Aligned:** every method agrees on the direction; the balancing ones (Aligned-MTL, the PGA
  aggregators, IMTL-G, Nash-MTL) still change the length and tilt the direction toward the smaller
  gradient.
- **Scale:** drag one gradient longer. Sum, PCGrad, UPGrad and DualProj follow the larger
  gradient; SVD-PGA, OS-NMF-PGA, Aligned-MTL, Nash-MTL and ConFIG barely change. That is the
  "scales encode priorities" problem below.
- **Directions only:** Adam mostly cares about direction, so compare the arrows' angles.

> [!NOTE]
> TorchJD's Nash-MTL solver (cvxpy with ECOS) did not solve its own equation in 53 of 303 random
> test cases, most with strongly opposed gradients (cosine below about −0.6); it then returns its
> previous weights (all ones at the first step). The playground shows the exact solution, so it can
> differ from TorchJD there. FairGrad's solver (scipy) missed in 42 of the 303 cases.

## Measuring conflict

How to read it: each measure of conflict between the groups' gradients, its formula (symbols as in
the [notation](#notation); $a$, $b$ name two objectives) and what its value means.

| Measure | Formula | Meaning |
| --- | --- | --- |
| Pairwise cosine | $\cos(g_a, g_b) = \dfrac{g_a \cdot g_b}{\lVert g_a \rVert \lVert g_b \rVert}$ | below 0: the two objectives want opposite changes ([cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity)) |
| Share of updates opposed | fraction of logged updates with $\cos < 0$ | how often a pair conflicts |
| Sum hurts a group | fraction with $g_k \cdot \sum_j g_j < 0$ | the plain sum would make group $k$ worse; only then can DualProj change anything |
| Cancellation | $\lVert \sum_k g_k \rVert / \sum_k \lVert g_k \rVert$ | 1: all agree; near 0: they cancel |
| Norms | $\lVert g_k \rVert$ | which objective dominates the sum |

Every 50 actor updates the trainer logs norms, cosines, aggregator weights and a check
$\lVert J^\top \mathbf{w} - d \rVert / \lVert d \rVert$ (must be about $10^{-7}$) to
`logs/train_moo_*.csv`; `l2f/py/moo_report.py` summarizes them. **A conflict measurement is only as
good as the critic it comes from**: `l2f/sim/critic_snapshot.py` measures the critic itself on 1,024
states from the buffer:

- **group-value correlation**: the correlation between two groups' values $Q_k(s, \mu(s))$ across
  the states (1: one is a scaled copy of the other);
- **top share**: the largest eigenvalue of the covariance matrix of the $K$ group values divided by
  the sum of all of them, the share of their variation along one direction (1.0: all $K$ values are
  copies of one);
- **fit $R^2$** per group: $1 - \sum (Q_k - y_k)^2 / \sum (y_k - \bar y_k)^2$, how much of the
  variation of its TD target $y_k$ the group's value explains (1: perfect; $\bar y_k$ is the mean);
- since 2026-11-27 also **Monte Carlo returns** (each group's discounted reward actually collected
  along the stored trajectories: what the values should look like), **dead units** (hidden units
  whose input is beyond ±3 on at least 99% of the states, where FAST_TANH passes no gradient) and
  the **feature srank** (the fewest singular values of the last hidden layer's outputs that hold 99%
  of their sum: how many independent features the critic really uses;
  [Kumar et al. 2021](https://arxiv.org/abs/2010.14498)).

That tool found the problem of the next section.

## Critic designs

All designs train the same groups with the same targets; they differ in what is shared. Two
words describe them: the **trunk** (or body) is the stack of hidden layers that turns the input
into features; a **head** is an output unit (or small last layer) that reads those features and
produces one group's value $Q_k$. A shared critic has one trunk and $K$ heads; a split critic has
$K$ complete networks, each with its own trunk and one head.

<div data-widget="network" data-net="critic-designs">

> **Critic designs:** (1) shared trunk: one 64-64 network with 4 output heads, 6,724 parameters; with `--head-scale` the heads are multiplied by 1/4. (2) towers (`--critic-towers`): a shared first layer, then one 64-unit second layer and head per group, 19,204 parameters. (3) split (`--split-critic`): one separate 64-64 network per group, 4 × 6,529 = 26,116 parameters (16-16 per group: 3,460). TD3's scalar critic has 6,529. Open the viewer for the drawing.

</div>

### Shared and unscaled: the total moves too fast

With heads $Q_k = v_k^\top h(s,a) + b_k$ on a shared body $h$, the total-error term gives every head
the same correction. Adam moves each head's weights about one learning rate per step regardless of
the gradient's size, so the **total moves about $K$ times as far** per update as TD3's single
head, and four random heads start with about $\sqrt{4} = 2$ times the spread. Measured on 20 fresh
critics:

How to read it: "Starting spread" is the standard deviation, over states, of the summed value of a
freshly initialized critic; "Distance … per update" how far the summed value moves in one critic
update, on average over states (both in reward units). The factor in brackets compares with TD3.

| Critic | Starting spread of the total | Distance the total moves per update |
| --- | --- | --- |
| TD3, 1 head | 0.137 | 0.0285 |
| MOO, 4 heads | 0.281 (2.1×) | 0.0646 (2.3×) |
| MOO, 4 heads, head-scaled | 0.137 | 0.0266 |

Effectively a critic learning rate more than twice TD3's, on the value the actor follows: MOO sum
trailed TD3 (8 seeds: 6.8 against 6.0 cm, 2.9 against 1.4% crashes). The group values themselves
were distinct and well fitted ($R^2$ 0.90-1.00).

### Shared and head-scaled: the groups collapse

`--head-scale` multiplies the outputs by $1/K$ and the initial output weights by $\sqrt K$, so the
total starts and moves exactly like TD3's. But it changes the balance between the two kinds of
weights. Adam still moves a head's own weights $v_k$ about one learning rate per step, and the
$1/K$ factor shrinks the effect on $Q_k$: **each group's own output learns $K$ times slower**. The
shared body moves all outputs at once at full speed. So the loss falls fastest through the shared
body, which fits the total (dominated by the large crash and safety terms), and the four outputs
become scaled copies of one value.

How to read it: measured with `critic_snapshot.py` at the given training step; the correlation and
top share as defined [above](#measuring-conflict) (near 1: the groups are copies), and the fit $R^2$
of each group's value to its own TD target (near 1: well fitted).

| Critic | Step | Correlation between group values | Share of variance along one direction | Fit $R^2$ time / precision / efficiency / safety |
| --- | --- | --- | --- | --- |
| shared, unscaled | 1.2M | +0.67 to +0.98 | 0.893 | 1.00 / 1.00 / 0.98 / 1.00 |
| shared, head-scaled | 200k | **+0.99 to +1.00** | 0.996 | 0.80 / 0.80 / 0.81 / 0.73 |
| shared, head-scaled, untuned reward | 1.2M | **+1.00** | **1.000** | 0.92 / 0.88 / 0.65 / **0.49** |
| **split** | 1.2M | **+0.29 to +0.68** | **0.859** | **0.98 / 1.00 / 0.98 / 0.99** |

The groups' own per-step rewards are nearly uncorrelated (−0.39 to +0.16), so the values have no
reason to be copies. With copies, every $g_k$ points the same way, the aggregators see no conflict
and reduce to the sum. Every head-scaled result (Studies 7-8) is therefore uninformative about
aggregation.

### Split: one network per group

`--split-critic` gives each group its own 64-64 network, no shared layers; two twins, so 8 critic
networks plus targets, against TD3's 2. A group's features serve only its own value: nothing can
merge the groups, and no large group crowds out a small one. Distinct, well-fitted values, and the
**real conflict** shows up.

How to read it: for each pair of groups, the share of logged actor updates (MOO sum, last 0.6M
steps) in which their gradients point in opposite directions (cosine below 0); in brackets the mean
cosine on the split critic. Noise alone would give about 50% and a mean cosine near 0.

| Pair | Shared, head-scaled | Shared, unscaled | **Split** |
| --- | --- | --- | --- |
| precision-efficiency | 2% | 47% | **82%** (mean cosine −0.41) |
| precision-safety | 16% | 46% | **76%** (−0.30) |
| time-precision | 1% | 38% | **68%** (−0.19) |
| time-safety | 10% | 2% | **57%** (−0.08) |
| efficiency-safety | 41% | 17% | 43% (+0.08) |
| time-efficiency | 15% | 6% | 39% (+0.12) |

Holding the exact target costs effort and smoothness (precision-efficiency), and fights speed and
caution. This is the first setup in which the aggregators have real conflict to resolve.

### Repairing a shared critic: no fix works

Question (2026-11-25 to 27): can a shared critic (one 64-64 trunk, 4 group heads) be repaired, so
that separate networks are not needed? Over 40 arms, 2 seeds each unless noted, OS-NMF-PGA or
SVD-PGA in the actor, the [time 0.5 recipe](10-waypoints.md#the-time-cost) (crash 400, Huber cap,
20% short waypoints, time cost 0.5); tested in the "simopts" world (the test simulator with the
recipe's drag, motor-lag range and gain wander on; the "plain" world has them off) with 6 ms of
delay. References in that test: variant E 5.2 cm circle and 0.6%
crashes; split critic 4.5 cm and 2.4%; plain shared critic 9.1 cm and 4.5%. Record:
[moo_findings.md section 14](../l2f/docs/moo_findings.md#14-finding-10-no-fix-makes-a-shared-critic-work-2026-11-2527).

**The collapse is real.** Seed 70 at 2M steps, measured with `critic_snapshot.py`:

How to read it: "Group-value correlation" is the range over the 6 pairs of groups of the
correlation between the critic's values; "True return correlation" the same for the Monte Carlo
returns actually collected (what the values should be); "Dead layer-2 units" the share of the
second hidden layer's units that pass no gradient; "Feature srank" the effective number of features
(of 64; per network for the split critic). All [defined above](#measuring-conflict).

| Critic | Group-value correlation | True return correlation | Dead layer-2 units | Feature srank |
| --- | --- | --- | --- | --- |
| Shared (with the total term) | +0.89 to +0.99 | −0.19 to +0.19 | 39% | 11 of 64 |
| Split | +0.48 to +0.72 | −0.06 to +0.22 | 18% | 38 / 5 / 13 / 3 |

The true group returns are nearly uncorrelated, so the shared critic's near-copies are an
estimation error, and its TD targets inherit it: each head is trained toward targets computed by
the same collapsed critic, so the error feeds itself. This is a form of *TD rank collapse*
([Kumar et al. 2021](https://arxiv.org/abs/2010.14498)): bootstrapped training tends to squeeze a
network's features into a few directions, measured by the srank. A collapsed critic gives near-parallel actor
gradients (mean cosine +0.72 to +0.81); OS-NMF-PGA then gives time weights of 21-35 and negative
weights to the other groups. (At 1.2M the unscaled shared critic of the table above still looked
distinct; by 2M it has collapsed too.)

**What was tried.**

How to read it: each approach, the number of arms (settings) tried, and the result: crashes are the
share of test episodes that crashed (the split critic's reference is 2.4%), circle the tracking
error.

| Approach | Arms | Result |
| --- | --- | --- |
| MOO inside the critic (`--critic-agg`): UPGrad, SVD-PGA, OS-NMF-PGA, Aligned-MTL, PCGrad, CAGrad on the shared layers; total term on or off; head scaling | 17 | all worse: 8-95% crashes; the PGA aggregators worst (they ignore gradient size and starve safety); CAGrad tracks best (7.1 cm) but crashes 12%; `--critic-agg sum` flies like the plain critic, so the code path is right |
| Normalization: `--norm` (once, by reward RMS), `--critic-norm` (running TD-error RMS), `--critic-norm-by target` (running target std, close to [PopArt](https://arxiv.org/abs/1602.07714)); RMS is the root mean square $\sqrt{\operatorname{mean}(x^2)}$, a typical size; dividing by it puts every group on the same scale | 12 | `--norm` reversed the size gap (55% crashes with sum); the other two removed the collapse (distinct values, $R^2$ 0.97-0.99) but crashed 18-56% |
| No total-value term | 2 | shared 39%, split 41.5%: the term is essential for both critics |
| Wider shared critic: 142 units (25,990 parameters, the split critic's size) | 1 | still collapses (correlation 0.75-0.97), 6.6% |
| Towers (`--critic-towers`): shared first layer, own second layer per group (19,204 parameters), 6 seeds | 1 | 7.0 cm, 8.9% on seeds 72-75; seed 71 learned to crash |
| [LayerNorm](https://arxiv.org/abs/1607.06450) before FAST_TANH (`--critic-layer-norm`): rescales each layer's inputs to mean 0 and spread 1 per state, then applies a learned gain | 1 | no dead units at 120k, 42% at 2M (its gain grew); 16% crashes, 19 cm |
| Crash penalty split across groups (`--crash-split`, by the groups' shares of future cost) | 4 | with the total term: collapse 0.97-1.00, 18% crashes; without it 34% (against 39%); with target normalization 21% (against 28%); on the split critic 4.0% (against 2.4%) |

Why it fails:

- Safety's crash penalty makes its critic gradients 100-3,000 times the time group's, so safety
  shapes the shared features; the other heads can only read those features, and bootstrapping
  pulls them into copies.
- Every rebalancing that stops safety dominating (aggregation, normalization, LayerNorm) degrades
  the crash value and how it changes with the action, and the policy crashes. Accurate values
  ($R^2$ 0.99) do not imply accurate action-gradients, which is all the actor uses
  ([Silver et al. 2014](https://proceedings.mlr.press/v32/silver14.html);
  [D'Oro and Jaśkowski 2020](https://arxiv.org/abs/2004.14309)).
- The total-value term keeps the summed value accurate; without it both critics crash about 40%. It
  also gives every head the same push from the total error, which helps shared heads collapse.
- Time, precision and efficiency are pure costs, so each of them gains from a crash: after a
  crash they stop paying, and the crash penalty is booked to safety only. Each of these three
  values therefore says "end the episode early" (a **per-objective termination bias**), and only
  the total-value term and the safety value hold against it. Splitting the crash penalty across the
  groups (`--crash-split`) fixed that in the reward but helped only a little.

The literature review ([`reports/Shared critic collapse and reward design.md`](../reports/Shared%20critic%20collapse%20and%20reward%20design.md),
with its update section) finds this near-copy collapse of separately supervised reward heads in an
off-policy TD critic, its effect on actor-side aggregators and the parameter-matched control
unreported so far.

### How small can split critics be?

Split critics with narrower networks (`--split-critic --critic-hidden W`), OS-NMF-PGA, total term,
8 seeds (70-77), simopts world, 6 ms. Record:
[moo_findings.md section 15](../l2f/docs/moo_findings.md#15-finding-11-separate-critics-work-at-half-the-shared-critics-size);
statistics in [`results/critic_arch/`](../l2f/docs/results/critic_arch/stats_width_simopts_6ms.csv).

How to read it: "Parameters" counts one critic (both twins have one each); "vs shared" compares it
with the shared 4-head critic (6,724). "Circle" and "Uneven" are the median tracking errors on the
test circle, clean and with per-motor mismatch; "Crashed" the share of test episodes that crashed;
"10 cm arrival" the share of 0.5 m and 0.8 m waypoint jumps after which the drone got within 10 cm
of the target (3.5 s legs); "Jitter" the motor-command spread in hover. Lower is better except for
arrival. Bold: best of the column.

| Critic | Parameters | vs shared | Circle | Uneven | Crashed | 10 cm arrival 0.5 / 0.8 m | Jitter |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Variant E (scalar critic) | 6,529 | 0.97× | 6.3 cm | 10.3 cm | **1.3%** | 79.5 / 69% | 0.088 |
| Split 64-64 | 26,116 | 3.9× | **4.5 cm** | 10.4 cm | 2.3% | 79.5 / 73% | 0.080 |
| Split 32-32 | 8,964 | 1.33× | 4.8 cm | 10.7 cm | 2.4% | 76.5 / 70% | 0.082 |
| Split 24-24 | 5,956 | 0.89× | 5.5 cm | 11.3 cm | 4.0% | 71 / 64% | 0.079 |
| **Split 16-16** | **3,460** | **0.51×** | 5.0 cm | **10.2 cm** | 3.3% | 79 / **73.5%** | **0.078** |

(8-8, 1,476 parameters, 2 seeds: jitter 0.157, 6.6% crashes and worse waypoints: too small.)

- 32 and 16 do not differ significantly from 64 on any metric; 24 is worse on waypoint arrival
  before the correction only ($p = 0.016$), and with 16 better than 24 that is seed noise.
- Against variant E, the 64-wide split critic's faster waypoint arrival (0.5 m: 1.45 against
  1.71 s; 0.8 m: 1.59 against 1.96 s) and smoother motors on the 12 ms test (jitter 0.085 against
  0.118) survive the Holm correction; its better circle and slightly more crashes are not
  significant at 8 seeds.
- **So it is the sharing, not the size:** a shared critic at the split critic's size collapses,
  while separate critics at half the shared critic's size work. The deployed actor has the same
  6,084 parameters in every case.

## Results

### On the shared critic: no aggregator beats the sum

How to read it: each round of aggregator studies on a shared critic, what it compared, and what came
out; "crashes" are shares of test episodes.

| Round | Setup | Outcome |
| --- | --- | --- |
| C++, 8 parts, with survival bonus (2026-11-18) | sum, Aligned-MTL, OS-NMF-PGA, SVD-PGA, UPGrad | none beats sum; UPGrad 66% crashes (it raised the action-rate weight 7-18×) |
| PyTorch, no bonus, 8 parts and 3 groups (2026-11-22) | 7 aggregators, 2 seeds | none beats sum; DualProj on 3 groups ties it; PCGrad and UPGrad on 8 parts collapse |
| Sensor path, 3 groups, 8 seeds | TD3, sum, DualProj | no method better; DualProj behind TD3 with uneven motors |
| Time-to-target (2026-11-23) | 4 groups, ungrouped, regrouped | every arm crashed: the reward paid for crashing ([Waypoints](10-waypoints.md)) |
| Study 5 (time 0.5 recipe, 4 groups, 4 seeds) | 6 aggregators | no MOO arm beats TD3; UPGrad 50.6% crashes; balancing aggregators 13-14% |
| Study 6 (8 seeds) | DualProj, critic loss, delayed start | DualProj's 4-seed lead was noise; UPGrad started at 1.2M does not collapse but adds nothing |
| Study 7 | head scaling | MOO sum level with TD3, but the groups collapse (found in Study 9) |
| Study 8 (untuned, equal shares) | TD3 and 6 aggregators | untuned TD3 far behind tuned; aggregators no help; gradients parallel because of the collapse |

### Why the aggregators did not help on the shared critic

1. **The groups' scales encode priorities.** The tuned weights make safety's gradient about 10
   times time's. Aligned-MTL, SVD-PGA and OS-NMF-PGA equalize the groups: they gave time 16-36
   times its weight and **negative weights** to precision and safety, pushing the policy against
   crash avoidance (13-14% crashes). They are designed for objectives whose scales are arbitrary.
2. **Most early conflict is the healthy one of learning not to crash.** In the first 0.8M steps
   the crash term opposes the small costs in 63-80% of updates, and it should win. UPGrad kept
   boosting the small groups (efficiency up to 6.3 times) and two of four seeds collapsed;
   started at 1.2M it did not.
3. **A trade-off is not interference.** *Interference* is when shared parameters make one
   objective's update damage another although a better update for both exists; that is what
   aggregators are built to fix. Late in training
   the conflict is a real trade-off (precise hovering costs effort); an aggregator can only move
   the result to another point on it.
4. **The MOO base was weaker than TD3** (the 2.3× critic step), so even a neutral aggregator could
   not win.
5. **Adam reduces what reweighting can do:** rescaling barely matters, only redirection does.

Mechanisms 1-3 still describe the aggregators correctly; the premise that the task had little
conflict was the critic's fault (Study 9).

### On split critics: the aggregators beat the sum

`ablation_split_agg.txt` and `_confirm.txt`, 8 seeds per arm, time 0.5 recipe with E's tuned
weights; mission test 12 ms; waypoints 3.5 s legs.

How to read it: medians over 8 seeds and the 9 checkpoints from 1.2M to 2.0M. "Circle" and "Uneven
motors" are the 3D tracking errors on the test circle, clean and with per-motor mismatch; "Crashed"
the share of test episodes that crashed; "Crash-free checkpoints" how many of the 72 tested
checkpoints (8 seeds × 9) never crashed; "Jitter" the motor-command spread in hover; "10 cm arrival"
the share of 0.5 m and 0.8 m waypoint jumps after which the drone got within 10 cm, with the median
time to get there (0.5 m jumps) in brackets. Lower is better except for crash-free checkpoints and
arrival. Bold: best of the column.

| Arm | Circle | Uneven motors | Crashed | Crash-free checkpoints | Jitter | 10 cm arrival 0.5 / 0.8 m (time) |
| --- | --- | --- | --- | --- | --- | --- |
| **td3 (variant E)** | 6.0 cm | **9.7 cm** | **1.4%** | **18/72** | 0.121 | 79.5 / 69.0% (1.73 s) |
| sum | 5.0 cm | 11.2 cm | 4.5% | 7/72 | **0.065** | 78.0 / 71.5% (1.55 s) |
| DualProj | 5.3 cm | 11.3 cm | 3.9% | 9/72 | 0.066 | 77.0 / 68.0% (1.60 s) |
| UPGrad | 5.0 cm | 10.1 cm | 2.7% | 7/72 | 0.069 | **84.0 / 76.5%** (1.54 s) |
| Aligned-MTL | 5.0 cm | 10.4 cm | 2.4% | 17/72 | 0.079 | 82.5 / 76.0% (**1.48 s**) |
| **SVD-PGA** | 4.9 cm | 10.4 cm | 1.7% | 14/72 | 0.106 | 83.5 / 76.0% (1.53 s) |
| OS-NMF-PGA | **4.5 cm** | 10.2 cm | 2.5% | 16/72 | 0.081 | 79.5 / 73.0% (**1.48 s**) |

- Every reweighting aggregator crashes less than the sum on the same critic and reward (1.7-2.7%
  against 4.5%) and handles uneven motors better. DualProj, whose weights stay at 1, does not.
- SVD-PGA against variant E: better circle (4.9 against 6.0 cm) and waypoints, level on crashes
  and uneven motors (within seed spread), rougher than the sum.
- **How SVD-PGA gets there:** it gives efficiency (smoothing) only about 6% of the step, against
  24% for the sum, and about a quarter each to time, precision and safety. That trade-off was not
  tuned by hand.

How to read it: "Median weights" are the $w_k$ the aggregator chose (median over the logged updates
of the last 0.6M steps; the sum always uses 1); "Share of the step" is the fraction of the update
that comes from each group's weighted gradient $w_k g_k$, so it also reflects the groups' different
gradient sizes (medians over the same updates, so a row need not add up to exactly 1).

| Aggregator | Median weights time / precision / efficiency / safety | Share of the step |
| --- | --- | --- |
| DualProj | 1 / 1 / 1 / 1 | 0.16 / 0.36 / 0.24 / 0.21 |
| UPGrad | 1.46 / 1.84 / 1.22 / 3.75 | 0.17 / 0.32 / 0.22 / 0.29 |
| Aligned-MTL | 0.55 / 0.38 / 0.16 / 0.95 | 0.27 / 0.28 / 0.15 / 0.30 |
| SVD-PGA | 0.36 / 0.21 / 0.03 / 0.46 | 0.28 / 0.24 / 0.06 / 0.26 |
| OS-NMF-PGA | 0.37 / 0.22 / 0.06 / 0.52 | 0.28 / 0.29 / 0.10 / 0.28 |

Per-seed crash rates (plain world, 12 ms, seeds 70-77), from
[`l2f/docs/results/split_agg/per_seed_8seeds.csv`](../l2f/docs/results/split_agg/per_seed_8seeds.csv):

<div data-widget="seed-compare" data-metric="crashed episodes (%)" data-a="td3" data-b="SVD-PGA" data-arms="td3:0.5,0.6,1.9,0.3,4.1,1.2,0.8,2.3;sum:2.0,3.1,4.9,3.0,1.6,9.7,9.7,1.9;DualProj:2.2,12.6,2.6,2.2,3.1,3.9,1.2,3.5;UPGrad:4.1,2.5,3.6,4.8,1.6,1.8,2.1,1.1;Aligned-MTL:5.7,1.9,1.7,1.3,2.1,2.1,2.4,2.4;SVD-PGA:1.2,3.4,1.0,1.2,1.3,1.4,2.0,1.9;OS-NMF-PGA:1.4,3.8,2.8,1.9,1.7,2.7,2.8,2.7">

> **Interactive:** in the viewer, compare any two arms seed by seed with a bootstrap interval and an exact Mann-Whitney test.

</div>

And the per-seed hover jitter, the one difference that survives a correction for 48 comparisons:

<div data-widget="seed-compare" data-metric="hover jitter" data-a="td3" data-b="sum" data-arms="td3:0.108,0.127,0.130,0.127,0.117,0.119,0.118,0.114;sum:0.070,0.072,0.059,0.060,0.082,0.052,0.068,0.054;DualProj:0.069,0.070,0.058,0.062,0.071,0.063,0.071,0.056;UPGrad:0.065,0.069,0.061,0.080,0.061,0.079,0.071,0.065;Aligned-MTL:0.064,0.080,0.076,0.072,0.097,0.084,0.086,0.073;SVD-PGA:0.095,0.107,0.113,0.091,0.147,0.094,0.108,0.113;OS-NMF-PGA:0.077,0.077,0.068,0.117,0.094,0.102,0.074,0.100">

> **Interactive:** in the viewer, the same comparison for hover jitter.

</div>

What the statistics support ([`study_stats.py`](../l2f/sim/study_stats.py), Holm correction over
48 comparisons per baseline; [next_steps.md](../l2f/docs/next_steps.md)). With 48 tests, a few
will look significant at $p < 0.05$ by chance alone; the
[Holm correction](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method) raises each
$p$-value to account for that, so a result that "holds after correction" is unlikely to be luck:

- **Holds after correction:** sum, DualProj, UPGrad and Aligned-MTL have smoother motor commands
  than variant E (jitter 0.066-0.078 against 0.118).
- **p < 0.05 before correction only:** every MOO arm reaches waypoints 0.15-0.37 s sooner;
  SVD-PGA crashes less than sum (p = 0.018); sum crashes more than variant E.
- **No clear difference:** circle error of any arm against variant E (the 95% interval is about
  ±2 cm with 8 seeds); SVD-PGA's crash rate against variant E (p = 0.34).

### In flight

On 2026-11-25 one checkpoint per method flew the same missions (28 flights). Every aggregator
except Aligned-MTL beat variant E on the circle and the fast circle; OS-NMF-PGA was the calmest
and most precise at low speed, SVD-PGA the most accurate at speed and on big jumps; the sum
rocked hardest (tilt RMS 18-21°); Aligned-MTL rocked ±40° and crashed. Details:
[Firmware and flights](11-flight.md#2026-11-25-seven-methods-28-flights).

## What is not shown yet

- **That aggregation replaces tuning.** Every group still holds E's tuned weights. The fair test,
  the untuned reward on split critics against tuned variant E, has not been run.
- **That it is more than a reweighting.** TD3 with its smoothing weight reduced to SVD-PGA's
  effective share might match it; one TD3 arm would tell.
- **Critic size, partly answered.** Split critics of 16-16 units (half the shared critic's size)
  work as well as 64-64 ([above](#how-small-can-split-critics-be)); variant E with a critic of
  matched size, and the aggregator comparison on the 16-wide split critic, have not been run.
- **Why the sum crashes more on split critics than TD3** (4.5 against 1.4%): possibly failure 1
  above (the total moving faster), not measured on the split critic.
- **Significance** beyond jitter, which needs 12-16 seeds for 1-2 cm claims.

The literature review in [`reports/`](../reports/MOO%20quadrotor%20RL%20novelty%20review.md)
judges the shared-critic diagnosis (step size and head collapse) and the controlled
shared-against-separate conflict measurement as the most novel parts, and recommends presenting
the aggregator result as "matching hand-tuned performance without a weight search", with
controls (per-head normalization, matched learning rates, a tuned linear-scalarization sweep).
Per-head normalization and wider shared critics have since been tried and failed
([above](#repairing-a-shared-critic-no-fix-works)); the reviewer controls still open are variant E
with a critic of matched size and the SAC-D recipe on the shared critic (SAC-D,
[MacGlashan et al. 2022](https://arxiv.org/abs/2206.13901), is a SAC variant with one critic head per
reward component; its recipe divides the trunk gradients by the number of heads and uses CAGrad in
the critic)
([next_steps.md](../l2f/docs/next_steps.md)).

## Running it

```bash
B=l2f/learning_to_fly/build_py_E_nb200/src
python3 l2f/py/train.py --build $B --variant E --seed 70 \
  --moo parts --parts 4 --total 1 --split-critic --agg svd_pga \
  --env L2F_OMEGA_CRASH=34.9 --env L2F_CRASH_PENALTY_OVERRIDE=400 ...
python3 l2f/py/moo_report.py logs/train_moo_*.csv        # conflict summary
python3 l2f/sim/critic_snapshot.py --out snap.json --at 200000 1200000 -- --seed 70 --moo parts ...
```

The full recipe is in the study files (`l2f/sim/ablation_split_agg.txt`); see
[How-to](14-howto.md#run-a-study).

How to read it: the critic options of `train.py` (with `--moo parts`), all off by default; with
them off, runs are bit-identical to the code before they were added.

| Option | Effect |
| --- | --- |
| `--total T` | weight of the per-group term in the critic loss ([above](#the-vector-critic)); 1 in every current recipe |
| `--split-critic` | one separate critic network per group |
| `--critic-hidden W` | hidden width of the shared critic, or of each split network (default 64) |
| `--critic-towers` | shared first layer, one second layer and head per group |
| `--head-scale` | shared critic: outputs × $1/K$, initial output weights × $\sqrt K$ |
| `--critic-agg AGG` | shared critic: combine the per-group critic-loss gradients on the shared layers with aggregator AGG (sum = the plain loss) |
| `--critic-norm`, `--critic-norm-by error/target` | with `--critic-agg`: divide each group's TD error by its running RMS, or by the running std of its TD targets |
| `--critic-layer-norm` | LayerNorm before each hidden activation of the critic |
| `--crash-split` | split the crash penalty across the 4 groups instead of giving it all to safety |
| `--norm` | rescale each group once, by its reward RMS, when critic training starts |
| `--agg-start STEP` | use the plain sum until STEP, then `--agg` (actor and critic) |
| `--group-scale "time=a,..."` | multiply each group's reward by a factor (the untuned reward) |
