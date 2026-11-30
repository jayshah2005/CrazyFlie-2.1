<!-- group: The system | reviewed: 2026-11-29 -->
# Reward

The reward is the only description of the task the policy ever gets, and in this project it has
been the source of most failures. This page lists every term, shows how the weights change during
training, and explains the problem that shaped most of the recent work: with every reward a cost,
**crashing can be the best choice**.

## The formula

On every step that does not end the episode:

$$
r_t = -\,s \sum_{k} w_k\, c_k(s_t, a_t, s_{t+1}) \;+\; b
$$

On the step that ends it: $r_t = -P$ for a crash, or the **landing payout** for a landing (the
motors cut near the floor at the end of a landing). The payout is $b/(1-\gamma)$, the bonuses the
drone would have collected by flying on, so landing does not cost it the bonuses it gives up; with
$b = 0$ it is 0 ([`brushless.h`](../l2f/learning_to_fly/include/learning_to_fly/simulator/parameters/reward_functions/brushless.h)).

- $r_t$: the reward of step $t$; $s_t$, $a_t$, $s_{t+1}$: the state, the action and the next state.
- $k$: numbers the cost terms; the sum runs over all of them.
- $c_k$: the cost terms below, all $\ge 0$.
- $w_k$: their weights (some change during training).
- $s = 0.5$: overall scale.
- $b$: survival bonus per flying step. The paper uses 2; **this project uses 0** since
  2026-11-22.
- $P$: crash penalty. 200 in the build (`-DL2F_CRASH_PENALTY=200`); **400 in current runs**
  (`L2F_CRASH_PENALTY_OVERRIDE=400`).

Sources: [`squared.h`](../l2f/learning_to_fly/include/learning_to_fly/simulator/parameters/reward_functions/squared.h)
(the terms) and [`brushless.h`](../l2f/learning_to_fly/include/learning_to_fly/simulator/parameters/reward_functions/brushless.h)
(the weights).

## Every cost term

How to read it: "Cost $c_k$" is the formula of one term, "Units" the units of that formula (so the
weight converts them), "Weight: start → final" the weight $w_k$ at the start of training and after
the curriculum (one number: constant). Here $\mathbf{p}$, $\mathbf{v}$ are the drone's position and
velocity and $\mathbf{p}_{\text{target}}$, $\mathbf{v}_{\text{target}}$ the target's; $q_w$ is the
scalar part of the attitude quaternion; $\boldsymbol\omega_t$ the angular velocity at step $t$;
$\Delta t = 0.01$ s; $\mathbf{a}_t$ the 4 motor commands at step $t$; $v_z$ the vertical speed.

| Term | Cost $c_k$ | Units | Weight: start → final | Purpose |
| --- | --- | --- | --- | --- |
| position | $\lVert \mathbf{p} - \mathbf{p}_{\text{target}} \rVert^2$ | m² | 5 → 40 | be at the target |
| orientation | $1 - q_w^2 = \sin^2(\theta/2)$, $\theta$ = rotation away from level at yaw 0 | – | 5 | stay level and face yaw 0 |
| linear velocity | $\lVert \mathbf{v} - \mathbf{v}_{\text{target}} \rVert^2$ | m²/s² | 0.01 → 1 | match the target's motion, damp |
| angular acceleration | $\lVert (\boldsymbol\omega_{t+1} - \boldsymbol\omega_t)/\Delta t \rVert^2$ | rad²/s⁴ | 2e-4 | no jerky rotation (the chatter fix) |
| action | $\lVert \mathbf{a} - a_{\text{hover}} \rVert^2$, $a_{\text{hover}} = 0.288$ | – | 0.01 → 1 | do not waste thrust |
| action rate | $\lVert \mathbf{a}_t - \mathbf{a}_{t-1} \rVert^2$ | – | 1 | smooth commands |
| landing speed | $v_z^2$ when within 10 cm of the floor and sinking | m²/s² | 5 | gentle touchdown |
| zig-zag (option) | $\lVert \mathbf{a}_t - 2\mathbf{a}_{t-1} + \mathbf{a}_{t-2} \rVert^2$ | – | 0 (0.25 tested) | penalize only reversals, not ramps |
| time (option) | 1 while a static target is not reached (5 cm, 0.2 m/s) | – | 0 (0.5 in current runs) | arrive sooner |
| power, speed limit, energy (options) | power: $\max\big(0, \sum_i (\Omega_i/\Omega_{\max})^3 - \text{hover value}\big)$, rotor power above hover; speed limit: $(v - v_{\text{allowed}})^2$ when faster than $v_{\text{allowed}} = \min(v_{\text{cap}}, \sqrt{2 a_{\text{brake}} d})$, the speed that can still stop at the target with braking $a_{\text{brake}}$; energy: $\sum_i (\Omega_i/\Omega_{\max})^3$ until arrival | – | 0 | waypoint studies only |
| progress (option) | a reward $K(d_t - \gamma d_{t+1})$, see below | – | 0 | shaping for far targets |

Every term is multiplied by its weight and by $s = 0.5$, then subtracted.

**Worked example.** Hovering 5 cm from the target at the final weight costs
$0.5 \cdot 40 \cdot 0.05^2 = 0.05$ per step; 30 cm off costs $0.5 \cdot 40 \cdot 0.3^2 = 1.8$ per
step, 36 times more. The squared cost is gentle near the target and steep far away.

**The weights are unit conversions as much as priorities.** Angular acceleration is measured in
rad²/s⁴, so its numbers are huge: for a well-flying policy this term costs 0.36 per step at
2e-4, and would cost 1,819 per step at weight 1. An "untuned" reward with every weight 1 therefore
crashed in every episode for every method: one step of angular acceleration cost more than a
crash ([results.md, untuned weights](../l2f/docs/results.md#pytorch-moo-on-the-no-bonus-reward-2026-11-22)).

## The weight curriculum

Position, velocity and action weights start small and grow every 100k steps: position ×1.2 up
to 40 (reached at 1.2M), velocity and action ×1.4 up to 1 (reached at 1.4M). Early on, the policy
only has to learn not to fall; precision becomes expensive once it can fly. The stored reward
parts in the replay buffer are re-weighted with the current weights every time they are sampled
([TD3](07-td3.md#reward-parts-in-the-replay-buffer)).

<div data-widget="curriculum">

> **Interactive:** in the viewer, slide through training and read every weight and noise level.

</div>

> [!IMPORTANT]
> Any analysis of the reward must use the **final** weights. A check with the starting weights
> (position 5) understates position costs by 8 times; that mistake hid the crash incentive of
> the first waypoint study for a whole day ([Waypoints](10-waypoints.md#what-went-wrong-with-the-diagnosis)).

## Crash penalty against survival bonus

The paper rewards every flying step with $b = 2$; crashing loses all future bonuses, worth
$b/(1-\gamma) = 200$. A crash penalty of $P = 200$ with no bonus gives the same incentive in
theory. In training they differ (Step 1 of the plan, 2026-11-21, variant E, 3 seeds, medians over
checkpoints 1.2M-2.0M):

How to read it: "Circle" is the mean 3D tracking error on the test circle, "Uneven motors" the same
with per-motor mismatch (both lower is better); "Crashed" the share of test episodes that crashed;
"Checkpoints without a crash" how many of the 27 tested checkpoints (3 seeds × 9 checkpoints,
1.2M-2.0M) crashed in no test episode (higher is better).

| Option set | Circle | Uneven motors | Crashed | Checkpoints without a crash |
| --- | --- | --- | --- | --- |
| bonus 2, no penalty (the paper) | 6.3 cm | 12.6 cm | 3.1% | 3/27 |
| bonus 2 + penalty 200 | 7.6 cm | 13.1 cm | 2.1% | 10/27 |
| **no bonus, penalty 200** | **5.3 cm** | **10.0 cm** | **0.8%** | 17/27 |
| no bonus, penalty 400 | 6.3 cm | 9.6 cm | 0.7% | 19/27 |

The penalty without the bonus is clearly better (per seed 0.2-1.7% crashed against 3.0-3.5%). A
likely reason: with a bonus, every value is a large positive number dominated by "how long will I
survive", and the critic must resolve small cost differences on top of it; with costs only, the
values directly measure the costs. On target steps the no-bonus policies also had the fewest
failed responses, no crash and the least overshoot
([results.md, Step 1](../l2f/docs/results.md#simulator-and-reward-options-plan-step-1)).

The price: with no bonus, **staying alive is worth nothing in itself**. That is the crash
incentive.

## The crash incentive

TD3 maximizes the discounted return about one second ahead. Every reward is a cost, and a crash
ends the episode at $-P$ with no costs after it. So from any state the policy compares

$$
\underbrace{G_t = \sum_{k \ge 0} \gamma^k r_{t+k}}_{\text{fly on}} \quad\text{with}\quad \underbrace{-P}_{\text{crash now}}
$$

where $G_t$ is the discounted return of flying on from step $t$ ($r_{t+k}$ the reward $k$ steps
later, $\gamma = 0.99$ the discount) and $P$ the crash penalty. **Wherever the costs still ahead add
up to more than $P$, crashing is the better choice.**
Training then drifts toward crashing in those states. This is not a bug in TD3; it is what the
reward asks for.

Where it bites:

- **Free flight** (the episode type that starts from a random state, [Simulator](04-simulator.md#episodes))
  starts up to 0.2 m away per axis and tilted up to 90°. Recovering costs about as much as the
  crash penalty: the surviving free-flight episodes of old3 (the reference policy of the reward
  studies, [Glossary](15-glossary.md)) have a median return of −182 against −200.
- **Waypoint jumps.** A target 1.5 m away costs $0.5 \cdot 40 \cdot 1.5^2 = 45$ per step with the
  squared cost. A perfectly flown 1 m leg costs about −612 over its first 3 s.

<div data-widget="crash-incentive" data-jump="1.0" data-shape="huber">

> **Interactive:** in the viewer, a calculator for the return of a perfect waypoint leg under each position-cost shape, against the crash penalty.

</div>

What was measured with the [reward check](#the-reward-check):

How to read it: each cell is the share of states, among those still flying in the first 2 s of
that episode type, where crashing at once would have paid more than flying on (lower is better;
above 5% the check fails).

| Policy and settings | Free flight | Take-off | Landing | Circle | Waypoint |
| --- | --- | --- | --- | --- | --- |
| old3 (best flown policy, crash 200) | 8.6% of states | 2.5% | 0.7% | 3.6% | – |
| a healthy TD3 seed | 22.4% | 2.4% | 0.6% | 4.1% | – |
| old3 with the first waypoint study's settings | 18.2% | 2.9% | 1.2% | 5.2% | **83.6%** |

In the first waypoint study, surviving policies paid a discounted return of
about −430 after each jump, more than twice the crash penalty, and every method learned to crash
([Waypoints](10-waypoints.md)). In the reward studies, one TD3 seed in eight (seed 71 of the base arm, the unchanged
reference setting of the study) gave in to the free-flight incentive: its training return **improved** from −757 to −347 while its episodes
shrank to 0.2-0.3 s.

## Fixes that were tried

Scored first with the reward check on the same flights, then trained
([reward_studies.md](../l2f/docs/reward_studies.md)):

How to read it: "Reward check" is the share of free-flight states where crashing pays, for old3 and
for a TD3 seed (lower is better); "Training result" what the trained policies did (crash-free
checkpoints out of 36: 4 seeds × 9 checkpoints; circle: change of the circle tracking error).

| Change | Reward check | Training result | Verdict |
| --- | --- | --- | --- |
| none (crash 200) | 8.6% / 22.4% | reference; 1 seed in 8 collapses | – |
| survival bonus 1 | 2.9% / 11.0% | not trained | – |
| **crash penalty 400** | 0.8% / 5.8% | crash-free checkpoints 11/36 → 22/36, circle +1.2 cm | **new base** |
| Huber position cap 0.2 m | 4.8% / 16.6% | slightly better circle, less reliable | needed for waypoints only |
| progress reward $K = 20$ | 1.2% / 8.0% | 10-20 cm steady offset, 46% crashes | **failed** |
| progress 20 + crash 400 | 0.1% / 1.2% | 14 cm, 26% crashes | **failed** |
| power cost without a floor (first waypoint study) | – | paid +1.07 per step for idling: every run fell | **bug, fixed** |

### Huber position cap

**The problem it solves.** The position cost is $d^2$, the squared distance to the target. That is
right near the target, but it grows very fast far away: a waypoint 1.5 m away costs 45 per step,
so a long leg costs more than a crash (the [crash incentive](#the-crash-incentive)). The
"cap" limits how fast the cost grows beyond a chosen distance $c$. The name is a little misleading:
the cost is not capped at a maximum. Only its *growth* changes, from a parabola to a straight line.

**The formula.** It is the shape of the [Huber loss](https://en.wikipedia.org/wiki/Huber_loss), a
loss from robust statistics that is quadratic for small errors and linear for large ones:

$$
c_{\text{pos}}(d) = \begin{cases} d^2 & d \le c \\ c^2 + 2c\,(d - c) & d > c \end{cases}
$$

- $d = \lVert \mathbf{p} - \mathbf{p}_{\text{target}} \rVert$: the distance to the target (m).
- $c = 0.2$ m: the cap, the distance where the cost turns from quadratic to linear
  (`L2F_POS_CAP=0.2`).
- Beyond $d = c$ the cost is the value at the cap, $c^2 = 0.04$, plus a straight line of slope
  $2c = 0.4$ per metre. That slope is the parabola's slope at $d = c$, so the two pieces join
  smoothly: the same value and the same slope at 0.2 m, with no kink.

Two more rules apply with the cap
([`squared.h`](../l2f/learning_to_fly/include/learning_to_fly/simulator/parameters/reward_functions/squared.h)):
it is used only when the target is **static** (a waypoint, not the moving mission target), and
beyond the cap the **velocity cost is dropped**, so the drone is not punished for the speed it
needs to close a long leg.

**What it changes, in numbers.** The **pull** is how much one step's cost falls per metre the drone
moves closer (the slope of the cost per step). It is what tells the policy which way to go.

How to read it: cost per step at the final weights ($s \cdot w_{\text{pos}} = 0.5 \cdot 40 = 20$ times the
shape), and the pull in cost per step per metre; lower cost is cheaper to fly, and a pull of 0
means nothing pulls the drone in.

| Distance $d$ | Squared: cost / pull | Huber 0.2: cost / pull | Flat cap 0.2: cost / pull |
| --- | --- | --- | --- |
| 0.1 m | 0.2 / 4 | 0.2 / 4 | 0.2 / 4 |
| 0.2 m | 0.8 / 8 | 0.8 / 8 | 0.8 / 8 |
| 0.5 m | 5.0 / 20 | 3.2 / 8 | 0.8 / 0 |
| 1.0 m | 20 / 40 | 7.2 / 8 | 0.8 / 0 |
| 1.5 m | 45 / 60 | 11.2 / 8 | 0.8 / 0 |

Inside 0.2 m the three shapes are identical, so hover precision is unchanged. Far away the Huber
cost grows 4 times slower than the squared one at 1.5 m, and its pull stays at a constant 8.

**Why not a flat cap.** A **flat** cap, $\min(d^2, c^2)$, stops the cost at $c^2$: it really is a
cap. It was tried first (waypoint run 4) and left the drones about 30 cm off, because beyond 0.2 m
the cost is the same everywhere and nothing pulls them in (pull 0 in the table).

**What it does not solve.** One straight line sets both the pull and the total cost of a leg: a
steeper line pulls harder but makes a long leg more expensive, a flatter one makes the leg cheaper
but pulls less. With the Huber cap a perfectly flown 1 m leg still costs about 273 (position and
time cost together), more than a crash penalty of 200, and a 0.5 m leg about 92 (the calculator
above). So it allows only short
jumps (0.3-0.5 m, with crash 400, in the current recipe). The
[progress reward](#progress-reward-potential-based-shaping) was the attempt to separate the two.

### Progress reward (potential-based shaping)

$$
r_{\text{prog}} = K\,(d_t - \gamma\, d_{t+1}), \qquad \text{and } -K d_t \text{ on a crash step}
$$

where $K$ is the gain (reward per metre closed, 20 in the studies), $d_t$ the distance to the target
at step $t$ and $\gamma = 0.99$ the discount, with the position cost flat beyond 0.2 m
(`L2F_PROGRESS_K`, `L2F_PROGRESS_CAP`). It is
[potential-based shaping](02-rl-foundations.md#reward-shaping) with $\Phi = -Kd$: over a leg the
sum *telescopes* (each step's $+K d_t$ cancels the previous step's $-K d_t$, up to the discount),
leaving about $K d_0$ for a leg that starts $d_0$ from the target, **however long the flight takes**, so the pull is $K$ per metre while
a whole leg costs only about −40 (table in the widget above). The crash term stops a crash from
refunding the distance still to go. It passed the reward check easily, yet every trained policy
held a steady 10-20 cm offset in every phase (hover 9-21 cm against 3 cm) and crashed often.
Not diagnosed; the likely reasons are that the critic must learn a term that changes sign with
the motion (plus noise from moving targets), and that the flat cost beyond 0.2 m leaves little
slope there. The option stays in the code, off. **Lesson: the reward check finds incentive
problems; it cannot tell whether a reward is learnable.**

### Time cost

1 per step while a static target is not reached, weight 0.5 (0.25 per step after the scale). It
is small far away and about the size of the position cost 10 cm out, so it mostly pays for closing
the last 10 cm. Over 8 seeds a weight of 0.5 was the best waypoint-trained arm, and 0.2 was
consistently **worse than no time cost** (not explained). Larger weights failed the reward check
([Waypoints](10-waypoints.md#the-time-cost)).

## The reward check

[`l2f/py/reward_check.py`](../l2f/py/reward_check.py) flies a trained policy through the training
episode mix at full curriculum and the **final** weights and, for every surviving state in the
first 2 s, compares the discounted return of flying on with crashing at once: a state is
"crash-better" when $G_t < -P - K d_t$, where $G_t$ is the discounted return actually collected from
that state on, $P$ the crash penalty and $K d_t$ the progress refund a crash gives up ($K = 0$
without the progress reward).
It reports per episode type the share of crash-better states, the median return and the main cost
parts, and a sign check (every part but survival and progress must be a cost). Verdict: **FAIL**
above 5% of states, **WARN** above 0%, and a warning when more than 20% of a type's episodes crash
(then only the easy episodes survive and the numbers look better than the reward is).
`--candidate` scores other rewards on the same flights; `--group-scale` scores an untuned reward.
It takes seconds and gates every reward change before training.

## Reward parts and groups for MOO

The simulator module returns the reward split into **parts** that add up exactly to it:
survival (the terminal reward), position, orientation, linear velocity, angular velocity, linear
acceleration, angular acceleration, action, action rate, zig-zag, landing speed, time, power,
speed limit, energy, progress. Multi-objective training groups them:

How to read it: each group is one objective of multi-objective training; its reward is the sum of
the listed parts, each with its usual weight.

| Group | Parts |
| --- | --- |
| time | time |
| precision | position, linear velocity, progress |
| efficiency | action, action rate, zig-zag, angular acceleration, power, energy |
| safety | survival (the crash penalty), orientation, landing speed, speed limit |

The critic learns one value per group, and the actor gets one gradient per group
([Multi-objective TD3](09-moo.md)). **Equal shares** (`train.py --group-scale`) rescale each
group so all four have the same mean cost per step, with the same total: the "untuned" reward of
Study 8. Each group's reward is multiplied by a factor (time 2.3, precision 0.53, efficiency 0.68,
safety 7.3; the crash penalty is not scaled), chosen so the four mean costs per step become equal;
that reward needed a crash penalty of 600 to pass the reward check.

## Lessons

- Every reward change gets a reward check with the final weights, then a training study.
- A new term can change the crash incentive of **every** episode type, not only the one it was
  designed for.
- A cost that can go negative pays the policy (the power cost paid for idling).
- Equal-in-theory rewards are not equal in training (bonus against penalty).
- Weights encode units as well as priorities; an "untuned" reward needs at least a unit scaling.
