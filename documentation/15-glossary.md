<!-- group: Reference | reviewed: 2026-11-29 -->
# Glossary

Terms, symbols and review links used across these pages.

## Terms

How to read it: terms in alphabetical order with a short meaning; where a page explains a term in
full, the meaning links it.
The aggregators not used in this project (IMTL-G, ConFIG, Nash-MTL, FairGrad, GradVac, GradDrop,
Random, Krum, trimmed mean, ExcessMTL, PCD, MoDo, SDMGrad) are defined on
[Multi-objective TD3](09-moo.md#other-torchjd-aggregators).

| Term | Meaning |
| --- | --- |
| actor | the policy network: observation → motor commands; the only network that flies |
| aggregator | combines the per-objective actor gradients into one update (TorchJD) |
| Aligned-MTL | aggregator that makes the gradients' principal components equally strong |
| arm | one training setting in a study (for example `td3`, `moo4svdpga_split`) |
| arming, armed motor | the ESC enables a motor only after a start-up check; an armed motor idles at about 2,500 rpm ([Flights](11-flight.md#flying-with-rl_triggerpy)) |
| arrival | within 5 cm (or 10 cm where stated) of a static target and slower than 0.2 m/s ([Waypoints](10-waypoints.md#the-waypoint-episode)) |
| asymmetric actor-critic | the critic sees privileged, noise-free information; the actor only what the drone measures |
| bit-identical | a run with the same seed gives exactly the same numbers, to the last bit; every new option must keep old recipes so when off |
| bootstrap (statistics) | resampling seeds with replacement to get an interval for a statistic |
| bootstrap (TD) | using the critic's own estimate of the next state's value in the target |
| CAGrad | aggregator: the update within a ball around the mean gradient that improves the worst objective most (`--agg cagrad`) |
| checkpoint | the actor saved every 100k steps (`actor_<step>.h5`) |
| clipped double-Q | TD3's target uses the smaller of two critics' estimates |
| collapse (training) | a seed or checkpoint that suddenly gets much worse, usually crashing in most episodes, while its neighbours fly; also used for a critic whose group values became copies ("group collapse") |
| convex hull | all weighted averages $\sum_k w_k g_k$ with weights $\ge 0$ that add up to 1 ([MOO](09-moo.md#used-in-this-project), MGDA) |
| crash penalty $P$ | reward of a crash step: −200 (build), −400 (current runs) |
| crash-better state | a state where crashing at once would pay more than flying on (`reward_check.py`) |
| critic aggregation | `--critic-agg`: combine the groups' critic-loss gradients on a shared critic's hidden layers with an aggregator (tried 2026-11-25..27; failed) |
| critic | the network that estimates the value of an action; used only in training |
| curriculum | episode types, randomization and reward weights that grow during training |
| dead time | a pure delay before a command acts; `L2F_ACT_DELAY_P` gives the motors the previous step's command ([Simulator](04-simulator.md#motors)) |
| dead unit | a hidden unit whose input is beyond ±3 on almost every state, so FAST_TANH passes it no gradient |
| domain randomization | new random physics every episode |
| DShot (bidirectional) | the digital protocol between the flight controller and the ESCs; the bidirectional version replies with each motor's measured speed |
| dual cone | the updates that improve every objective at once (to first order) |
| DualProj | aggregator: the smallest change to the sum that hurts no objective |
| E (variant E) | the current inputs: 25 numbers including measured rotor speeds, no action history; also "the TD3 baseline" |
| episode | one simulated flight, at most 5 s (500 steps) |
| ESC | electronic speed controller: drives one brushless motor at the commanded speed |
| evaluate_robustness | the C++ test program (mission, waypoint, landing, probe modes) |
| fan-in | the number of inputs of a network layer; sets the range of the initial weights ([TD3](07-td3.md#networks-activation-and-optimizer)) |
| FAST_TANH | RLtools' rational approximation of tanh, clipped at ±3 |
| flat cap | position cost $\min(d^2, c^2)$: constant beyond $c$, so nothing pulls a far drone in; tried before the Huber cap ([Reward](06-reward.md#huber-position-cap)) |
| Frank-Wolfe | an iterative solver for the simplex-constrained problems of MGDA ([MOO](09-moo.md#used-in-this-project)) |
| free flight | episodes starting from a random, often tilted state away from the target |
| group (reward group) | an objective made of reward parts: time, precision, efficiency, safety |
| head scaling | MOO critic outputs ×1/k, initial output layer ×√k (`--head-scale`); collapses the groups |
| head | an output of a critic network that gives one group's value; a shared critic has one trunk and 4 heads ([MOO](09-moo.md#critic-designs)) |
| Holm correction | raises the $p$-values of a family of tests so that chance hits among many comparisons (48 here) are not counted as findings ([Holm-Bonferroni](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method)) |
| Huber cap | position cost $d^2$ within $c = 0.2$ m of a static target and a straight line of slope $2c$ beyond it (the [Huber loss](https://en.wikipedia.org/wiki/Huber_loss) shape), so a far target still pulls but costs far less per step; not a ceiling on the cost (that is the flat cap); the velocity cost is dropped beyond it ([Reward](06-reward.md#huber-position-cap)) |
| I1 | the first flown mission policy (149 inputs with a 32-step action history) |
| IMU | inertial measurement unit: the gyro (rotation rate) and accelerometer (BMI088, 1 kHz) |
| interference | when shared parameters make one objective's update hurt another although an update good for both exists; what aggregators are built to fix ([MOO](09-moo.md#why-the-aggregators-did-not-help-on-the-shared-critic)) |
| Jacobian descent | training with the matrix of all objectives' gradients (one row each) instead of one summed gradient; TorchJD's name for it |
| jitter | spread of the motor commands in hover: mean over motors of the standard deviation of the command; lower is smoother |
| Kalman filter | the onboard estimator that fuses IMU, Lighthouse, flow and range into one estimate of position, velocity and attitude; what the policy sees on the drone ([Sensor path](08-sensor-path.md)) |
| landing payout | reward of the step on which a landing ends the episode: $b/(1-\gamma)$, 0 with no survival bonus ([Reward](06-reward.md#the-formula)) |
| LayerNorm | rescales a layer's inputs to mean 0 and spread 1 per sample, then applies a learned gain; tried in the shared critic (`--critic-layer-norm`) |
| Lighthouse | Bitcraze's positioning with laser-sweeping base stations |
| Mann-Whitney test | a rank test of whether one arm's per-seed values tend to be larger than another's; used per seed by `study_stats.py` |
| MGDA | aggregator: the shortest vector in the convex hull of the gradients, the common descent direction ([MOO](09-moo.md#used-in-this-project)) |
| mission | the flight profile: take-off, hover, circle, back, land |
| Monte Carlo return | the discounted reward actually collected along a stored trajectory; what a value estimate should match |
| MOO | multi-objective optimization: one value and one gradient per objective |
| off-policy | learning from stored data that an older policy collected (the replay buffer), not only from the current policy's flights |
| old path | the actor sees the true state plus noise (not the Kalman estimate) |
| old3 | `policies/2026-11-22_old3_moosum3_s40_1800k`, the reference policy of the reward studies |
| OS-NMF-PGA | aggregator: orthonormal directions with non-negative coefficients, averaged |
| Pareto stationary | no small step improves every objective at once; only trade-offs remain (MGDA's update is 0 there) |
| PCGrad | aggregator: remove each gradient's component along the ones it conflicts with |
| `pdlp`, `vdlp` | firmware parameters: clip of the position error (0.5 m; 2.0 for waypoints) and velocity error (2 m/s) inputs |
| pick (flight candidate) | the one checkpoint per method chosen for real flights by the selection rule ([TD3](07-td3.md#choosing-a-checkpoint)) |
| Polyak averaging | target ← 0.995 target + 0.005 trained network |
| PopArt | a method that normalizes value targets by their running mean and spread; `--critic-norm-by target` is close to it |
| preference vector | a fixed weight per objective that some aggregators accept; all ones here (no preference) |
| principal directions | the axes at right angles along which the objective gradients spread, strongest first; SVD-PGA averages them ([MOO](09-moo.md#notation)) |
| progress reward | shaping term $K(d_t - \gamma d_{t+1})$ |
| pull (of a cost) | how much the cost per step falls per metre the drone moves closer: the slope that tells the policy which way to go ([Reward](06-reward.md#huber-position-cap)) |
| quaternion | four numbers $(q_w, q_x, q_y, q_z)$ of unit length that encode an attitude; $q_w = \cos(\theta/2)$ for a rotation by $\theta$ |
| recipe | the full set of build flags, runtime options and trainer settings of a training run |
| replay buffer | the store of past transitions (700,000) that training samples batches of 256 from |
| reward check | `l2f/py/reward_check.py`: is flying worth more than crashing everywhere, at the final weights |
| reward part | one term of the reward, stored separately in the replay buffer |
| RLtools | the header-only C++ deep-RL library of the *Learning to Fly in Seconds* authors; the original trainer, and the source of FAST_TANH ([rl.tools](https://rl.tools)) |
| RMS | root mean square $\sqrt{\operatorname{mean}(x^2)}$: a typical size of a quantity (tilt RMS, reward RMS) |
| SAC-D | SAC with one critic head per reward component ([MacGlashan et al. 2022](https://arxiv.org/abs/2206.13901)); its recipe is an open reviewer control |
| saturated unit | a FAST_TANH unit whose input is beyond ±3, so its output is stuck at ±1 and it passes no gradient |
| seed | one independent training run |
| sensor path | the actor sees the flown Kalman filter's estimate from simulated sensors (`L2F_SENSOR_SIM`) |
| settling | the slow last part of a waypoint leg, from first getting close to staying close; takes 3-6 s to 5 cm ([Waypoints](10-waypoints.md#why-every-policy-stops-about-9-cm-off)) |
| shared critic | one critic network (trunk) with one output head per reward group; its group values collapse into copies ([MOO](09-moo.md#critic-designs)) |
| simopts | the test world with the recipe's simulator options on (drag, lag range, gain wander); "plain" has them off |
| specific force | what an accelerometer measures: acceleration minus gravity ($+g$ upward at rest) |
| split critic | one separate critic network per reward group (`--split-critic`); `--critic-hidden` sets its width (16-16 works as well as 64-64) |
| srank | effective feature rank: the fewest singular values of a layer's outputs that hold 99% of their sum |
| study | a set of arms trained on the same seeds and tested under the same conditions (`ablation.py` study files) |
| survival bonus $b$ | constant reward per flying step (paper: 2; here 0) |
| SVD-PGA | aggregator: equal-weight average of the gradients' oriented principal directions |
| system identification | fitting the simulator's parameters (motor lag, thrust constant, command-to-speed map) to logs of real flights |
| target network | a slowly moving copy of a network (Polyak averaging) that computes TD targets, so the target does not move with every update |
| TD3 | Twin Delayed Deep Deterministic policy gradient: the training algorithm |
| telescoping sum | a sum in which each term cancels part of the next, leaving only the first and last; why the progress reward depends only on where a leg starts and ends |
| termination bias (per objective) | a pure-cost group gains when the episode ends early, so its value favours crashing; only the safety group pays the crash ([MOO](09-moo.md#repairing-a-shared-critic-no-fix-works)) |
| time 0.5 recipe | crash 400, Huber 0.2, 20% waypoint episodes of 0.3-0.5 m, time cost 0.5, simulator options: the base of the MOO studies |
| top share | the largest eigenvalue of the group values' covariance over the sum of all; 1.0 = the groups are copies of one value |
| TorchJD | the PyTorch library for Jacobian descent that provides the aggregators |
| total-value term | the part $(\sum_k e_k)^2$ of the MOO critic loss that fits the summed value as TD3 does; on with `--total` ([MOO](09-moo.md#the-vector-critic)) |
| towers | `--critic-towers`: a critic with a shared first layer and one second layer and head per group |
| tracking error | the mean 3D distance between the drone and its (moving) target in a phase, in cm |
| trunk | the hidden layers of a critic that turn the input into features; heads read them |
| ulp | unit in the last place: the smallest step a floating-point number can make |
| uneven motors | the test condition with per-motor mismatch ("randomized") |
| UPGrad | aggregator: project every gradient onto the dual cone, then add |
| watchdog | a timer that cuts the motors if packets stop arriving (the commander's 2 s watchdog; the emergency-stop watchdog of `rl_trigger.py`, latched until reboot) |
| waypoint | an episode or mission where the target jumps |
| wobble, tilt RMS | flight smoothness metrics: RMS distance from the 0.5 s moving average of the position, and RMS tilt angle ([Flights](11-flight.md#measuring-a-flight)) |

## Symbols

How to read it: each symbol, what it means and its units or value in this project. Some letters mean
different things on different pages; the "(…)" says where.

| Symbol | Meaning | Units / value |
| --- | --- | --- |
| $s, o, a$ | state, observation, action | – |
| $r_t$, $G_t$ | reward at step $t$; discounted return from $t$ | – |
| $\gamma$ | discount factor | 0.99 |
| $\Delta t$ | time step | 10 ms |
| $Q_\theta$, $\mu_\phi$ | critic with weights $\theta$, actor with weights $\phi$ | – |
| $\theta', \phi'$ | target networks | – |
| $d$ (TD) | termination flag (1 = crash or landing) | – |
| $d$ (reward) | distance to the target | m |
| $w_k$, $c_k$ | weight and cost of reward term $k$ | – |
| $s$ (reward) | reward scale | 0.5 |
| $P$ | crash penalty | 200 or 400 |
| $K$ | progress-reward gain | per metre |
| $c$ | Huber cap: the distance where the position cost turns from quadratic to linear | 0.2 m |
| $\Omega_i$, $\Omega_h$ | rotor speed; hover speed | rpm; 15,469 rpm |
| $c_f$ | thrust constant | 4.233e-10 N/rpm² |
| $\tau_m$ | motor time constant | 0.06 s (0.045-0.09 randomized) |
| $m$, $J$ | mass; inertia | 41.3 g; kg m² |
| $K$ (MOO) | number of objectives (reward groups) | 4 |
| $n$ (MOO) | number of actor weights | 6,084 |
| $g_k$ | actor gradient of objective $k$ | – |
| $J$ (MOO) | Jacobian with rows $g_k$ | – |
| $M = J J^\top$ | Gram matrix of the objective gradients | – |
| $\mathbf{w}$ (MOO) | aggregator weights, update $d = J^\top \mathbf{w}$ | – |
| $C$ | dual cone $\{x : g_k \cdot x \ge 0\ \forall k\}$; $\Pi_C$ the projection onto it | – |
| $\Delta$ | the simplex: weights $\ge 0$ that add up to 1 | – |
| $\lambda_j, v_j$ | eigenvalues and eigenvectors of $M$; $r$ the number above $10^{-10}\lambda_1$ | – |
| $\mathbf{F}_{\text{ext}}$, $\boldsymbol\tau_{\text{ext}}$ | random external force and torque, per episode | N; N·m |
| $\mathbf{I}$, $\lambda$ (integral) | leaky position-error integral; its leak factor per step | m·s; 0.998 |
| $k$ (curriculum) | mission progress, 0 to 1 over 800k steps | – |

## Review links

**Reinforcement learning:**
[Sutton and Barto (book)](http://incompleteideas.net/book/the-book-2nd.html) ·
[Spinning Up: key concepts](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) ·
[Markov decision process](https://en.wikipedia.org/wiki/Markov_decision_process) ·
[Bellman equation](https://en.wikipedia.org/wiki/Bellman_equation) ·
[temporal-difference learning](https://en.wikipedia.org/wiki/Temporal_difference_learning) ·
[Q-learning](https://en.wikipedia.org/wiki/Q-learning) ·
[deterministic policy gradient](https://proceedings.mlr.press/v32/silver14.html) ·
[DDPG](https://arxiv.org/abs/1509.02971) ·
[TD3](https://arxiv.org/abs/1802.09477) ([Spinning Up](https://spinningup.openai.com/en/latest/algorithms/td3.html)) ·
[Double DQN](https://arxiv.org/abs/1509.06461) ·
[asymmetric actor-critic](https://arxiv.org/abs/1710.06542) ·
[domain randomization](https://arxiv.org/abs/1703.06907) ·
[potential-based shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) ·
[Learning to Fly in Seconds](https://arxiv.org/abs/2311.13081)

**Optimization and networks:**
[chain rule](https://en.wikipedia.org/wiki/Chain_rule) ·
[Adam](https://arxiv.org/abs/1412.6980) ·
[AdamW](https://arxiv.org/abs/1711.05101) ·
[Kaiming initialization](https://arxiv.org/abs/1502.01852) ·
[Padé approximant](https://en.wikipedia.org/wiki/Pad%C3%A9_approximant) ·
[Huber loss](https://en.wikipedia.org/wiki/Huber_loss) ·
[exponential smoothing](https://en.wikipedia.org/wiki/Exponential_smoothing) ·
[geometric series](https://en.wikipedia.org/wiki/Geometric_series) ·
[PopArt](https://arxiv.org/abs/1602.07714)

**Multi-objective optimization:**
[multi-objective optimization](https://en.wikipedia.org/wiki/Multi-objective_optimization) ·
[Pareto efficiency](https://en.wikipedia.org/wiki/Pareto_efficiency) ·
[TorchJD / UPGrad](https://arxiv.org/abs/2406.16232) ·
[PCGrad](https://arxiv.org/abs/2001.06782) ·
[MGDA for multi-task learning](https://arxiv.org/abs/1810.04650) ·
[Aligned-MTL](https://arxiv.org/abs/2305.19000) ·
[CAGrad](https://arxiv.org/abs/2110.14048) ·
[Nash-MTL](https://arxiv.org/abs/2202.01017) ·
[TD rank collapse (Kumar et al.)](https://arxiv.org/abs/2010.14498)

**Linear algebra:**
[3Blue1Brown, essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra) ·
[Jacobian](https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant) ·
[Gram matrix](https://en.wikipedia.org/wiki/Gram_matrix) ·
[cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity) ·
[vector projection](https://en.wikipedia.org/wiki/Vector_projection) ·
[dual cone](https://en.wikipedia.org/wiki/Dual_cone_and_polar_cone) ·
[quadratic programming](https://en.wikipedia.org/wiki/Quadratic_programming) ·
[eigendecomposition](https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix) ·
[singular value decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition) ·
[whitening](https://en.wikipedia.org/wiki/Whitening_transformation) ·
[non-negative matrix factorization](https://en.wikipedia.org/wiki/Non-negative_matrix_factorization)

**Dynamics and estimation:**
[Newton-Euler equations](https://en.wikipedia.org/wiki/Newton%E2%80%93Euler_equations) ·
[Euler's rotation equations](https://en.wikipedia.org/wiki/Euler%27s_equations_(rigid_body_dynamics)) ·
[quaternions and rotation](https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation) ·
[rotation matrix](https://en.wikipedia.org/wiki/Rotation_matrix) ·
[Runge-Kutta methods](https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods) ·
[time constant](https://en.wikipedia.org/wiki/Time_constant) ·
[autoregressive model](https://en.wikipedia.org/wiki/Autoregressive_model) ·
[Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter) ·
[extended Kalman filter](https://en.wikipedia.org/wiki/Extended_Kalman_filter) ·
[Crazyflie state estimation](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/sensor-to-control/state_estimators/) ·
[ground effect](https://en.wikipedia.org/wiki/Ground_effect_(aerodynamics))

**Statistics:**
[Mann-Whitney U test](https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test) ·
[bootstrapping](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) ·
[Holm-Bonferroni method](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method) ·
[effect size (Cliff's delta)](https://en.wikipedia.org/wiki/Effect_size) ·
[Fisher's exact test](https://en.wikipedia.org/wiki/Fisher%27s_exact_test)
