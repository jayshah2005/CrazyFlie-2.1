# PPO aggregator study

Run these commands from the repository root using the TD3 experiment's Python environment and a compatible simulator build. The Python environment needs PyTorch, NumPy, h5py, and the same TorchJD build as TD3, including its PGA aggregators and CAGrad solver dependencies. The build directory must contain `l2f_sim` and `evaluate_robustness`.

```bash
BUILD=l2f/out/builds/py/E_nb200_wsl/src
python PPO/sweep.py --build "$BUILD" --seeds 70 71 72 73 --jobs 6
```

The [default study](aggregators.txt) trains scalar PPO and all ten reward-gradient aggregators on each seed for two million simulator steps per run. Compare each aggregator with `ppo_sum` to isolate the aggregation rule. Those ten arms use the same four objectives (time, precision, efficiency, and safety) and four separate 64-wide value networks. The scalar arm fits one value function. The study covers reward decomposition and actor-gradient aggregation.

The sweep uses the same mission and waypoint evaluator as TD3. It scores the last 11 actor checkpoints on clean, randomized, and 1% jump conditions at 6 and 12 ms delays, with 100 episodes per checkpoint and condition. Per-seed summaries, pooled summaries, and waypoint tests use checkpoints from 1.2 million training steps onward. Waypoint tests use 50 episodes per checkpoint. Checkpoints and gradient CSVs are under `PPO/out/checkpoints/`, and the study manifest and evaluation logs are under `PPO/out/runs/`. Reuse `--out` with the same configuration to skip completed jobs.

For a smaller pipeline check, add `--steps 2048 --episodes 1 --delays 6`. To train or evaluate one policy, use the trainer directly.

```bash
python PPO/train_ppo.py --build "$BUILD" --seed 70 --moo parts --agg osnmf_pga \
    --parts 4 --split-critic --total 1 --evaluate
python PPO/train_ppo.py --build "$BUILD" --evaluate-run "PPO/out/checkpoints/$RUN_FOLDER"
```

## PPO update

[The trainer](train_ppo.py) collects fresh simulator transitions. [The optimizer](ppo.py) uses 2,048 transitions per rollout, minibatches of 256, four optimization epochs, and Adam at 0.0003 for both the actor and the value function. An actor checkpoint stores the deterministic motor command used by the C++ evaluator.

The training policy draws each motor command from a Gaussian with the exported actor's prediction as its mean and a learned standard deviation, initially 0.2 in normalized motor units. The simulator command is clipped to $[-1,1]$. The log probability uses the Gaussian density in the interior and the corresponding tail probability at each endpoint.

For reward group $k$, the generalized advantage estimate is

$$
\delta_{t,k} = r_{t,k} + 0.99(1-z_t)V_k(s_{t+1}) - V_k(s_t),
\qquad
A_{t,k} = \delta_{t,k} + 0.99\cdot0.95(1-d_t)A_{t+1,k}.
$$

$t$ is the simulator step, $r_{t,k}$ is its weighted group reward, and $V_k$ is the estimated discounted return from the privileged observation $s_t$. The reward, value, TD residual $\delta_{t,k}$, and advantage $A_{t,k}$ are in reward units. The dimensionless discount and trace factors are 0.99 and 0.95. $z_t=1$ on a terminal transition, and $d_t=1$ whenever the episode resets. This lets timeouts bootstrap from the final observation and stops the trace at every reset.

The actor centers each advantage column and divides every column by the standard deviation of the summed advantages over the rollout. Write the resulting dimensionless advantages as $\hat A_{t,k}$. The dimensionless ratio $\rho_t$ is the current action likelihood divided by the rollout policy likelihood. Define $\bar\rho_t=\operatorname{clip}(\rho_t,0.8,1.2)$. Use $c_t=\bar\rho_t$ when $(\rho_t-\bar\rho_t)\sum_k\hat A_{t,k}>0$ and $c_t=\rho_t$ otherwise. The actor losses are

$$
L_k=-\operatorname{mean}_t[c_t\hat A_{t,k}],
\qquad
g_k=\nabla_\theta L_k,
$$

where $\theta$ contains the actor parameters and the learned log standard deviations. TorchJD combines the $g_k$ rows before the optimizer step. Sharing the clipping decision across the groups makes $\sum_k L_k$ equal to scalar PPO on their summed advantage. This keeps the actor loss comparable while allowing separate value estimates.

For the value loss, let $e_{t,k}$ be the predicted value minus the fixed rollout target $V_k^{\rm old}(s_t)+A_{t,k}$, in reward units. With `--total 1` as used by the sweep, the value loss is

$$
L_V = \tfrac12\operatorname{mean}_t\left[\left(\sum_k e_{t,k}\right)^2 + \sum_k e_{t,k}^2\right].
$$

This penalizes errors in both the summed return and each group return. Scalar PPO uses half the mean squared error of its single return estimate.
