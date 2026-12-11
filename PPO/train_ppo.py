"""Train PPO in l2f_sim and evaluate exported actors with evaluate_robustness."""
import argparse
from collections import deque
from datetime import datetime
import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'l2f' / 'py')]

import run_log  # noqa: E402
from export import save_actor_h5  # noqa: E402
from moo import AGGREGATORS, GROUPS3, GROUPS4, OBJECTIVES, group_parts  # noqa: E402
from networks import CRITIC_ACTIVATIONS  # noqa: E402
from ppo import PPO, Rollout  # noqa: E402
from td3 import TD3Config  # noqa: E402
from train import HARD_ENV, MOTOR_GAIN, MOTOR_OFFSET, TRAIN_ENV, evaluate_mission  # noqa: E402

CHECKPOINTS = HERE / 'out' / 'checkpoints'
PART_GROUPS = {1: ['total'], 3: GROUPS3, 4: GROUPS4, 8: OBJECTIVES}
REWARD_AGGREGATORS = [name for name in AGGREGATORS if name != 'task_share']
CURRICULUM = TD3Config()


def train(args, extra_env, log):
    start = monotonic()
    mismatch = args.variant != 'I1'
    env = {**TRAIN_ENV, 'L2F_MOTOR_GAIN': str(MOTOR_GAIN if mismatch else 0),
           'L2F_MOTOR_OFFSET': str(MOTOR_OFFSET if mismatch else 0)}
    env.update(HARD_ENV if args.hard else {})
    env.update(extra_env)
    os.environ.update(env)
    sys.path.insert(0, str(args.build.resolve()))
    import l2f_sim

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    sim = l2f_sim.Sim(1, args.seed)
    info = l2f_sim.info()
    names = info['part_names']
    weight_curriculum = info.get('weight_curriculum', True)
    weight_caps = CURRICULUM.weight_caps
    active = [name for name, weight in zip(names, sim.weights())
              if weight or (weight_curriculum and name in weight_caps)]
    objectives = (PART_GROUPS[args.parts] if args.parts else active) if args.moo else ['total']
    agent = PPO(args, info, objectives)

    stamp = datetime.now().astimezone()
    tag = f'ppo_{args.variant}' + (f'_moo{args.parts}_{args.agg}' if args.moo else '')
    if args.hover_only:
        tag += '_hover'
    run = CHECKPOINTS / f'{stamp:%Y_%m_%d_%H_%M_%S}_{tag}_s{args.seed}_{os.getpid()}'
    run.mkdir(parents=True)
    log.info('run %s: variant %s, seed %d, %d steps, objectives %s, aggregator %s, rollout %d, batch %d, '
             'epochs %d, lr actor %g critic %g, initial action std %g, env %s', run.name, args.variant, args.seed, args.steps,
             ', '.join(objectives), args.agg if args.moo else 'scalar', args.rollout, args.batch, args.epochs,
             args.actor_lr, args.critic_lr, args.initial_action_std,
             ' '.join(f'{key}={value}' for key, value in sorted(env.items())))
    save_actor_h5(agent.actor, run / 'actor_000000000000000.h5')

    mission_ramp = int(env['L2F_MISSION_RAMP'])
    waypoint_ramp = int(float(env.get('L2F_WAYPOINT_RAMP', 0)))
    checkpoint_interval = CURRICULUM.checkpoint_interval
    returns = deque(maxlen=200)
    episode_return, episode_step = 0.0, 0
    done = True
    step = 0
    if args.hover_only:
        sim.set_progress(0.0)
    while step < args.steps:
        if weight_curriculum and step and step % 100_000 == 0 and step != args.steps - 1:
            weights_by_name = dict(zip(names, sim.weights()))
            sim.set_weights({key: min(cap, weights_by_name[key] * factor)
                             for key, (factor, cap) in weight_caps.items()})
        weights = np.asarray(sim.weights(), dtype=np.float32)
        if args.moo:
            grouping, group_weights = group_parts(names, weights, args.parts, active if not args.parts else None)
            reward_matrix = grouping * group_weights
        else:
            reward_matrix = weights[:, None]

        next_checkpoint = (step // checkpoint_interval + 1) * checkpoint_interval
        next_weight_update = (step // 100_000 + 1) * 100_000
        size = min(args.rollout, args.steps - step, next_checkpoint - step, next_weight_update - step)
        rollout = Rollout(
            obs=torch.empty(size, info['obs_dim']),
            privileged=torch.empty(size, info['obs_dim_privileged']),
            next_privileged=torch.empty(size, info['obs_dim_privileged']),
            actions=torch.empty(size, info['action_dim']),
            log_probs=torch.empty(size),
            rewards=torch.empty(size, len(objectives)),
            terminated=torch.empty(size, dtype=torch.bool),
            done=torch.empty(size, dtype=torch.bool),
        )
        for i in range(size):
            if not args.hover_only and step % 10_000 == 0:
                sim.set_progress(min(1.0, step / mission_ramp) if mission_ramp > 0 else 1.0)
                if waypoint_ramp > 0:
                    sim.set_waypoint_progress(min(1.0, step / waypoint_ramp))
            if done:
                sim.reset()
                episode_return, episode_step = 0.0, 0
            obs, privileged = map(torch.from_numpy, sim.observe())
            action, log_prob = agent.act(obs)
            result = sim.step(action.numpy())
            terminated = bool(result['terminated'][0])
            episode_step += 1
            episode_return += float(result['reward'][0])
            done = terminated or episode_step == info['step_limit']
            if done:
                returns.append(episode_return)
            rollout.obs[i] = obs[0]
            rollout.privileged[i] = privileged[0]
            rollout.next_privileged[i] = torch.from_numpy(result['next_obs_privileged'][0])
            rollout.actions[i] = action[0]
            rollout.log_probs[i] = log_prob[0]
            rollout.rewards[i] = torch.from_numpy(result['parts'][0] @ reward_matrix)
            rollout.terminated[i] = terminated
            rollout.done[i] = done
            step += 1

        agent.update(rollout, step)
        if step in (next_checkpoint, args.steps):
            save_actor_h5(agent.actor, run / f'actor_{step:015d}.h5')
            log.info('step %d: mean training return %.1f over %d recent episodes (%.1f s)', step,
                     np.mean(returns) if returns else float('nan'), len(returns), monotonic() - start)
            if agent.rows:
                run_log.write_csv(run / 'gradients.csv', agent.gradient_fields(), agent.rows, script=__file__)
    log.info('Training took: %.1f s', monotonic() - start)
    return run


def evaluate(run, args, extra_env, log):
    checkpoints = sorted(run.glob('actor_*.h5'))[-11:]
    if not checkpoints:
        raise ValueError(f'No actor checkpoints in {run}')
    evaluator = args.build.resolve() / 'evaluate_robustness'
    rows = []
    for checkpoint in checkpoints:
        columns = []
        for dr, glitch in ((0, 0), (1, 0), (0, 0.01)):
            crashes, circle, jitter = evaluate_mission(checkpoint, evaluator, args.episodes, extra_env, dr, glitch)
            columns.append(f'crash {crashes:>2} circle {circle:>5} cm jitter {jitter}')
        step = int(checkpoint.stem.split('_')[1])
        rows.append(f'{step:07d}  ' + ' | '.join(columns))
    log.info('checkpoint   clean                             | randomized                        | jumps 1%')
    for row in rows:
        log.info('%s', row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True, help='directory holding l2f_sim and evaluate_robustness')
    parser.add_argument('--variant', default='E', help='I1 has no motor mismatch; A-E have mismatch')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=2_000_000)
    parser.add_argument('--rollout', type=int, default=2048, help='transitions per on-policy rollout')
    parser.add_argument('--batch', type=int, default=256, help='PPO minibatch size')
    parser.add_argument('--epochs', type=int, default=4, help='optimization passes per rollout')
    parser.add_argument('--actor-lr', type=float, default=3e-4)
    parser.add_argument('--critic-lr', type=float, default=3e-4)
    parser.add_argument('--initial-action-std', type=float, default=0.2,
                        help='initial standard deviation in normalized motor-command units')
    parser.add_argument('--hover-only', action='store_true', help='hold the mission curriculum at the hover stage')
    parser.add_argument('--moo', choices=['parts'], help='optimize separate reward objectives')
    parser.add_argument('--parts', type=int, choices=[0, *PART_GROUPS], default=4, help='0 uses active parts separately')
    parser.add_argument('--agg', choices=REWARD_AGGREGATORS, help='actor gradient aggregator (default sum)')
    parser.add_argument('--rank', type=int, help='PGA aggregator rank')
    parser.add_argument('--osnmf-max-iters', type=int, help='OS-NMF-PGA factorization iteration limit')
    parser.add_argument('--split-critic', action='store_true', help='one value network per reward objective')
    parser.add_argument('--critic-hidden', type=int, default=64)
    parser.add_argument('--critic-act', choices=CRITIC_ACTIVATIONS, default='fast_tanh')
    parser.add_argument('--total', type=float, help='fit the summed return and weight the per-objective value losses')
    parser.add_argument('--env', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--hard', action='store_true', help='use the harder TD3 mission mix')
    parser.add_argument('--episodes', type=int, default=15, help='evaluation episodes per checkpoint and condition')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--evaluate', action='store_true', help='evaluate the late checkpoints after training')
    modes.add_argument('--evaluate-run', type=Path, help='evaluate this existing checkpoint directory')
    args = parser.parse_args()
    if min(args.steps, args.rollout, args.batch, args.epochs, args.episodes, args.critic_hidden) < 1:
        parser.error('steps, rollout, batch, epochs, episodes and critic width must be positive')
    if args.seed < 0 or args.actor_lr <= 0 or args.critic_lr <= 0:
        parser.error('seed must be nonnegative and learning rates must be positive')
    if not math.exp(-5) <= args.initial_action_std <= math.exp(1):
        parser.error('--initial-action-std must have a natural logarithm between -5 and 1')
    if not args.moo and any(value is not None for value in (args.agg, args.total, args.rank, args.osnmf_max_iters)):
        parser.error('--agg, --total, --rank and --osnmf-max-iters require --moo parts')
    args.agg = args.agg or 'sum'
    if args.rank is not None and (args.agg not in ('svd_pga', 'osnmf_pga') or args.rank < 1):
        parser.error('--rank needs a PGA aggregator and a positive rank')
    if args.osnmf_max_iters is not None and (args.agg != 'osnmf_pga' or args.osnmf_max_iters < 1):
        parser.error('--osnmf-max-iters needs osnmf_pga and a positive iteration limit')
    if any(not key or not sep for key, sep, _ in (option.partition('=') for option in args.env)):
        parser.error('--env expects KEY=VALUE')
    extra = dict(option.split('=', 1) for option in args.env)
    log = run_log.setup(__file__)
    if args.evaluate_run:
        evaluate(args.evaluate_run, args, extra, log)
    else:
        run = train(args, extra, log)
        if args.evaluate:
            evaluate(run, args, extra, log)


if __name__ == '__main__':
    main()
