"""Train the mission policy with PyTorch TD3 on the C++ simulator (plan A4).

The simulator is the l2f_sim module of a build (same -D flags as l2f/sim/train_mission.sh,
built with -DL2F_BUILD_PYTHON=ON); this script sets the same runtime settings as
train_mission.sh (curriculum ramp, Lighthouse jumps, randomization, per-motor mismatch for
variants A-E) before creating it. Checkpoints go to
l2f/out/checkpoints/multirotor_td3/<time>_py_<tag>/actor_<step>.h5, in rl_tools'
format. With --evaluate, the late checkpoints are scored by evaluate_robustness exactly as
train_mission.sh scores them, in the same table format (l2f/sim/summarize_checkpoints.py reads it).
--moo parts|tasks trains the multi-objective version (moo.py, TorchJD aggregator --agg); its
per-objective gradient log goes to logs/train_moo_<tag>_<pid>_<time>.csv.

Learning-rate sweep options (2026-12-18): --schedule-end S freezes every step-based schedule (mission ramp,
reward-weight curriculum, noise decay) at its value at step S, so training can continue past the recipe's 2M
without the problem changing; up to S the run is identical to one without the option. --early-stop validates
each checkpoint from --val-start on with the standard mission test (simopts conditions, --val-delay ms: clean,
uneven motors and 1% jumps, --val-episodes each) and stops by early_stop.py's patience rule; --steps is the cap.
The validations go to <run>/validation.csv, the chosen checkpoint to <run>/best_checkpoint.txt.

Usage: python l2f/py/train.py --build l2f/out/builds/py/E/src --variant E --seed 0 --evaluate
       python l2f/py/train.py ... --moo parts --agg upgrad [--parts 1] [--total 1] [--norm]
       python l2f/py/train.py ... --moo tasks --tasks 9 --agg task_share
       extra runtime options as KEY=VALUE, e.g. --env L2F_LANDING_CUT=1
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))  # run_log
sys.path.insert(0, str(ROOT / 'l2f'))
sys.path.insert(0, str(HERE))
import run_log  # noqa: E402
import paths as l2f_paths  # noqa: E402
from export import save_actor_h5  # noqa: E402
from networks import CRITIC_ACTIVATIONS, set_critic_activation  # noqa: E402
from moo import AGGREGATORS, MooTD3, part_factors  # noqa: E402
from td3 import TD3, ReplayBuffer, TD3Config  # noqa: E402
from early_stop import EarlyStopper  # noqa: E402

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()
BASE_ENV = dict(os.environ)  # evaluation starts from this, without the training settings (as train_mission.sh)
L2F = l2f_paths.L2F / 'learning_to_fly'
CHECKPOINTS = l2f_paths.CHECKPOINTS
MOTOR_GAIN, MOTOR_OFFSET = 0.05, 500  # per-motor mismatch of variants A-E (train_mission.sh)
# train_mission.sh's runtime settings for training
TRAIN_ENV = {'L2F_MISSION_RAMP': '800000', 'L2F_GLITCH_P': '0.003', 'L2F_DR': '1', 'L2F_DR_SCALE': '0.3'}
# train_mission.sh's ev(): 0.75 m, 0.6 m circle in 10 s, 6 ms delay, ground effect, no outer correction
EVAL_ENV = {'L2F_MISSION_H': '0.75', 'L2F_MISSION_R': '0.6', 'L2F_MISSION_P': '10', 'L2F_MISSION_V_DOWN': '0.25',
            'L2F_EVAL_GE': '1', 'L2F_EVAL_NOISE': '1', 'L2F_DR_SCALE': '0.5', 'L2F_EVAL_DELAY_MS': '6',
            'L2F_EVAL_KI': '0', 'L2F_MOTOR_GAIN': str(MOTOR_GAIN), 'L2F_MOTOR_OFFSET': str(MOTOR_OFFSET)}
# --tasks 9 / --hard (train_mission.sh HARD=1): every mission episode type 10%, free flight 20%
HARD_ENV = {f'L2F_P_{k}': '0.1' for k in ('TAKEOFF', 'LAND', 'CIRCLE', 'LINE', 'EIGHT', 'FAST_CIRCLE', 'P2P', 'GUST')}


def make_agent(args, cfg, info, weights=None):
    """TD3, or the multi-objective version for --moo."""
    dims = (info['obs_dim'], info['obs_dim_privileged'], info['action_dim'])
    if not args.moo:
        return TD3(cfg, *dims)
    objectives = None
    if args.parts == 0 and weights is not None:
        # ungrouped: every reward part that is weighted now or by the weight curriculum later
        objectives = [n for n, w in zip(info['part_names'], weights) if w != 0 or n in cfg.weight_caps]
    return MooTD3(cfg, *dims, agg=args.agg, parts=args.parts, tasks=args.tasks if args.moo == 'tasks' else 0,
                  total=args.total, norm=args.norm, objectives=objectives, grouping=args.grouping,
                  agg_start=args.agg_start, head_scale=args.head_scale, split_critic=args.split_critic,
                  critic_agg=args.critic_agg, critic_norm=args.critic_norm, critic_hidden=args.critic_hidden,
                  critic_towers=args.critic_towers, critic_norm_by=args.critic_norm_by,
                  critic_layer_norm=args.critic_layer_norm, crash_split=crash_split_of(args),
                  critic_agg_params=args.critic_agg_params, rank=args.rank,
                  critic_rank=args.critic_rank, critic_length=args.critic_length,
                  critic_norm_total=args.critic_norm_total, safety_critic=args.safety_critic,
                  critic_total_plain=args.critic_total_plain, osnmf_max_iters=args.osnmf_max_iters)


def crash_split_of(args):
    """--crash-split shares in GROUPS4 order, normalised to sum 1 (None if unset)."""
    if not args.crash_split:
        return None
    from moo import GROUPS4
    given = dict(kv.split('=') for kv in args.crash_split.split(','))
    if set(given) != set(GROUPS4):
        raise ValueError(f'--crash-split needs all of {GROUPS4}')
    v = [float(given[g]) for g in GROUPS4]
    return [x / sum(v) for x in v]


def actor_lr(args):
    """Actor learning rate: --actor-lr, else --lr, else 1e-3."""
    return args.actor_lr or args.lr or 1e-3


def critic_lr(args):
    """Critic learning rate: --critic-lr, else --lr, else 1e-3."""
    return args.critic_lr or args.lr or 1e-3


def lr_tag(args):
    """'' at the default 1e-3 (old run names stay), else _lr<both> or _alr<actor>_clr<critic>."""
    a, c = actor_lr(args), critic_lr(args)
    if a == c == 1e-3:
        return ''
    return (f'_lr{a:g}' if a == c else f'_alr{a:g}_clr{c:g}') + ('_sd' if args.scaled_decay else '')


def run_tag(args):
    """Run-folder tag: variant, MOO options, seed."""
    tag = f'py_{args.variant}'
    if args.moo == 'parts':
        tag += f'_moo{args.parts}{"r" if args.grouping == "regroup" else ""}_{args.agg}' + (f'_tot{args.total:g}' if args.total is not None else '') + \
            ('_norm' if args.norm else '') + (f'_from{args.agg_start // 1000}k' if args.agg_start else '') + ('_hs' if args.head_scale else '') + \
            ('_split' if args.split_critic else '') + (f'_cagg-{args.critic_agg.replace("_", "")}' if args.critic_agg else '') + ('_all' if args.critic_agg_params == 'all' else '') + (('_cnt' if args.critic_norm_by == 'target' else '_cn') if args.critic_norm else '') + \
            (f'_ch{args.critic_hidden}' if args.critic_hidden else '') + ('_towers' if args.critic_towers else '') + \
            ('_ln' if args.critic_layer_norm else '') + ('_csplit' if args.crash_split else '') + \
            (f'_r{args.rank}' if args.rank else '') + (f'_cr{args.critic_rank}' if args.critic_rank else '') + ('_lsum' if args.critic_length else '') + ('_ntot' if args.critic_norm_total else '') + (f'_safe{args.safety_critic}' if args.safety_critic else '') + ('_tplain' if args.critic_total_plain else '')
    elif args.moo == 'tasks':
        tag += f'_tasks{args.tasks}_{args.agg}'
    if args.osnmf_max_iters is not None:
        tag += f'_iters{args.osnmf_max_iters}'
    if args.critic_act != 'fast_tanh':
        tag += f'_c{args.critic_act}'
    if args.no_weight_curriculum:
        tag += '_nowc'
    if args.hard:
        tag += '_hard'
    if args.group_scale:
        tag += '_gs'
    if args.schedule_end is not None:
        tag += f'_end{args.schedule_end // 1000}k'
    if args.early_stop:
        tag += f'_es{args.patience}'
    return tag + lr_tag(args) + f'_s{args.seed}'


def train(args, extra_env):
    """Run the TD3 loop (td3.py) and write checkpoints; returns the run folder."""
    env = dict(TRAIN_ENV)
    mismatch = args.variant != 'I1'
    env['L2F_MOTOR_GAIN'] = str(MOTOR_GAIN if mismatch else 0)
    env['L2F_MOTOR_OFFSET'] = str(MOTOR_OFFSET if mismatch else 0)
    if args.hard or (args.moo == 'tasks' and args.tasks == 9):
        env.update(HARD_ENV)
    env.update(extra_env)
    os.environ.update(env)  # the simulator reads these when a Sim is created
    sys.path.insert(0, str(Path(args.build).resolve()))
    import l2f_sim
    info = l2f_sim.info()
    cfg = TD3Config(steps=args.steps, mission_ramp=int(env['L2F_MISSION_RAMP']), actor_lr=actor_lr(args), critic_lr=critic_lr(args),
                    decay_ref_lr=1e-3 if args.scaled_decay else None)
    waypoint_ramp = int(float(env.get('L2F_WAYPOINT_RAMP', 0)))
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # 64-unit networks: threads cost more than they save
    rng = np.random.default_rng(args.seed)
    sim = l2f_sim.Sim(1, args.seed)
    # The progress reward's part (L2F_PROGRESS_K) stays out of the buffer while it is off: an
    # extra all-zero column changes the float32 summation order of parts @ weights, and older
    # recipes would no longer reproduce bit for bit.
    optional = ('progress', 'position_z', 'linear_velocity_z', 'angular_acceleration_yaw', 'orientation_yaw', 'thrust_headroom',
                'lag', 'acc_match', 'overshoot', 'rocking', 'height_bias', 'yaw_bias')
    keep = [i for i, (n, w) in enumerate(zip(info['part_names'], sim.weights())) if n not in optional or w != 0]
    info = {**info, 'part_names': [info['part_names'][i] for i in keep]}
    # --group-scale: per-part factors on the weights the agent learns from (the weight curriculum
    # still reads and writes the simulator's own weights)
    factors = part_factors(args.group_scale, info['part_names']).astype(np.float32)
    raw_weights = lambda: np.asarray(sim.weights())[keep]
    weights_now = lambda: raw_weights() * factors
    set_critic_activation(args.critic_act)
    agent = make_agent(args, cfg, info, weights_now())
    buf = ReplayBuffer(cfg.replay_cap, info['obs_dim'], info['obs_dim_privileged'], info['action_dim'],
                       len(info['part_names']))
    names = info['part_names']
    weight_index = {k: names.index(k) for k in cfg.weight_caps}
    # off only in the untuned-reward build (REWARD=uniform); modules built before the key existed are tuned
    weight_curriculum = info.get('weight_curriculum', True)
    if weight_curriculum and args.no_weight_curriculum:
        # --no-weight-curriculum (ablation, 2026-11-29): the curriculum's final weights from step 0,
        # i.e. each weight times its factor once per 100k step it would have been applied, capped
        n = len([t for t in range(100_000, cfg.steps, 100_000) if t != cfg.steps - 1])
        w = raw_weights()
        sim.set_weights({k: min(cap, float(w[weight_index[k]]) * f ** n) for k, (f, cap) in cfg.weight_caps.items()})
        log.info('weight curriculum off: final weights from the start, %s',
                 ', '.join(f'{k} {float(raw_weights()[weight_index[k]]):.4g}' for k in cfg.weight_caps))
        weight_curriculum = False
    tag = run_tag(args) + ('' if info.get('weight_curriculum', True) else '_uniform') + ('_ss' if info.get('sensor_sim') else '')
    run = CHECKPOINTS / (STARTED_AT.strftime('%Y_%m_%d_%H_%M_%S') + f'_{tag}_{os.getpid()}')
    moo_log = run_log.csv_path(f'moo_{tag}_{os.getpid()}', script=__file__, when=STARTED_AT) if args.moo else None
    critic_log = run_log.csv_path(f'moo_critic_{tag}_{os.getpid()}', script=__file__, when=STARTED_AT) \
        if args.moo and args.critic_agg else None
    run.mkdir(parents=True, exist_ok=True)
    log.info('run %s: variant %s, seed %d, %d steps, lr actor %g critic %g, decay %s, obs %d / critic %d, %s, env %s', run.name,
             args.variant, args.seed, cfg.steps, cfg.actor_lr, cfg.critic_lr,
             'scaled with lr' if cfg.decay_ref_lr else 'fixed per update', info['obs_dim'], info['obs_dim_privileged'],
             f'MOO {args.moo} ({", ".join(agent.names)}), aggregator {args.agg}' if args.moo else 'TD3',
             ' '.join(f'{k}={v}' for k, v in sorted(env.items())))
    if args.osnmf_max_iters is not None:
        log.info('actor aggregator configuration: %r', agent.aggregator)
    end = args.schedule_end
    stopper, validate = None, None
    if args.early_stop:
        stopper = EarlyStopper(patience=args.patience, min_steps=args.min_steps, smooth=args.val_smooth,
                               min_crash=args.min_crash, min_err=args.min_err)
        evaluator = Path(args.build).resolve() / 'evaluate_robustness'
        val_env = {**extra_env, 'L2F_EVAL_DELAY_MS': str(args.val_delay)}
        val_rows, val_path = [], run / 'validation.csv'
        log.info('early stopping: validate from %d every %d steps, %d episodes x 3 conditions at %d ms, patience %d, '
                 'min steps %d, cap %d, smoothing %d, min improvement %.2f pp crashes or %.0f%% error, schedules end %s',
                 args.val_start, cfg.checkpoint_interval, args.val_episodes, args.val_delay, args.patience,
                 args.min_steps, cfg.steps, args.val_smooth, args.min_crash, 100 * args.min_err, end)

        def validate(t):
            """Validate checkpoint t; True if training should stop here."""
            ck, v0 = run / f'actor_{t:015d}.h5', time.time()
            crashes, errs = 0, []
            for dr, glitch in ((0, 0), (1, 0), (0, 0.01)):   # clean, uneven motors, 1% jumps
                c, circle, _ = evaluate_mission(ck, evaluator, args.val_episodes, val_env, dr, glitch)
                if c == '':   # never read a missing count as 0 crashes
                    raise RuntimeError(f'validation of {ck}: no crash count in the evaluator output')
                crashes += int(c)
                if circle:
                    errs.append(float(circle))
            crash_pct = 100 * crashes / (3 * args.val_episodes)
            err = sum(errs) / len(errs) if errs else float('nan')
            row = stopper.update(t, crash_pct, err)
            val_rows.append({**row, 'seconds': round(time.time() - v0, 1)})
            meta = {'best_step': stopper.best[0] if stopper.best else ''}
            fields = list(val_rows[0])
            run_log.write_csv(val_path, fields, [[r[k] for k in fields] for r in val_rows], script=__file__,
                              generated_at=datetime.now().astimezone(), meta=meta)
            log.info('validation %d: crashes %.2f%%, error %.2f cm (smoothed %s / %s), %s, wait %d/%d (%.0f s)', t,
                     crash_pct, err, fmt(row['crash_ma']), fmt(row['err_ma']),
                     'improved' if row['improved'] else 'no improvement', row['wait'], args.patience, time.time() - v0)
            return row['stop']
    episode_step, episode_return, returns = 0, 0.0, []
    done = np.array([True])
    t0 = time.time()
    for t in range(cfg.steps):
        # curriculum and checkpoint before the step, as in training.h
        ts = t if end is None else min(t, end)  # --schedule-end: the schedules see at most step `end`
        if t % 10_000 == 0:
            sim.set_progress(min(1.0, ts / cfg.mission_ramp) if cfg.mission_ramp > 0 else 1.0)
            if waypoint_ramp > 0:  # B: the waypoint jumps grow on their own (slower) schedule
                sim.set_waypoint_progress(min(1.0, ts / waypoint_ramp))
        # the 2M recipe applies the weight curriculum at 100k .. 1.9M (not at its last step) and the noise
        # decay at 500k .. 2M; --schedule-end 2000000 keeps exactly those and none later
        if weight_curriculum and t != 0 and t % 100_000 == 0 and t != cfg.steps - 1 and (end is None or t < end):
            w = raw_weights()  # indexed like names (weight_index); the curriculum works on the raw weights
            sim.set_weights({k: min(cap, float(w[weight_index[k]]) * f) for k, (f, cap) in cfg.weight_caps.items()})
        if t % 100_000 == 0 and t >= 500_000 and (end is None or t <= end):
            agent.decay_noise()
        if t % cfg.checkpoint_interval == 0:
            save_actor_h5(agent.actor, run / f'actor_{t:015d}.h5')
            if moo_log and agent.rows:
                run_log.write_csv(moo_log, agent.log_fields(), agent.rows, script=__file__,
                                  generated_at=datetime.now().astimezone())
            if critic_log and agent.critic_rows:
                run_log.write_csv(critic_log, agent.critic_log_fields(), agent.critic_rows, script=__file__,
                                  generated_at=datetime.now().astimezone())
            if stopper and t >= args.val_start and validate(t):
                break
        if t % 100_000 == 0 and t:
            log.info('step %d: mean training return %.1f over %d episodes (%.0f s)', t,
                     np.mean(returns[-200:]) if returns else float('nan'), len(returns), time.time() - t0)
        if done[0]:
            sim.reset(done)
            if t:
                returns.append(episode_return)
                if len(returns) % 500 == 0:
                    log.info('step %d: completed %d episodes; mean training return %.1f (%.0f s)',
                             t, len(returns), np.mean(returns[-200:]), time.time() - t0)
            episode_step, episode_return = 0, 0.0
        obs, obs_p = sim.observe()
        act = agent.act(obs, rng)
        out = sim.step(act)
        buf.add(obs, obs_p, act, out['parts'][:, keep], out['next_obs'], out['next_obs_privileged'], out['terminated'],
                out['task'])
        episode_step += 1
        episode_return += float(out['reward'][0])
        done = out['terminated'] | (episode_step == cfg.step_limit)
        agent.update(t, buf, rng, names, weights_now())
    if stopper:
        best = stopper.best[0] if stopper.best else None
        stopped = bool(val_rows and val_rows[-1]['stop'])
        log.info('early stopping: %s at step %d; best checkpoint %s', 'stopped' if stopped else 'reached the cap',
                 val_rows[-1]['step'] if val_rows else t, best)
        (run / 'best_checkpoint.txt').write_text(
            f'{run / f"actor_{best:015d}.h5" if best is not None else ""}\n'
            f'best_step {best}\nlast_step {val_rows[-1]["step"] if val_rows else t}\n'
            f'reason {"patience" if stopped else "cap"}\n')
    log.info('Training took: %.1f s', time.time() - t0)
    if moo_log and agent.rows:
        run_log.write_csv(moo_log, agent.log_fields(), agent.rows, script=__file__,
                          generated_at=datetime.now().astimezone())
        log.info('MOO gradient log: %s', moo_log)
    if critic_log and agent.critic_rows:
        run_log.write_csv(critic_log, agent.critic_log_fields(), agent.critic_rows, script=__file__,
                          generated_at=datetime.now().astimezone())
        log.info('MOO critic gradient log: %s', critic_log)
    return run, env


def fmt(x):
    return 'n/a' if x is None else f'{x:.2f}'


def first_number(text, prefix):
    """The number right after `prefix` in text (as train_mission.sh's first_number)."""
    i = text.find(prefix)
    if i < 0:
        return ''
    j = i + len(prefix)
    while j < len(text) and text[j] == ' ':
        j += 1
    k = j
    while k < len(text) and (text[k].isdigit() or text[k] == '.'):
        k += 1
    return text[j:k]


def evaluate_mission(checkpoint, evaluator, episodes, extra_env, dr=0, glitch=0):
    """Return the crash count, circle error in cm, and hover jitter as reported by the evaluator."""
    # Later entries win, so --env can override EVAL_ENV (e.g. L2F_EVAL_DELAY_MS).
    env = {**BASE_ENV, **EVAL_ENV, **extra_env, 'L2F_EVAL_DR': str(dr), 'L2F_GLITCH_P': str(glitch)}
    result = subprocess.run([str(evaluator), str(checkpoint), str(episodes), 'mission'], env=env,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Mission evaluation failed for {checkpoint}: {result.stderr.strip()}')
    out = result.stdout
    circle = next((first_number(line, 'tracking error mean') for line in out.splitlines()
                   if line.strip().startswith('circle')), '')
    return first_number(out, 'crashed '), circle, first_number(out, 'metric) ')


def evaluate(run, evaluator, episodes, extra_env):
    """train_mission.sh's checkpoint table: clean / randomized / 1% jumps per checkpoint."""
    def ev(ck, dr, glitch):
        crashes, circle, jitter = evaluate_mission(ck, evaluator, episodes, extra_env, dr, glitch)
        return f"crash {crashes:>2} circle {circle:>5} cm jitter {jitter}"
    log.info('checkpoint   clean                             | randomized                        | jumps 1%')
    for ck in sorted(run.glob('actor_*.h5'))[-11:]:
        step = int(ck.stem.split('_')[1])
        log.info('%d  %s | %s | %s', step, ev(ck, 0, 0), ev(ck, 1, 0), ev(ck, 0, 0.01))


def main():
    """Parse the options, train, and evaluate."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--build', required=True, help='build folder holding l2f_sim (and evaluate_robustness)')
    parser.add_argument('--variant', default='E', help='I1 (no motor mismatch) or A-E (mismatch), as train_mission.sh')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=2_000_001)
    parser.add_argument('--lr', type=float, help='Adam learning rate of actor and critics (default 1e-3, as rl_tools)')
    parser.add_argument('--actor-lr', type=float, help='actor learning rate (overrides --lr)')
    parser.add_argument('--critic-lr', type=float, help='critic learning rate (overrides --lr)')
    parser.add_argument('--scaled-decay', action='store_true',
                        help='weight decay per update scales with the learning rate (standard AdamW; same as default at 1e-3)')
    parser.add_argument('--env', action='append', default=[], help='extra runtime option KEY=VALUE')
    parser.add_argument('--schedule-end', type=int,
                        help='freeze the mission ramp, weight curriculum and noise decay at their values at this step '
                        '(LR sweep: 2000000, the recipe\'s end; identical to the recipe up to that step)')
    parser.add_argument('--early-stop', action='store_true',
                        help='validate checkpoints and stop by patience (early_stop.py); --steps is the cap')
    parser.add_argument('--patience', type=int, default=5, help='--early-stop: validations without improvement')
    parser.add_argument('--min-steps', type=int, default=2_000_000, help='--early-stop: never stop before this step')
    parser.add_argument('--val-start', type=int, default=1_000_000, help='--early-stop: first validated checkpoint')
    parser.add_argument('--val-episodes', type=int, default=1000,
                        help='--early-stop: episodes per condition (1000: smoothed crash-rate noise ~0.2 pp, below '
                        '--min-crash; 100 is too noisy; ~45 s per validation on the Dell)')
    parser.add_argument('--val-delay', type=int, default=6, help='--early-stop: estimate delay of the validation (ms)')
    parser.add_argument('--val-smooth', type=int, default=3, help='--early-stop: validations in the moving average')
    parser.add_argument('--min-crash', type=float, default=0.5,
                        help='--early-stop: crash-rate improvement that counts (percentage points)')
    parser.add_argument('--min-err', type=float, default=0.02,
                        help='--early-stop: tracking-error improvement that counts, at equal crash rate (fraction)')
    parser.add_argument('--evaluate', action='store_true', help='score the late checkpoints afterwards')
    parser.add_argument('--evaluate-run', type=Path, help='only score the checkpoints of this run folder')
    parser.add_argument('--moo', choices=['parts', 'tasks'], help='multi-objective TD3 (moo.py): framing A or B')
    parser.add_argument('--agg', default='sum', choices=AGGREGATORS, help='TorchJD aggregator (--moo)')
    parser.add_argument('--rank', type=int, help='--agg svd_pga / osnmf_pga: at most this many principal '
                        'directions (default: all with a non-negligible eigenvalue)')
    parser.add_argument('--critic-rank', type=int, help='--critic-agg svd_pga / osnmf_pga: at most this many '
                        'principal directions on the critic\'s shared layers (default: all)')
    parser.add_argument('--critic-length', choices=['sum'], help='--critic-agg: keep the aggregated direction on '
                        'the shared layers but give the step the length of the plain sum of the gradients')
    parser.add_argument('--osnmf-max-iters', type=int,
                        help='maximum factorization iterations for the actor OS-NMF-PGA aggregator (library default: 30)')
    parser.add_argument('--group-scale', default='',
                        help='factors on the reward groups, "time=a,precision=b,efficiency=c,safety=d" (the crash '
                        'penalty is not scaled); reward_check.py prints the factors that equalise the groups')
    parser.add_argument('--head-scale', action='store_true',
                        help='--moo parts: critic outputs x 1/k and initial output layer x sqrt(k), so the summed '
                        'value has TD3\'s step size and starting spread')
    parser.add_argument('--split-critic', action='store_true',
                        help='--moo parts: one separate critic network per group (no shared hidden layers)')
    parser.add_argument('--critic-agg', choices=[a for a in AGGREGATORS if a not in ('task_share', 'mean')],
                        help='--moo parts, shared critic: aggregate the per-group critic-loss gradients on the '
                        'shared hidden layers with this TorchJD aggregator (sum = the plain critic loss)')
    parser.add_argument('--critic-norm', action='store_true',
                        help='--critic-agg: divide each group\'s TD error by its running RMS (losses about 1)')
    parser.add_argument('--safety-critic', type=int, metavar='WIDTH',
                        help='--parts 0: survival in its own critic network of this width, the other objectives '
                        'as heads of one shared network (--critic-hidden); --critic-agg acts on the shared one')
    parser.add_argument('--critic-total-plain', action='store_true',
                        help='--critic-agg with --total: add the total objective\'s gradient plainly instead of aggregating it')
    parser.add_argument('--critic-norm-total', action='store_true',
                        help='--critic-norm with --total: normalise the total objective too (default: real units)')
    parser.add_argument('--critic-norm-by', default='error', choices=['error', 'target'],
                        help='--critic-norm: divide by the running RMS of the TD error (error) or the running std '
                        'of the TD targets (target)')
    parser.add_argument('--critic-agg-params', default='shared', choices=['shared', 'all'],
                        help='--critic-agg: aggregate on the shared hidden layers (default) or on all critic '
                        'parameters, heads included (SAC-D-CAGrad)')
    parser.add_argument('--critic-act', default='fast_tanh', choices=list(CRITIC_ACTIVATIONS),
                        help='critic hidden activation (TD3 and MOO; the actor keeps FAST_TANH)')
    parser.add_argument('--no-weight-curriculum', action='store_true',
                        help='ablation: the weight curriculum\'s final reward weights from step 0')
    parser.add_argument('--critic-layer-norm', action='store_true',
                        help='--moo parts: LayerNorm before each critic hidden activation (shared or split critic)')
    parser.add_argument('--crash-split', default='',
                        help='--moo parts --parts 4: split the terminal reward (crash penalty) across the groups, '
                        '"time=a,precision=b,efficiency=c,safety=d" (normalised to sum 1); default: all to safety')
    parser.add_argument('--critic-hidden', type=int,
                        help='--moo parts: width of the shared critic\'s hidden layers (default: --hidden, 64)')
    parser.add_argument('--critic-towers', action='store_true',
                        help='--moo parts: critic with a shared first layer and a separate second layer and '
                        'output per group')
    parser.add_argument('--agg-start', type=int, default=0,
                        help='--moo: the plain sum until this step, then --agg (0: --agg from the start)')
    parser.add_argument('--parts', type=int, default=8, choices=[0, 1, 3, 4, 5, 8], help='--moo parts: 8 objectives, 3 groups '
                        '(tracking, smoothness, safety), 4 groups (time, precision, efficiency, safety), 0 (ungrouped: one '
                        'objective per weighted reward part) or 1 (all merged: the MOO code path on the scalar '
                        'reward, must match TD3)')
    parser.add_argument('--grouping', default='default', choices=['default', 'regroup'],
                        help='--moo parts: regroup = crash, progress, effort, limits (--parts 4) + energy (--parts 5)')
    parser.add_argument('--tasks', type=int, default=5, choices=[5, 9], help='--moo tasks: episode types')
    parser.add_argument('--total', type=float, help='--moo parts: critic loss on the total error too')
    parser.add_argument('--norm', action='store_true', help='--moo parts: outputs scaled to O(1)')
    parser.add_argument('--hard', action='store_true', help='the harder episode mix of --tasks 9 (HARD=1)')
    parser.add_argument('--episodes', type=int, default=15, help='evaluation episodes per condition')
    args = parser.parse_args()
    if args.osnmf_max_iters is not None:
        if not args.moo or args.agg != 'osnmf_pga':
            parser.error('--osnmf-max-iters requires --moo and --agg osnmf_pga')
        if args.osnmf_max_iters < 1:
            parser.error('--osnmf-max-iters must be a positive integer')
    if (args.critic_agg or args.critic_norm or args.critic_hidden or args.critic_towers or args.critic_layer_norm
            or args.crash_split or args.rank or args.critic_rank or args.critic_length or args.critic_norm_total or args.safety_critic or args.critic_total_plain) and args.moo != 'parts':
        parser.error('the --critic-* options, --crash-split and --rank need --moo parts')
    if args.early_stop and args.val_start % 100_000:
        parser.error('--val-start must be a multiple of the checkpoint interval (100000)')
    extra = dict(kv.split('=', 1) for kv in args.env)
    if args.evaluate_run:
        evaluate(args.evaluate_run, Path(args.build) / 'evaluate_robustness', args.episodes, extra)
        return
    run, _ = train(args, extra)
    if args.evaluate:
        evaluate(run, Path(args.build) / 'evaluate_robustness', args.episodes, extra)


if __name__ == '__main__':
    main()
