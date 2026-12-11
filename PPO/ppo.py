"""On-policy PPO with a scalar or reward-decomposed value function."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torchjd.autojac import backward, jac_to_grad

from moo import MooTD3, make_aggregator
from networks import Actor, CRITIC_ACTIVATIONS, MLP


@dataclass
class Rollout:
    obs: torch.Tensor
    privileged: torch.Tensor
    next_privileged: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    done: torch.Tensor


def action_log_prob(actions, mean, log_std):
    """Log probability under a Gaussian censored at the motor limits."""
    inverse_std = (-log_std).exp()
    z = (actions - mean) * inverse_std
    density = -0.5 * (z.square() + math.log(2 * math.pi)) - log_std
    lower_mass = torch.special.log_ndtr((-1 - mean) * inverse_std)
    upper_mass = torch.special.log_ndtr((mean - 1) * inverse_std)
    return torch.where(actions <= -1, lower_mass, torch.where(actions >= 1, upper_mass, density)).sum(-1)


def gae(rewards, values, next_values, terminated, done):
    """Bootstrap timeouts and stop the trace before either kind of reset."""
    deltas = rewards + 0.99 * next_values * (~terminated[:, None]) - values
    advantages = torch.empty_like(deltas)
    trace = torch.zeros_like(values[0])
    for t in reversed(range(len(deltas))):
        trace = deltas[t] + (0.99 * 0.95) * trace * (~done[t])
        advantages[t] = trace
    return advantages


def policy_losses(ratio, advantages):
    """Use the scalar PPO clipping decision for every objective on a sample."""
    clipped = ratio.clamp(0.8, 1.2)
    use_clip = (ratio - clipped) * advantages.sum(dim=1) > 0
    factor = torch.where(use_clip, clipped, ratio)
    return -(factor[:, None] * advantages).mean(dim=0)


class PPO:
    def __init__(self, args, info, objectives):
        self.actor = Actor(info['obs_dim'], info['action_dim'])
        self.log_std = nn.Parameter(torch.full((info['action_dim'],), math.log(args.initial_action_std)))
        width = args.critic_hidden
        activation = CRITIC_ACTIVATIONS[args.critic_act]
        n = len(objectives)
        self.values = nn.ModuleList(
            MLP(info['obs_dim_privileged'], 1 if args.split_critic else n, width, act=activation)
            for _ in range(n if args.split_critic else 1)
        )
        self.actor_params = [*self.actor.parameters(), self.log_std]
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=args.actor_lr, eps=1e-5)
        self.value_opt = torch.optim.Adam(self.values.parameters(), lr=args.critic_lr, eps=1e-5)
        self.actions_rng = torch.Generator().manual_seed(args.seed)
        self.shuffle_rng = torch.Generator().manual_seed(args.seed + 1)
        self.aggregator = make_aggregator(args.agg, n, args.rank, args.osnmf_max_iters) if args.moo else None
        self.total = args.total
        self.batch = args.batch
        self.epochs = args.epochs
        self.objectives = objectives
        self.updates = 0
        self.rows = []

    def value(self, observations):
        return torch.cat([model(observations) for model in self.values], dim=-1)

    @torch.no_grad()
    def act(self, obs):
        mean = self.actor(obs)
        log_std = self.log_std.clamp(-5, 1)
        noise = torch.randn(mean.shape, generator=self.actions_rng)
        actions = (mean + log_std.exp() * noise).clamp(-1, 1)
        return actions, action_log_prob(actions, mean, log_std)

    def update(self, rollout, step):
        with torch.no_grad():
            values = self.value(rollout.privileged)
            advantages = gae(rollout.rewards, values, self.value(rollout.next_privileged),
                             rollout.terminated, rollout.done)
            returns = values + advantages
            # A common scale preserves the original relative weighting of reward terms.
            scale = advantages.sum(dim=1).std(unbiased=False).clamp_min(1e-8)
            advantages = (advantages - advantages.mean(dim=0)) / scale

        n = len(returns)
        for _ in range(self.epochs):
            for idx in torch.randperm(n, generator=self.shuffle_rng).split(self.batch):
                self.actor_opt.zero_grad(set_to_none=True)
                mean = self.actor(rollout.obs[idx])
                log_prob = action_log_prob(rollout.actions[idx], mean, self.log_std.clamp(-5, 1))
                ratio = (log_prob - rollout.log_probs[idx]).exp()
                losses = policy_losses(ratio, advantages[idx])
                if self.aggregator is None:
                    losses.sum().backward()
                else:
                    backward(list(losses.unbind()), inputs=self.actor_params)
                    self.updates += 1
                    record = self.updates == 1 or self.updates % 50 == 0
                    weights = jac_to_grad(self.actor_params, self.aggregator, retain_jac=record)
                    if record:
                        stats = MooTD3.gradient_stats(self.actor_params, weights, len(self.objectives))
                        self.rows.append([step, self.updates, *stats])
                nn.utils.clip_grad_norm_(self.actor_params, 0.5, error_if_nonfinite=True)
                self.actor_opt.step()
                with torch.no_grad():
                    self.log_std.clamp_(-5, 1)

                self.value_opt.zero_grad(set_to_none=True)
                error = self.value(rollout.privileged[idx]) - returns[idx]
                loss = error.square().sum(dim=1).mean()
                if self.total is not None:
                    loss = error.sum(dim=1).square().mean() + self.total * loss
                (0.5 * loss).backward()
                nn.utils.clip_grad_norm_(self.values.parameters(), 0.5, error_if_nonfinite=True)
                self.value_opt.step()

    def gradient_fields(self):
        names = self.objectives
        return (['step', 'update'] + [f'norm_{name}' for name in names] + [f'weight_{name}' for name in names]
                + [f'cos_{a}_{b}' for i, a in enumerate(names) for b in names[i + 1:]]
                + ['step_norm', 'check_rel_error'])
