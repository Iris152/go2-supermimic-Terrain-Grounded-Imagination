# Copyright (c) 2026-2027 zh
"""内容：编译可微想象单步与完整返回递推，保留末端价值导数及固定目标。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .compilation import compile_kernel
from .interfaces import TaskState, append_history


@dataclass
class ImaginedData:
    objective: Tensor
    rewards: Tensor
    failures: Tensor
    features: Tensor
    survival: Tensor
    discounted_reward: Tensor
    bootstrap: Tensor
    survivals: Tensor
    gradient_cut_share: Tensor
    log_probabilities: Tensor


def conditional_gaussian_log_probability(actor, history: Tensor, sampled_action: Tensor,
                                         standard_deviation: float) -> Tensor:
    """对固定历史和采样动作求条件高斯分数，只有策略参数接收梯度。"""
    mean = actor(history.detach())
    noise = (sampled_action.detach() - mean) / standard_deviation
    return -0.5 * noise.square().sum(-1)


def likelihood_ratio_loss(log_probabilities: Tensor, advantages: Tensor, survivals: Tensor,
                          coefficient: float) -> tuple[Tensor, Tensor]:
    """用未截断 λ-return 优势补偿事件切断后的策略梯度信用。"""
    advantages = advantages.detach()
    normalized_advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
    loss = -coefficient * (survivals.detach() * log_probabilities * normalized_advantages).mean()
    return loss, normalized_advantages


def event_gated_return(rewards, failures, values, cuts, gamma):
    """在门控事件后，用下一个状态的价值替代后续模型回报。"""
    tail = values[:, -1]
    for step in reversed(range(rewards.shape[1])):
        tail = rewards[:, step] + gamma * (1 - failures[:, step]) * torch.where(cuts[:, step], values[:, step + 1], tail)
    return tail


class Imagination:
    def __init__(self, task, actor, model, critic, config):
        self.task, self.actor, self.model, self.critic, self.config = task, actor, model, critic, config
        self.event_gated = task.event_gated_return
        self.step = (compile_kernel(self._step, config.compile_backend,
                                    fallback_random=False, emulate_precision_casts=False)
                     if config.compile_imagination else self._step)
        self.endpoint = (compile_kernel(self._endpoint, config.compile_backend,
                                        fallback_random=False, emulate_precision_casts=False)
                         if config.compile_imagination else self._endpoint)
        self._return_kernel = (compile_kernel(self._lambda_returns, config.compile_backend)
                               if config.compile_imagination else self._lambda_returns)

    def _step(self, state: TaskState, history: Tensor, ground_z: Tensor):
        action_mean = self.actor(history)
        noise = self.config.imagination_action_noise
        action = action_mean + noise * torch.randn_like(action_mean) if noise > 0 else action_mean
        log_probability = (conditional_gaussian_log_probability(self.actor, history, action, noise)
                           if self.config.likelihood_ratio_coef > 0 else action_mean.new_zeros(action_mean.shape[0]))
        scan = self.task.terrain_scan(state, ground_z)
        geometry = self.task.grounded_geometry.query(self.task, state, ground_z) if self.task.grounded else None
        with torch.set_grad_enabled(self.event_gated):
            features = self.task.privileged_from_scan(state, scan, geometry)
        delta = self.model.predict_transition(state, action, ground_z, scan=scan, geometry=geometry)
        physical, next_ground_z = self.task.integrate_imagination(state, action, delta, ground_z)
        predicted = self.task.advance(state, action, physical)
        failure = self.task.soft_termination(predicted)
        reward = self.task.reward(state, action, predicted, failure)
        frame = self.task.observe(predicted, noisy=True)
        cut = self.task.policy_gradient_cut(state, predicted) if self.event_gated else None
        return predicted, append_history(history, frame), reward, failure, features, next_ground_z, cut, log_probability

    def _endpoint(self, state: TaskState, ground_z: Tensor):
        """末端价值保留机身高度导数及地形 relief 的停止梯度。"""
        geometry = self.task.grounded_geometry.query(self.task, state, ground_z) if self.task.grounded else None
        features = self.task.privileged_from_scan(state, self.task.terrain_scan(state, ground_z), geometry)
        return features, self.critic(features)

    def rollout(self, seed) -> ImaginedData:
        cfg = self.config
        state, history = seed.state, seed.history
        ground_z = self.task.prepare_imagination(state)
        survival = torch.ones(history.shape[0], device=history.device)
        discounted = torch.zeros_like(survival)
        rewards, failures, features, survivals, cuts, log_probabilities = [], [], [], [], [], []
        for index in range(cfg.horizon):
            survivals.append(survival)
            state, history, reward, failure, feature, ground_z, cut, log_probability = self.step(
                state, history, ground_z)
            discounted = discounted + cfg.gamma ** index * survival * reward
            if self.event_gated:
                cuts.append(cut)
            survival = survival * (1 - failure)
            rewards.append(reward)
            failures.append(failure)
            features.append(feature)
            log_probabilities.append(log_probability)
        endpoint, endpoint_value = self.endpoint(state, ground_z)
        bootstrap = cfg.gamma ** cfg.horizon * survival * endpoint_value
        features.append(endpoint.detach())
        survivals.append(survival)
        rewards, failures, features = (torch.stack(items, dim=1) for items in (rewards, failures, features))
        objective = discounted + bootstrap
        cut_share = discounted.new_zeros(())
        if self.event_gated:
            cut_mask = torch.stack(cuts, dim=1)
            cut_share = cut_mask.float().mean()
            values = torch.cat((self.critic(features[:, 1:-1]), endpoint_value[:, None]), dim=1)
            values = torch.cat((torch.zeros_like(endpoint_value[:, None]), values), dim=1)
            objective = event_gated_return(rewards, failures, values, cut_mask, cfg.gamma)
            bootstrap = objective - discounted
        return ImaginedData(objective, rewards.detach(), failures.detach(), features.detach(), survival,
                            discounted, bootstrap, torch.stack(survivals, dim=1).detach(), cut_share,
                            torch.stack(log_probabilities, dim=1))

    @torch.no_grad()
    def lambda_returns(self, data: ImaginedData) -> tuple[Tensor, Tensor]:
        return self._return_kernel(data)

    @torch.no_grad()
    def _lambda_returns(self, data: ImaginedData) -> tuple[Tensor, Tensor]:
        """固定价值快照；按参考对累计存活做比值，保留其低存活数值语义。"""
        values = self.critic(data.features)
        targets = torch.empty_like(data.rewards)
        tail = values[:, -1]
        for step in reversed(range(self.config.horizon)):
            continuation = data.survivals[:, step + 1] / data.survivals[:, step].clamp_min(1e-6)
            tail = data.rewards[:, step] + self.config.gamma * continuation * (
                (1 - self.config.lam) * values[:, step + 1] + self.config.lam * tail)
            targets[:, step] = tail
        return targets, values[:, :-1]

