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
    policy_gradient_cuts: Tensor


def event_gated_return(rewards, failures, values, cuts, gamma):
    """门控事件保留本步奖励和下一状态价值的梯度，并截断更远的想象回报。"""
    tail = values[:, -1]
    for step in reversed(range(rewards.shape[1])):
        continuation = torch.where(cuts[:, step] > 0, values[:, step + 1], tail)
        tail = rewards[:, step] + gamma * (1 - failures[:, step]) * continuation
    return tail


class Imagination:
    def __init__(self, task, actor, model, critic, config):
        self.task, self.actor, self.model, self.critic, self.config = task, actor, model, critic, config
        self.event_gated_return = task.event_gated_return
        self.step = (torch.compile(self._step, backend=config.compile_backend, dynamic=False)
                     if config.compile_imagination else self._step)
        self._return_kernel = (compile_kernel(self._lambda_returns, config.compile_backend)
                               if config.compile_imagination else self._lambda_returns)

    def _step(self, state: TaskState, history: Tensor):
        action = self.actor(history)
        if self.event_gated_return:
            features = self.task.privileged(state)
        else:
            with torch.no_grad():
                features = self.task.privileged(state)
        predicted = self.model(state, action)
        failure = self.task.soft_termination(predicted)
        reward = self.task.reward(state, action, predicted, failure)
        frame = self.task.observe(predicted, noisy=True)
        return predicted, append_history(history, frame), reward, failure, features

    def rollout(self, seed) -> ImaginedData:
        cfg = self.config
        state, history = seed.state, seed.history
        survival = torch.ones(history.shape[0], device=history.device)
        discounted = torch.zeros_like(survival)
        rewards, failures, features, survivals, cuts = [], [], [], [], []
        for step in range(cfg.horizon):
            survivals.append(survival)
            previous_state = state
            state, history, reward, failure, feature = self.step(state, history)
            discounted = discounted + cfg.gamma ** step * survival * reward
            survival = survival * (1 - failure)
            rewards.append(reward)
            failures.append(failure)
            features.append(feature)
            if self.event_gated_return:
                cuts.append(self.task.policy_gradient_cut(previous_state, state))
        endpoint = self.task.privileged(state)
        features.append(endpoint)
        survivals.append(survival)
        features = torch.stack(features, dim=1)
        rewards, failures = torch.stack(rewards, dim=1), torch.stack(failures, dim=1)
        if self.event_gated_return:
            policy_gradient_cuts = torch.stack(cuts, dim=1)
            values = self.critic(features)
            objective = event_gated_return(rewards, failures, values, policy_gradient_cuts, cfg.gamma)
            bootstrap = objective - discounted
        else:
            policy_gradient_cuts = torch.zeros_like(rewards)
            bootstrap = cfg.gamma ** cfg.horizon * survival * self.critic(endpoint)
            objective = discounted + bootstrap
        return ImaginedData(objective, rewards.detach(), failures.detach(), features.detach(), survival, discounted,
                            bootstrap,
                            torch.stack(survivals, dim=1).detach(), policy_gradient_cuts)

    @torch.no_grad()
    def lambda_returns(self, data: ImaginedData) -> Tensor:
        return self._return_kernel(data)

    @torch.no_grad()
    def _lambda_returns(self, data: ImaginedData) -> Tensor:
        """固定价值快照；按参考对累计存活做比值，保留其低存活数值语义。"""
        values = self.critic(data.features)
        targets = torch.empty_like(data.rewards)
        tail = values[:, -1]
        for step in reversed(range(self.config.horizon)):
            continuation = data.survivals[:, step + 1] / data.survivals[:, step].clamp_min(1e-6)
            tail = data.rewards[:, step] + self.config.gamma * continuation * (
                (1 - self.config.lam) * values[:, step + 1] + self.config.lam * tail)
            targets[:, step] = tail
        return targets

