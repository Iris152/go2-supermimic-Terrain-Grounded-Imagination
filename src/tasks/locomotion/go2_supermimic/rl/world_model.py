# Copyright (c) 2026-2027 zh
"""内容：分离Go2残差输出与物理增量统计，保留通用自回归监督和接触概率语义。"""

import torch

from agents.supermimic.world_model import RunningNorm, WorldModel
from agents.supermimic.interfaces import TaskState

from ..mdp.reference_state import GENERALIZED_DELTA_DIM, MODEL_CONTACT


class Go2WorldModel(WorldModel):
    """BlinkMimic的残差／增量双统计；接触logit使用单位尺度。"""

    def __init__(self, task, hidden):
        super().__init__(task, hidden)
        # 与来源残差模型一致，初始输出为归一化目标均值。
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.increment_norm = RunningNorm(task.spec.delta_dim)
        # 来源BlinkMimic d264658 train.py ERR_FLOOR；顺序为p、旋转、v、w、q、qd。
        self.register_buffer("core_error_floor", torch.tensor(
            [3e-3] * 3 + [5e-3] * 3 + [2e-2] * 3 + [5e-2] * 3 + [3e-3] * 12 + [5e-2] * 12))

    @torch.no_grad()
    def prepare_statistics(self, state, action, target, mask=None):
        return (*super().prepare_statistics(state, action, target, mask),
                self.increment_norm.prepare_update(self.task.model_increment(state, target), mask))

    @torch.no_grad()
    def apply_statistics(self, statistics):
        super().apply_statistics(statistics)
        self.increment_norm.apply_update(statistics[2])
        active = statistics[1].count > 0
        for norm in (self.output_norm, self.increment_norm):
            mean, variance = norm.mean[MODEL_CONTACT], norm.var[MODEL_CONTACT]
            mean.copy_(torch.where(active, 0, mean))
            variance.copy_(torch.where(active, 1, variance))

    def loss_scale(self):
        # 核心物理误差使用参考下限；任务辅助量继续采用原有标准差尺度。
        scale = self.increment_norm.var.sqrt() + 1e-6
        core = torch.maximum((self.increment_norm.var[:GENERALIZED_DELTA_DIM] + 1e-8).sqrt(), self.core_error_floor)
        return torch.cat((core, scale[GENERALIZED_DELTA_DIM:]), -1)

    def _loss(self, window):
        """只回喂预测物理量，跳过会被记录值覆盖的命令推进及末步 FK。"""
        task = self.task
        current = recorded = window.initial
        ground_z = task.prepare_imagination(current)
        scale = self.loss_scale()
        total = current.physical.new_zeros(())
        steps = window.actions.shape[1]
        for step in range(steps):
            target = window.targets.index((slice(None), step))
            action = window.actions[:, step]
            delta = self.predict_delta(task.supervised_model_input(current, action, recorded))
            generalized = task.dynamics.integrate(task.generalized_state(current, ground_z),
                                                   delta[:, :GENERALIZED_DELTA_DIM])
            next_ground_z = task.surface_height(generalized[0][:, :2])
            auxiliary = task.predicted_auxiliary(delta)
            predicted = task.canonical_generalized(generalized, next_ground_z)
            error = torch.cat((task.dynamics.error(predicted, task.generalized_state(target)),
                               auxiliary - task.independent_auxiliary(target)), -1) / scale
            total = total + (error.square().mean(-1) * window.valid[:, step]).sum()
            if step + 1 < steps:
                physical = task.physical_state(generalized, auxiliary, next_ground_z)
                current = TaskState(physical, target.memory, target.command, target.context)
                recorded = target
                ground_z = next_ground_z
        return total / window.valid.sum().clamp_min(1)
