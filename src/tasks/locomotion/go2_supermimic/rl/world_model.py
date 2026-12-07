# Copyright (c) 2026-2027 zh
"""内容：分离Go2残差输出与物理增量统计，保留通用自回归监督和接触概率语义。"""

import torch

from agents.supermimic.world_model import RunningNorm, WorldModel
from agents.supermimic.interfaces import TaskState

from ..mdp.grounded_geometry import Go2GroundedGeometry
from ..mdp.reference_state import GENERALIZED_DELTA_DIM, MODEL_BODY_FORCE, MODEL_CONTACT, MODEL_FOOT_FORCE


def constrain_contact_forces(parameters, geometry, *, gate_distance, gate_softness, friction, force_scale):
    """按地形间隙门控载荷，并把切向分量限制在库仑摩擦锥内。"""
    clearance = geometry["contact_clearance"]
    probability = torch.sigmoid((gate_distance - clearance) / gate_softness)
    probability = probability * torch.sigmoid(parameters[..., 0])
    normal_load = probability * torch.nn.functional.softplus(parameters[..., 1]) * force_scale
    rotation = geometry["rotation"]
    yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    tangent_heading = parameters[..., 2:5]
    tangent = torch.stack((
        yaw.cos()[..., None] * tangent_heading[..., 0] - yaw.sin()[..., None] * tangent_heading[..., 1],
        yaw.sin()[..., None] * tangent_heading[..., 0] + yaw.cos()[..., None] * tangent_heading[..., 1],
        tangent_heading[..., 2],
    ), -1)
    normal = geometry["contact_normal"]
    tangent = tangent - (tangent * normal).sum(-1, keepdim=True) * normal
    tangent_norm = torch.sqrt(tangent.square().sum(-1, keepdim=True) + 1e-8)
    friction_factor = friction * torch.tanh(tangent_norm)
    force = normal_load.unsqueeze(-1) * (normal + friction_factor * tangent / tangent_norm)
    return probability, force


def generalized_contact_force(geometry, contact_force):
    """以世界系接触点和力计算机身系基座广义力及关节力矩。"""
    state_position = geometry["position"]
    state_rotation = geometry["rotation"]
    force_world = contact_force.sum(-2)
    moment_world = torch.cross(geometry["contact_point"] - state_position.unsqueeze(-2),
                               contact_force, dim=-1).sum(-2)
    axes = geometry["joint_axes"]
    origins = geometry["joint_origins"]
    lever = geometry["contact_point"].unsqueeze(-2) - origins.unsqueeze(-3)
    joint_torque = (axes.unsqueeze(-3) * torch.cross(
        lever, contact_force.unsqueeze(-2).expand_as(lever), dim=-1)).sum(-1)
    joint_torque = (joint_torque * geometry["joint_mask"]).sum(-2)
    force_body = (state_rotation.transpose(-1, -2) @ force_world.unsqueeze(-1)).squeeze(-1)
    moment_body = (state_rotation.transpose(-1, -2) @ moment_world.unsqueeze(-1)).squeeze(-1)
    generalized_force = torch.cat((force_body, moment_body, joint_torque), -1)
    return generalized_force


class Go2WorldModel(WorldModel):
    """BlinkMimic的残差／增量双统计；接触logit使用单位尺度。"""

    def __init__(self, task, hidden):
        super().__init__(task, hidden)
        self.grounded = task.grounded
        exp = task.cfg.experiment
        self.dynamic_query = exp.grounded_dynamic_query
        self.structured_contact = self.grounded and exp.grounded_contact_forces
        self.contact_count = Go2GroundedGeometry.BODY_GROUPS
        self.contact_parameter_dim = self.contact_count * 5
        self.generalized_force_dim = 18
        if self.structured_contact:
            output_size = task.spec.delta_dim + self.contact_parameter_dim + GENERALIZED_DELTA_DIM * self.generalized_force_dim
            self.net[-1] = torch.nn.Linear(self.net[-1].in_features, output_size)
            self.register_buffer("contact_scale", torch.tensor(exp.contact_force_scale))
            self.register_buffer("contact_friction", torch.tensor(exp.contact_friction))
            self.register_buffer("contact_gate_distance", torch.tensor(exp.contact_gate_distance))
            self.register_buffer("contact_gate_softness", torch.tensor(exp.contact_gate_softness))
        # 结构化输出的自由残差和接触响应矩阵从零开始。
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.increment_norm = RunningNorm(task.spec.delta_dim)
        # 来源BlinkMimic d264658 train.py ERR_FLOOR；顺序为p、旋转、v、w、q、qd。
        self.register_buffer("core_error_floor", torch.tensor(
            [3e-3] * 3 + [5e-3] * 3 + [2e-2] * 3 + [5e-2] * 3 + [3e-3] * 12 + [5e-2] * 12))

    def forward(self, state, action, recorded_current=None):
        ground_z = self.task.prepare_imagination(state)
        delta = self.predict_transition(state, action, ground_z, recorded_current=recorded_current)
        physical, _ = self.task.integrate_imagination(state, action, delta, ground_z)
        return self.task.advance(state, action, physical)

    def predict_transition(self, state, action, ground_z, *, recorded_current=None, scan=None, geometry=None):
        task = self.task
        if not self.grounded:
            inputs = (task.model_input_from_scan(state, action, task.terrain_scan(state, ground_z) if scan is None else scan)
                      if recorded_current is None else task.supervised_model_input(state, action, recorded_current))
            return self.predict_delta(inputs)
        if geometry is None:
            geometry = task.grounded_geometry.query(task, state, ground_z)
        if recorded_current is not None and not self.dynamic_query:
            inputs = task.supervised_model_input(state, action, recorded_current)
        else:
            if scan is None:
                scan = task.terrain_scan(state, ground_z)
            inputs = task.model_input_from_scan(state, action, scan, geometry)
        if not self.structured_contact:
            return self.predict_delta(inputs)

        prediction = self.network_output(inputs)
        contact_start = self.task.spec.delta_dim
        response_start = contact_start + self.contact_parameter_dim
        parameters = prediction[:, contact_start:response_start].reshape(-1, self.contact_count, 5)
        response = prediction[:, response_start:].reshape(-1, GENERALIZED_DELTA_DIM, self.generalized_force_dim)
        probability, force = constrain_contact_forces(
            parameters, geometry, gate_distance=self.contact_gate_distance,
            gate_softness=self.contact_gate_softness, friction=self.contact_friction, force_scale=self.contact_scale)
        generalized_force = generalized_contact_force(geometry, force) / task.grounded_geometry.force_scale
        contact_delta = (response * generalized_force[:, None, :]).sum(-1)
        normalized = torch.cat((prediction[:, :GENERALIZED_DELTA_DIM] + contact_delta,
                                prediction[:, GENERALIZED_DELTA_DIM:contact_start]), -1)
        delta = self.output_norm.unnormalize(normalized)
        foot_logits = torch.logit(probability[:, :4].clamp(1e-5, 1 - 1e-5))
        return torch.cat((delta[:, :MODEL_CONTACT.start], foot_logits, force[:, :4].flatten(1),
                          delta[:, MODEL_FOOT_FORCE.stop:MODEL_BODY_FORCE.start], force[:, 4:].flatten(1)), -1)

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
        if self.grounded:
            force_scale = self.task.cfg.experiment.contact_force_scale
            scale[MODEL_FOOT_FORCE] = force_scale
            scale[MODEL_BODY_FORCE] = force_scale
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
            delta = self.predict_transition(current, action, ground_z, recorded_current=recorded)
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
