# Copyright (c) 2026-2027 zh
"""内容：分离Go2残差输出与物理增量统计，保留通用自回归监督和接触概率语义。"""

import torch

from agents.supermimic.world_model import RunningNorm, WorldModel
from ..mdp.reference_state import BODY_CONTACT_FORCE, FOOT_CONTACT_FORCE, GENERALIZED_DELTA_DIM, MODEL_CONTACT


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


class Go2WorldModel(WorldModel):
    """BlinkMimic的残差／增量双统计；接触logit使用单位尺度。"""

    def __init__(self, task, hidden):
        super().__init__(task, hidden)
        self.grounded = task.cfg.experiment.grounded_world_model
        # 与来源残差模型一致，初始输出为归一化目标均值。
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.structured_contact = self.grounded and task.cfg.experiment.grounded_contact_forces
        if self.structured_contact:
            last = self.net[-1]
            self.net[-1] = torch.nn.Linear(last.in_features, task.spec.delta_dim + 13 * 5 + 36 * 18)
            torch.nn.init.zeros_(self.net[-1].weight)
            torch.nn.init.zeros_(self.net[-1].bias)
            self.register_buffer("contact_scale", torch.tensor(task.cfg.experiment.contact_force_scale))
            self.register_buffer("contact_friction", torch.tensor(task.cfg.experiment.contact_friction))
            self.register_buffer("contact_gate_distance", torch.tensor(task.cfg.experiment.contact_gate_distance))
            self.register_buffer("contact_gate_softness", torch.tensor(task.cfg.experiment.contact_gate_softness))
        self.increment_norm = RunningNorm(task.spec.delta_dim)
        # 来源BlinkMimic d264658 train.py ERR_FLOOR；顺序为p、旋转、v、w、q、qd。
        self.register_buffer("core_error_floor", torch.tensor(
            [3e-3] * 3 + [5e-3] * 3 + [2e-2] * 3 + [5e-2] * 3 + [3e-3] * 12 + [5e-2] * 12))

    def forward(self, state, action, recorded_current=None):
        if not self.structured_contact:
            return super().forward(state, action, recorded_current)
        geometry = self.task.grounded_geometry.query(self.task, state)
        if recorded_current is not None and not self.task.cfg.experiment.grounded_dynamic_query:
            inputs = self.task.model_input_at_recorded_pose(state, action, recorded_current)
        else:
            inputs = self.task.model_input_with_geometry(state, action, geometry)
        normalized = self.input_norm(inputs)
        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                prediction = self.net(normalized)
            prediction = prediction.float()
        else:
            prediction = self.net(normalized)

        delta_dim = self.task.spec.delta_dim
        free_delta = prediction[..., :delta_dim]
        contact_parameters = prediction[..., delta_dim:delta_dim + 65].reshape(*prediction.shape[:-1], 13, 5)
        inverse_mass = prediction[..., delta_dim + 65:].reshape(*prediction.shape[:-1], 36, 18)
        contact_probability, contact_force = constrain_contact_forces(
            contact_parameters, geometry, gate_distance=self.contact_gate_distance,
            gate_softness=self.contact_gate_softness, friction=self.contact_friction,
            force_scale=self.contact_scale)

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
        generalized_force = generalized_force / self.task.grounded_geometry.force_scale
        contact_residual = (inverse_mass @ generalized_force.unsqueeze(-1)).squeeze(-1)
        normalized_delta = torch.cat((free_delta[..., :GENERALIZED_DELTA_DIM] + contact_residual,
                                      free_delta[..., GENERALIZED_DELTA_DIM:]), -1)
        delta = self.output_norm.unnormalize(normalized_delta)
        delta = delta.clone()
        foot_probability = contact_probability[..., :4].clamp(1e-5, 1 - 1e-5)
        delta[..., MODEL_CONTACT] = torch.logit(foot_probability)
        physical = self.task.integrate(state, action, delta)
        physical = torch.cat((physical[..., :FOOT_CONTACT_FORCE.start], contact_force[..., :4, :].flatten(-2),
                              physical[..., FOOT_CONTACT_FORCE.stop:BODY_CONTACT_FORCE.start],
                              contact_force[..., 4:, :].flatten(-2),
                              physical[..., BODY_CONTACT_FORCE.stop:]), -1)
        return self.task.advance(state, action, physical)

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
            scale = scale.clone()
            scale[MODEL_CONTACT.stop:MODEL_CONTACT.stop + 12] = self.task.cfg.experiment.contact_force_scale
            scale[-27:] = self.task.cfg.experiment.contact_force_scale
        return torch.cat((core, scale[GENERALIZED_DELTA_DIM:]), -1)
