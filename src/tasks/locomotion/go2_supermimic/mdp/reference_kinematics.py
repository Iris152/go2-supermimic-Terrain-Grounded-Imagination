# Copyright (c) 2026-2027 zh
"""内容：依据真实 Go2 MJCF，以同一广义状态计算髋、膝、足位置和足速。

父子树递推移植自 BlinkMimic d264658 的 src/blinkmimic/kinematics.py，
并按本项目足端 site 增加刚体偏置的位置及速度运输。许可见 LICENSE_blinkmimic。
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import nn

from src.assets.robots.go2.go2_reference import GO2_XML

from .reference_rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat
from .state_spec import FOOT_NAMES


class Go2Kinematics(nn.Module):
    """当前参考 Go2 的可微正运动学；几何常量从资产读取并注册为 buffer。"""

    def __init__(self, device="cpu", *, grounded=False):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(str(GO2_XML))
        bodies = np.arange(1, model.nbody)
        joints = model.body_jntadr[bodies]
        sites = [model.site(name).id for name in FOOT_NAMES]
        self.register_buffer("axes", torch.tensor(model.jnt_axis[joints].copy(), dtype=torch.float32, device=device))
        self.register_buffer("offsets", torch.tensor(model.body_pos[bodies].copy(), dtype=torch.float32, device=device))
        self.register_buffer("rotations", quat_to_mat(torch.tensor(model.body_quat[bodies].copy(), dtype=torch.float32, device=device)))
        self.register_buffer("site_offsets", torch.tensor(model.site_pos[sites].copy(), dtype=torch.float32, device=device))

        if grounded:
            self.register_buffer("foot_radius", torch.tensor(
                [model.geom(f"{foot}_foot_collision").size[0] for foot in FOOT_NAMES],
                dtype=torch.float32, device=device))
            self._init_collision_samples(model, device)

    def _init_collision_samples(self, model, device):
        # MuJoCo球、胶囊和盒体离散为碰撞代表球，球心由同一关节树递推得到。
        collision_bodies, collision_offsets, collision_radii, collision_groups = [], [], [], []
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if name is None or "collision" not in name or "foot" in name:
                continue
            body = int(model.geom_bodyid[geom])
            body_name = model.body(body).name
            leg = next((index for index, prefix in enumerate(FOOT_NAMES) if body_name.startswith(f"{prefix}_")), None)
            kind, size = int(model.geom_type[geom]), model.geom_size[geom].copy()
            geom_position = model.geom_pos[geom].copy()
            geom_rotation = quat_to_mat(torch.tensor(model.geom_quat[geom].copy(), dtype=torch.float32))
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                points, radius = (np.zeros(3),), float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = (geom_rotation[:, 2] * float(size[1])).numpy()
                points = (-axis, np.zeros(3), axis) if size[1] > 0.6 * size[0] else (-axis, axis)
                radius = float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                long_axis = int(np.argmax(size))
                axis_local = torch.eye(3)[long_axis] * float(size[long_axis])
                axis = (geom_rotation @ axis_local).numpy()
                radius = float(np.sqrt(np.square(np.delete(size, long_axis)).sum()))
                points = (-axis, np.zeros(3), axis)
            else:
                continue
            if body_name.endswith("_calf"):
                group = 4 + leg
            elif body_name.endswith("_thigh") or body_name.endswith("_hip"):
                group = 8 + leg
            else:
                group = 12
            for point in points:
                collision_bodies.append(body - 1)
                collision_offsets.append(geom_position + point)
                collision_radii.append(radius)
                collision_groups.append(group)
        self.register_buffer("collision_body_indices", torch.tensor(collision_bodies, dtype=torch.long, device=device))
        self.register_buffer("collision_offsets", torch.tensor(np.asarray(collision_offsets), dtype=torch.float32, device=device))
        self.register_buffer("collision_radii", torch.tensor(collision_radii, dtype=torch.float32, device=device))
        self.register_buffer("collision_groups", torch.tensor(collision_groups, dtype=torch.long, device=device))
        ancestry = np.zeros((len(collision_bodies), 12), dtype=np.float32)
        for sample, index in enumerate(collision_bodies):
            body = index + 1
            while body != 1:
                ancestry[sample, model.body_jntadr[body] - 1] = 1
                body = model.body_parentid[body]
        self.register_buffer("collision_joint_mask", torch.tensor(ancestry, device=device))

    def forward(self, p, R, v, w, q, qd, *, geometry_only=False):
        """返回世界系髋4／膝4／足4位置和足4线速度，保留任意前置批次维度。

        p/R/v/w 是根部世界位置、旋转、线速度与角速度；q/qd 为 JOINT_NAMES
        顺序的真实关节角和速度。几何 buffer 与输入应在同一设备和精度。
        """
        axes = self.axes[1:].reshape(4, 3, 3)
        offsets = self.offsets[1:].reshape(4, 3, 3)
        rotations = self.rotations[1:].reshape(4, 3, 3, 3)
        angles = q.reshape(q.shape[:-1] + (4, 3))
        rates = qd.reshape(qd.shape[:-1] + (4, 3))
        position, rotation = p.unsqueeze(-2), R.unsqueeze(-3)
        velocity, angular = v.unsqueeze(-2), w.unsqueeze(-2)
        limbs, joint_axes, transforms = [], [], []
        for level in range(3):
            displacement = mv3(rotation, offsets[:, level])
            position = position + displacement
            rotation_offset = mm3(rotation, rotations[:, level])
            rotation = mm3(rotation_offset, axis_angle_to_mat(axes[:, level], angles[..., level]))
            axis = mv3(rotation_offset, axes[:, level])
            if geometry_only:
                transforms.append((position, rotation))
                joint_axes.append(axis)
            else:
                velocity = velocity + torch.cross(angular, displacement, dim=-1)
                angular = angular + axis * rates[..., level, None]
            if level > 0:
                limbs.append(position)
        displacement = mv3(rotation, self.site_offsets)
        feet = position + displacement
        if geometry_only:
            # 机身在首位，随后按 MJCF 的腿、关节顺序展开。
            positions, rotations = zip(*transforms, strict=True)
            body_position = torch.stack(positions, -2).flatten(-3, -2)
            body_rotation = torch.stack(rotations, -3).flatten(-4, -3)
            body_position = torch.cat((p.unsqueeze(-2), body_position), -2)
            body_rotation = torch.cat((R.unsqueeze(-3), body_rotation), -3)
            collision_points = body_position.index_select(-2, self.collision_body_indices) + mv3(
                body_rotation.index_select(-3, self.collision_body_indices), self.collision_offsets)
            world_axes = torch.stack(joint_axes, -2).flatten(-3, -2)
            return feet, collision_points, world_axes, body_position[..., 1:, :]
        foot_velocities = velocity + torch.cross(angular, displacement, dim=-1)
        return torch.cat((*limbs, feet), dim=-2), foot_velocities
