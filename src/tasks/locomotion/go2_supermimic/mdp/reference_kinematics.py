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

    def __init__(self, device="cpu"):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(str(GO2_XML))
        bodies = np.arange(1, model.nbody)
        joints = model.body_jntadr[bodies]
        sites = [model.site(name).id for name in FOOT_NAMES]
        self.register_buffer("axes", torch.tensor(model.jnt_axis[joints].copy(), dtype=torch.float32, device=device))
        self.register_buffer("offsets", torch.tensor(model.body_pos[bodies].copy(), dtype=torch.float32, device=device))
        self.register_buffer("rotations", quat_to_mat(torch.tensor(model.body_quat[bodies].copy(), dtype=torch.float32, device=device)))
        self.register_buffer("site_offsets", torch.tensor(model.site_pos[sites].copy(), dtype=torch.float32, device=device))

    def forward(self, p, R, v, w, q, qd):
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
        limbs = []
        for level in range(3):
            displacement = mv3(rotation, offsets[:, level])
            position = position + displacement
            rotation_offset = mm3(rotation, rotations[:, level])
            rotation = mm3(rotation_offset, axis_angle_to_mat(axes[:, level], angles[..., level]))
            omega = angular + mv3(rotation_offset, axes[:, level]) * rates[..., level, None]
            velocity = velocity + torch.cross(angular, displacement, dim=-1)
            angular = omega
            if level > 0:
                limbs.append(position)
        displacement = mv3(rotation, self.site_offsets)
        feet = position + displacement
        foot_velocities = velocity + torch.cross(angular, displacement, dim=-1)
        return torch.cat((*limbs, feet), dim=-2), foot_velocities
