# Copyright (c) 2026-2027 zh
"""内容：把Go2可微正运动学映射到足端支撑扫描和TGI式三维地形距离场。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class TerrainGeometryField:
    """将高度图节点解释为竖直地形柱，并可微查询最近柱面的有符号距离。"""

    def __init__(self, surface, *, window=2, clip=0.6):
        self.surface = surface
        self.clip = clip
        self.plane = surface.is_plane
        if self.plane:
            return
        stride = max(1, int(round(0.04 / surface.res)))
        self.h = surface.h[::stride, ::stride].transpose(0, 1).contiguous()
        self.nx, self.ny = self.h.shape
        self.ox, self.oy = surface.origin
        self.res = surface.res * stride
        cells = torch.arange(-window, window + 1, device=self.h.device)
        dx, dy = torch.meshgrid(cells, cells, indexing="ij")
        self.di, self.dj = dx.flatten(), dy.flatten()
        size = max(3, int(round(0.5 / self.res)) | 1)
        height = self.h[None, None]
        local_top = F.max_pool2d(height, (size, 1), stride=1, padding=(size // 2, 0))
        local_top = F.max_pool2d(local_top, (1, size), stride=1, padding=(0, size // 2))
        support = (height > local_top - 0.25).float()
        radius = max(1, int(round(3 * 0.05 / self.res)))
        axis = torch.arange(-radius, radius + 1, device=self.h.device, dtype=torch.float32) * self.res
        kernel = torch.exp(-0.5 * (axis / 0.05).square())
        kernel = kernel / kernel.sum()
        support = F.conv2d(F.pad(support, (0, 0, radius, radius), mode="replicate"),
                           kernel.view(1, 1, -1, 1))
        support = F.conv2d(F.pad(support, (radius, radius, 0, 0), mode="replicate"),
                           kernel.view(1, 1, 1, -1))
        self.support = support[0, 0]

    def query_height_nearest(self, xy):
        if self.plane:
            return self.surface.height_unchecked(xy)
        i = ((xy[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j = ((xy[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        return self.h[i, j]

    def query_support(self, xy):
        if self.plane:
            return torch.ones_like(xy[..., 0])
        u = ((xy[..., 0] - self.ox) / self.res).clamp(0, self.nx - 1.001)
        v = ((xy[..., 1] - self.oy) / self.res).clamp(0, self.ny - 1.001)
        i, j = u.floor().long(), v.floor().long()
        fu, fv = u - i, v - j
        support = self.support
        return ((support[i, j] * (1 - fu) + support[i + 1, j] * fu) * (1 - fv)
                + (support[i, j + 1] * (1 - fu) + support[i + 1, j + 1] * fu) * fv)

    def _column(self, points, i, j):
        half = 0.5 * self.res
        ex = points[..., 0] - (self.ox + i * self.res)
        ey = points[..., 1] - (self.oy + j * self.res)
        dx, dy = torch.relu(ex.abs() - half), torch.relu(ey.abs() - half)
        dz = points[..., 2] - self.h[i.clamp(0, self.nx - 1), j.clamp(0, self.ny - 1)]
        lateral_squared = dx.square() + dy.square()
        above, beside = dz > 0, (dz <= 0) & (lateral_squared > 0)
        outside_distance = torch.sqrt(lateral_squared + torch.relu(dz).square() + 1e-12)
        distance = torch.where(above, outside_distance,
                               torch.where(beside, torch.sqrt(lateral_squared + 1e-12), dz))
        return distance, (ex, ey, dx, dy, dz, above, beside)

    def query(self, points, *, normal=False):
        """返回地形柱的有符号间隙，可选返回停止梯度的最近表面法向。"""
        if self.plane:
            elevation = self.surface.elevation
            distance = points[..., 2] - elevation
            if not normal:
                return distance.clamp(max=self.clip)
            direction = torch.zeros_like(points)
            direction[..., 2] = 1
            return distance.clamp(max=self.clip), direction
        detached = points.detach()
        i0 = ((detached[..., 0] - self.ox) / self.res).round().long()
        j0 = ((detached[..., 1] - self.oy) / self.res).round().long()
        with torch.no_grad():
            i_all, j_all = i0.unsqueeze(-1) + self.di, j0.unsqueeze(-1) + self.dj
            all_distance, _ = self._column(detached.unsqueeze(-2), i_all, j_all)
            nearest = all_distance.argmin(-1, keepdim=True)
            i, j = i_all.gather(-1, nearest).squeeze(-1), j_all.gather(-1, nearest).squeeze(-1)
        distance, terms = self._column(points, i, j)
        distance = distance.clamp(max=self.clip)
        if not normal:
            return distance
        ex, ey, dx, dy, dz, above, beside = terms
        with torch.no_grad():
            outward = torch.stack((torch.sign(ex) * dx, torch.sign(ey) * dy, torch.relu(dz)), -1)
            lateral = torch.stack((torch.sign(ex) * dx, torch.sign(ey) * dy, torch.zeros_like(dz)), -1)
            up = torch.zeros_like(outward)
            up[..., 2] = 1
            direction = torch.where(above.unsqueeze(-1), outward,
                                    torch.where(beside.unsqueeze(-1), lateral, up))
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return distance, direction


class Go2GroundedGeometry:
    """以真实Go2关节、地形表面和碰撞几何生成训练特权特征。"""

    LOCAL_GRID = torch.tensor((
        (-0.04, -0.04), (-0.04, 0.0), (-0.04, 0.04),
        (0.0, -0.04), (0.0, 0.0), (0.0, 0.04),
        (0.04, -0.04), (0.04, 0.0), (0.04, 0.04),
    ))
    FEATURE_DIM = 92
    BODY_GROUPS = 13

    def __init__(self, surface, kinematics, device, cfg):
        self.surface = surface
        self.cfg = cfg
        self.kinematics = kinematics
        self.field = TerrainGeometryField(surface)
        self.local_grid = self.LOCAL_GRID.to(device)
        self.foot_radius = kinematics.foot_radius
        group_mask = torch.stack([kinematics.collision_groups == group for group in range(4, self.BODY_GROUPS)])
        self.group_mask = group_mask
        joint_mask = torch.zeros((4, 12), dtype=torch.float32, device=device)
        for leg in range(4):
            joint_mask[leg, 3 * leg:3 * leg + 3] = 1
        self.foot_joint_mask = joint_mask
        self.force_scale = torch.tensor((*([500.0] * 3), *([100.0] * 3), *([50.0] * 12)),
                                        dtype=torch.float32, device=device)

    def foot_grid(self, feet_xy, yaw):
        cosine, sine = yaw.cos(), yaw.sin()
        grid_x = cosine[..., None] * self.local_grid[:, 0] - sine[..., None] * self.local_grid[:, 1]
        grid_y = sine[..., None] * self.local_grid[:, 0] + cosine[..., None] * self.local_grid[:, 1]
        return feet_xy[..., None, :] + torch.stack((grid_x, grid_y), -1).unsqueeze(-3)

    def unsupported(self, local_xy):
        nearest_height = self.field.query_height_nearest(local_xy)
        nearest_relative = nearest_height - nearest_height[..., 4:5]
        discrete_unsupported = torch.sigmoid((nearest_relative.abs() - 0.03) / 0.01).mean(-1)
        field_unsupported = 1.0 - self.field.query_support(local_xy).mean(-1)
        return torch.maximum(discrete_unsupported, field_unsupported)

    def query(self, task, state, ground_z=None):
        position, rotation, velocity, angular, joints, joint_velocity = task.generalized_state(state, ground_z)
        feet, collision_points, axes, origins = self.kinematics(
            position, rotation, velocity, angular, joints, joint_velocity, geometry_only=True)
        yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
        cosine, sine = yaw.cos(), yaw.sin()
        local_xy = self.foot_grid(feet[..., :2], yaw)
        local_height = self.surface.height_unchecked(local_xy)
        center_height = local_height[..., 4:5]
        relative_height = (local_height - center_height).clamp(-1.0, 1.0)
        vertical_clearance = (feet[..., 2:3] - self.foot_radius.unsqueeze(-1) - center_height).clamp(-0.5, 1.0)
        foot_scan = torch.cat((relative_height[..., :4], vertical_clearance, relative_height[..., 5:]), -1)
        unsupported = self.unsupported(local_xy)

        foot_distance, foot_normal = self.field.query(feet, normal=True)
        foot_clearance = foot_distance - self.foot_radius
        collision_distance, collision_normal = self.field.query(collision_points, normal=True)
        collision_clearance = collision_distance - self.kinematics.collision_radii
        grouped_clearance = (collision_clearance.unsqueeze(-2)
                             + 10.0 * (~self.group_mask).to(collision_clearance.dtype))
        nearest_index = grouped_clearance.detach().argmin(-1)
        body_clearance = grouped_clearance.gather(-1, nearest_index.unsqueeze(-1)).squeeze(-1)
        gather_vector = nearest_index.unsqueeze(-1).expand(*nearest_index.shape, 3)
        body_normal = collision_normal.gather(-2, gather_vector)
        body_center = collision_points.gather(-2, gather_vector)
        body_radius = self.kinematics.collision_radii[nearest_index]
        body_contact = body_center - body_radius.unsqueeze(-1) * body_normal
        contact_clearance = torch.cat((foot_clearance, body_clearance), -1)
        contact_normal = torch.cat((foot_normal, body_normal), -2)
        contact_point = torch.cat((feet - self.foot_radius.unsqueeze(-1) * foot_normal, body_contact), -2)

        normal_heading = torch.stack((
            cosine[..., None] * contact_normal[..., 0] + sine[..., None] * contact_normal[..., 1],
            -sine[..., None] * contact_normal[..., 0] + cosine[..., None] * contact_normal[..., 1],
            contact_normal[..., 2],
        ), -1)
        normalized_distance = contact_clearance.clamp(-0.1, 0.3)
        normal_heading = normal_heading * (normalized_distance.detach() < 0.3).unsqueeze(-1)
        foot_features = torch.cat((foot_scan.flatten(-2), unsupported), -1)
        geometry_features = torch.cat((normalized_distance, normal_heading.flatten(-2)), -1)
        features = torch.cat((foot_features * self.cfg.grounded_foot_scan,
                              geometry_features * self.cfg.grounded_geometry_features), -1)
        return {
            "features": features,
            "unsupported": unsupported,
            "contact_clearance": contact_clearance,
            "contact_normal": contact_normal,
            "contact_point": contact_point,
            "joint_mask": torch.cat((self.foot_joint_mask.expand(*nearest_index.shape[:-1], 4, 12),
                                     self.kinematics.collision_joint_mask[nearest_index]), -2),
            "joint_axes": axes,
            "joint_origins": origins,
            "position": position,
            "rotation": rotation,
        }
