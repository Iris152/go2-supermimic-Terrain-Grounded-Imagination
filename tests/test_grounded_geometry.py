# Copyright (c) 2026-2027 zh
"""
内容：验证3D侧壁距离、Go2接触Jacobian和接触摩擦锥约束。

用法：
    PYTHONPATH=. python tests/test_grounded_geometry.py
"""

import unittest

import mujoco
import torch

from agents.supermimic.imagine import event_gated_return

from src.tasks.locomotion.go2_supermimic.mdp.grounded_geometry import TerrainGeometryField
from src.tasks.locomotion.go2_supermimic.mdp.reference_kinematics import Go2Kinematics
from src.tasks.locomotion.go2_supermimic.rl.world_model import constrain_contact_forces


class StepSurface:
    is_plane = False
    origin = (-0.2, -0.2)
    res = 0.02

    def __init__(self):
        self.h = torch.zeros((21, 21))
        self.h[:, 10:] = 0.2

    def height_unchecked(self, xy):
        x = ((xy[..., 0] - self.origin[0]) / self.res).round().long().clamp(0, 20)
        y = ((xy[..., 1] - self.origin[1]) / self.res).round().long().clamp(0, 20)
        return self.h[y, x]


class GroundedGeometryTest(unittest.TestCase):
    def test_distance_field_detects_stair_riser_and_differentiates(self):
        field = TerrainGeometryField(StepSurface())
        point = torch.tensor([[-0.03, 0.0, 0.1]], requires_grad=True)
        distance, normal = field.query(point, normal=True)
        distance.sum().backward()
        torch.testing.assert_close(distance, torch.tensor([0.01]), atol=1e-5, rtol=0)
        torch.testing.assert_close(normal, torch.tensor([[-1.0, 0.0, 0.0]]), atol=1e-5, rtol=0)
        torch.testing.assert_close(point.grad, normal, atol=1e-5, rtol=0)

    def test_contact_jacobian_matches_foot_position_finite_difference(self):
        kinematics = Go2Kinematics(device="cpu", grounded=True)
        position = torch.tensor([[0.0, 0.0, 0.35]])
        rotation = torch.eye(3).unsqueeze(0)
        velocity = torch.zeros_like(position)
        joints = torch.tensor([[0.1, 0.8, -1.5] * 4])
        joint_velocity = torch.zeros_like(joints)
        feet = kinematics(position, rotation, velocity, velocity, joints, joint_velocity)[0][:, 8:12]
        _, _, axes, origins = kinematics(position, rotation, velocity, velocity, joints, joint_velocity, geometry_only=True)
        increment = 1e-4
        for joint in range(12):
            leg = joint // 3
            shifted = joints.clone()
            shifted[:, joint] += increment
            shifted_feet = kinematics(position, rotation, velocity, velocity, shifted, joint_velocity)[0][:, 8:12]
            numerical = (shifted_feet[:, leg] - feet[:, leg]) / increment
            analytical = torch.cross(axes[:, joint], feet[:, leg] - origins[:, joint], dim=-1)
            torch.testing.assert_close(numerical, analytical, atol=2e-3, rtol=2e-3)

    def test_force_head_respects_distance_gate_and_friction_cone(self):
        parameters = torch.zeros((1, 13, 5))
        parameters[..., 1] = 2.0
        parameters[..., 2] = 5.0
        normals = torch.zeros((1, 13, 3))
        normals[..., 2] = 1.0
        geometry = {
            "contact_clearance": torch.zeros((1, 13)),
            "contact_normal": normals,
            "rotation": torch.eye(3).unsqueeze(0),
        }
        probability, force = constrain_contact_forces(
            parameters, geometry, gate_distance=0.04, gate_softness=0.01, friction=0.8,
            force_scale=100.0)
        normal_load = (force * normals).sum(-1)
        tangent = force - normal_load.unsqueeze(-1) * normals
        self.assertTrue((tangent.norm(dim=-1) <= 0.8 * normal_load + 1e-5).all())
        far_geometry = dict(geometry, contact_clearance=torch.full((1, 13), 0.2))
        far_probability, far_force = constrain_contact_forces(
            parameters, far_geometry, gate_distance=0.04, gate_softness=0.01, friction=0.8,
            force_scale=100.0)
        self.assertTrue((far_probability < probability).all())
        self.assertTrue((far_force.norm(dim=-1) < force.norm(dim=-1)).all())


    def test_event_stops_later_rewards_but_keeps_transition_value_gradient(self):
        rewards = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        failures = torch.zeros_like(rewards)
        values = torch.tensor([[0.0, 4.0, 5.0, 6.0]], requires_grad=True)
        cuts = torch.tensor([[False, True, False]])
        result = event_gated_return(rewards, failures, values, cuts, 0.9)
        result.sum().backward()
        torch.testing.assert_close(result, torch.tensor([6.85]))
        torch.testing.assert_close(rewards.grad, torch.tensor([[1.0, 0.9, 0.0]]))
        torch.testing.assert_close(values.grad, torch.tensor([[0.0, 0.0, 0.81, 0.0]]))

    def test_mujoco_netforce_primary_robot_uses_outgoing_force(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco>
            <worldbody>
              <geom name="floor" type="plane" size="1 1 .1"/>
              <body pos="0 0 .3">
                <freejoint/>
                <geom name="foot" type="sphere" size=".1" mass="1"/>
              </body>
            </worldbody>
            <sensor>
              <contact name="force" geom1="foot" geom2="floor" data="force" reduce="netforce"/>
            </sensor>
          </mujoco>
        """)
        data = mujoco.MjData(model)
        for _ in range(600):
            mujoco.mj_step(model, data)
        self.assertAlmostEqual(-data.sensordata[2], 9.81, places=4)


if __name__ == "__main__":
    unittest.main()
