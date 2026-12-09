# Copyright (c) 2026-2027 zh
"""内容：从固定路线采集真实登阶、物理子步接触和同动作世界模型误差。"""

from collections import defaultdict

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    BODY_CONTACT_FORCE, CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, JOINT_OFFSET, JOINT_VELOCITY, POSE,
    VELOCITY_HEADING, yaw_rotate_inverse,
)
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import FOOT_NAMES


PREDICTION_HORIZONS = (1, 4, 8, 12)
MULTISTEP_STRIDE = 4
NORMAL_LOAD_THRESHOLD_N = 1.0
NEAR_RISER_M = 0.30
ERROR_NAMES = (
    "base_position_rmse_m", "base_orientation_rmse_deg", "base_linear_velocity_rmse_mps",
    "joint_position_rmse_rad", "joint_velocity_rmse_radps", "contact_brier",
    "foot_force_component_rmse_n", "leg_force_component_rmse_n", "base_force_component_rmse_n",
)


def measure_prediction(task, physical, predicted_ground, target):
    """用同一世界坐标和时间点比较模型状态及真实终态。"""
    actual = target.physical
    actual_position, _, actual_velocity, _, _, _ = task.generalized_state(target)
    predicted_position = torch.cat((physical[:, POSE][:, :2], physical[:, :1] + predicted_ground[:, None]), -1)
    predicted_velocity = yaw_rotate_inverse(physical[:, VELOCITY_HEADING], -task.yaw(
        TaskState(physical, target.memory, target.command, target.context)))
    actual_quat = F.normalize(actual[:, task.root_quat], dim=-1)
    predicted_quat = F.normalize(physical[:, task.root_quat], dim=-1)
    angle = torch.rad2deg(2 * torch.acos((actual_quat * predicted_quat).sum(-1).abs().clamp_max(1)))
    force_error = (physical[:, BODY_CONTACT_FORCE] - actual[:, BODY_CONTACT_FORCE]).square()
    return torch.stack((
        (predicted_position - actual_position).square().sum(-1), angle.square(),
        (predicted_velocity - actual_velocity).square().sum(-1),
        (physical[:, JOINT_OFFSET] - actual[:, JOINT_OFFSET]).square().mean(-1),
        (physical[:, JOINT_VELOCITY] - actual[:, JOINT_VELOCITY]).square().mean(-1),
        (physical[:, CONTACT_FOUND] - actual[:, CONTACT_FOUND]).square().mean(-1),
        (physical[:, FOOT_CONTACT_FORCE] - actual[:, FOOT_CONTACT_FORCE]).square().mean(-1),
        force_error[:, :24].mean(-1), force_error[:, 24:].mean(-1),
    ), -1)


@torch.inference_mode()
def open_loop_errors(task, model, states, targets, actions, valid_steps):
    """从真实种子按实际提交动作连续积分，在预测状态查询地形。"""
    time = torch.arange(actions.shape[0], device=actions.device)[:, None]
    starts, rows = (time < valid_steps).nonzero(as_tuple=True)
    errors = {horizon: actions.new_zeros((*actions.shape[:2], len(ERROR_NAMES)))
              for horizon in PREDICTION_HORIZONS}
    cut = actions.new_zeros(actions.shape[:2], dtype=torch.bool)
    for start_batch, row_batch in zip(starts.split(256), rows.split(256), strict=True):
        current = states.index((start_batch, row_batch))
        ground = task.prepare_imagination(current)
        for horizon in range(1, PREDICTION_HORIZONS[-1] + 1):
            slot = start_batch + horizon - 1
            selected_action = actions[slot, row_batch]
            delta = model.predict_transition(current, selected_action, ground)
            physical, next_ground = task.integrate_imagination(current, selected_action, delta, ground)
            if horizon in errors:
                target = targets.index((slot, row_batch))
                measurement = measure_prediction(task, physical, next_ground, target)
                if not torch.isfinite(measurement).all():
                    raise FloatingPointError(f"Non-finite world model error at horizon {horizon}")
                errors[horizon][start_batch, row_batch] = measurement
            if horizon == 1 and task.event_gated_return:
                future = task.advance(current, selected_action, physical)
                cut[start_batch, row_batch] = task.policy_gradient_cut(current, future)
            if horizon == PREDICTION_HORIZONS[-1]:
                break
            keep = (start_batch % MULTISTEP_STRIDE == 0) & (slot + 1 < valid_steps[row_batch])
            if not keep.any():
                break
            # 监督训练也只回喂预测物理。已记录动作的历史与恒定环境参数是已知输入。
            start_batch, row_batch = start_batch[keep], row_batch[keep]
            recorded = states.index((slot[keep] + 1, row_batch))
            current = TaskState(physical[keep], recorded.memory, recorded.command, recorded.context)
            ground = next_ground[keep]
    return errors, cut


class StairMetrics:
    """同朝向的速度批次共享真实碰撞几何中的上下台阶剖面。"""

    def __init__(self, env, origin, direction, route_limits, *, stairs):
        self.task = env.adapter.task
        self.origin = origin
        self.direction = direction
        self.metrics = defaultdict(list)
        sim = env.sim
        model = sim.mj_model
        names = [model.geom(i).name for i in range(model.ngeom)]
        bodies = [model.body(body).name for body in model.geom_bodyid]
        self.terrain = np.array([name.rsplit("/", 1)[-1] == "terrain" for name in bodies])
        self.robot = np.array([name.startswith("robot/") for name in names])
        self.feet = np.array([model.geom(f"robot/{leg}_foot_collision").id for leg in FOOT_NAMES])
        self.actuator_names = [model.joint(joint).name.removeprefix("robot/") for joint in model.actuator_trnid[:, 0]]
        effort_bounds = model.actuator_forcerange * model.actuator_gear[:, :1]
        self.min_effort, self.max_effort = effort_bounds.min(-1), effort_bounds.max(-1)
        self.actuator_dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.pyramidal = model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        self.substep_count = env.adapter.cfg.control.decimation
        self.side_frames = np.zeros((env.num_envs, 2), dtype=np.int32)
        self.loaded_feet = np.zeros((env.num_envs, len(self.feet)), dtype=bool)
        self.rear_support_high = np.full(env.num_envs, -np.inf)
        self.rear_support_low = np.full(env.num_envs, np.inf)
        self.saturation = np.zeros((env.num_envs, model.nu), dtype=np.int32)
        self.substep = sim.step
        self.wp_data = sim.wp_data
        self.edges = self._terrain_steps(model, route_limits) if stairs else np.empty((0, 3))
        self.rises = self.edges[self.edges[:, 2] > self.edges[:, 1]]

    def _terrain_steps(self, model, limits):
        """从碰撞箱体提取中心线上真实台阶边界及前后踏面高程。"""
        is_box = self.terrain & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        pos = data.geom_xpos[is_box] - self.origin.numpy()
        sizes = model.geom_size[is_box]
        axis = int(self.direction[0].argmax())
        other = 1 - axis
        on_line = np.abs(pos[:, other]) <= sizes[:, other]
        pos, sizes = pos[on_line], sizes[on_line]
        lo, hi = pos[:, axis] - sizes[:, axis], pos[:, axis] + sizes[:, axis]
        z = pos[:, 2] + sizes[:, 2] + float(self.origin[2])
        edges = np.unique(np.round(np.r_[lo, hi], 6))
        edges = edges[(edges > limits[0]) & (edges < limits[1])]
        samples = edges[:, None] + np.array((-0.001, 0.001))
        contains = (samples[..., None] > lo) & (samples[..., None] < hi)
        heights = np.where(contains, z, -np.inf).max(-1)
        steps = np.isfinite(heights).all(-1) & (np.abs(heights[:, 1] - heights[:, 0]) > 1e-5)
        return np.column_stack((edges[steps], heights[steps]))

    def begin_control(self):
        self.side_frames.fill(0)
        self.loaded_feet.fill(False)
        self.rear_support_high.fill(-np.inf)
        self.rear_support_low.fill(np.inf)
        self.saturation.fill(0)

    def physics_step(self):
        """读取每个原生 5 ms 求解步的接触法向载荷和实际关节力矩。"""
        self.substep()
        data = self.wp_data
        contact = data.contact
        count = int(data.nacon.numpy()[0])
        if count > data.naconmax or (data.nefc.numpy() > data.njmax).any():
            raise RuntimeError("MuJoCo Warp constraint buffer overflowed during evaluation")
        first, second = contact.geom.numpy()[:count].T
        first_robot = self.robot[first] & self.terrain[second]
        second_robot = self.robot[second] & self.terrain[first]
        addresses = contact.efc_address.numpy()[:count]
        mask = (first_robot | second_robot) & (addresses[:, 0] >= 0)
        worlds = contact.worldid.numpy()[:count][mask]
        addresses = addresses[mask]
        loads = data.efc.force.numpy()[worlds[:, None], addresses.clip(min=0)]
        normal = loads[:, 0]
        if self.pyramidal:
            dimensions = contact.dim.numpy()[:count][mask]
            count_rows = np.maximum(1, 2 * (dimensions - 1))
            used = (np.arange(addresses.shape[1]) < count_rows[:, None]) & (addresses >= 0)
            normal = (loads * used).sum(-1)
        loaded = normal > NORMAL_LOAD_THRESHOLD_N
        worlds = worlds[loaded]
        partners = np.where(first_robot, first, second)[mask][loaded]
        abs_nz = np.abs(contact.frame.numpy()[:count, 0, 2][mask][loaded])
        is_foot = np.isin(partners, self.feet)
        side = abs_nz <= 0.5
        side_hit = np.zeros_like(self.side_frames)
        side_hit[worlds[side], (~is_foot[side]).astype(int)] = 1
        self.side_frames += side_hit
        contact_z = contact.pos.numpy()[:count, 2][mask][loaded]
        for index, foot in enumerate(self.feet):
            foot_hit = partners == foot
            self.loaded_feet[worlds[foot_hit], index] = True
            if index >= 2:
                supported = foot_hit & (abs_nz >= 0.7)
                np.maximum.at(self.rear_support_high, worlds[supported], contact_z[supported])
                np.minimum.at(self.rear_support_low, worlds[supported], contact_z[supported])
        torque = data.qfrc_actuator.numpy()[:, self.actuator_dofs]
        self.saturation += (torque >= self.max_effort - 0.01) | (torque <= self.min_effort + 0.01)

    def transition(self, before, target):
        """后足位置与接触统计统一对应到重置前实际终态。"""
        physical = target.physical
        body = self.task.world_position(target)
        relative = yaw_rotate_inverse(physical[:, FEET].reshape(-1, 4, 3), -self.task.yaw(target)[:, None])
        rear = (body[:, None] + relative)[:, 2:]
        self.metrics["along"].append(((body[:, :2] - self.origin[:2]) * self.direction).sum(-1).numpy())
        self.metrics["rear_along"].append(((rear[..., :2] - self.origin[:2]) * self.direction[:, None]).sum(-1).numpy())
        self.metrics["rear_z"].append(rear[..., 2].numpy())
        self.metrics["rear_support_high"].append(self.rear_support_high.copy())
        self.metrics["rear_support_low"].append(self.rear_support_low.copy())
        self.metrics["side"].append(self.side_frames.copy())
        self.metrics["saturation"].append(self.saturation.copy())
        self.metrics["substep_loaded"].append(self.loaded_feet.copy())
        self.metrics["terminal_contact"].append((physical[:, CONTACT_FOUND] > 0.5).numpy())
        linear_error = self.task.tracking_velocity(target)[:, :2] - before.command[:, :2]
        self.metrics["linear_tracking_sq"].append(linear_error.square().sum(-1).numpy())

    def score_steps(self, values):
        """按路线顺序检查每个踏面后的实际后足位置与承载。"""
        milestones, earliest = [], 0
        for edge, before, after in self.edges:
            ascending = after > before
            both_past = (values["rear_along"] > edge + 0.02).all(-1)
            if ascending:
                both_at_height = (values["rear_z"] >= after).all(-1)
                supported = values["rear_support_high"] >= after - 0.02
            else:
                both_at_height = (values["rear_z"] <= after + 0.06).all(-1)
                supported = values["rear_support_low"] <= after + 0.02
            crossed = np.flatnonzero((both_past & both_at_height & supported)[earliest:])
            at = int(crossed[0] + earliest) if crossed.size else None
            earliest = at if at is not None else len(both_past)
            base_crossed = np.flatnonzero(values["along"] >= edge)
            milestones.append({
                "position_m": float(edge), "height_m": float(abs(after - before)),
                "ascending": bool(ascending),
                "rear_feet_crossed_s": (at + 1) * self.task.dt if at is not None else None,
                "base_crossed_s": (int(base_crossed[0]) + 1) * self.task.dt if base_crossed.size else None,
            })
        return milestones

    def result(self, row, final, valid, starts, errors, cut, rollout_seeds, rollout_cuts, imagination_steps):
        values = {name: np.asarray(sequence)[:final, row] for name, sequence in self.metrics.items()}
        milestones = self.score_steps(values)
        ascent = [item for item in milestones if item["ascending"]]
        descent = [item for item in milestones if not item["ascending"]]
        near_riser = self._near_riser(values["along"])
        near_start = self._near_riser(starts[:valid, row])
        time = np.arange(valid)
        multi, local = {}, {}
        for horizon, result in errors.items():
            selected = time + horizon <= valid
            if horizon > 1:
                selected &= time % MULTISTEP_STRIDE == 0
            per_step = result[:valid, row].numpy()
            multi[str(horizon)] = self._errors(per_step[selected])
            local[str(horizon)] = self._errors(per_step[selected & near_start])
        one_cut = cut[:valid, row].numpy()
        multi["1"]["cut_rate"] = float(one_cut.mean()) if valid else None
        local["1"]["cut_rate"] = float(one_cut[near_start].mean()) if near_start.any() else None
        substeps = final * self.substep_count
        imagined = rollout_seeds * imagination_steps
        return {
            "control_steps": final, "physics_substeps": substeps,
            "upward_step_count": sum(item["rear_feet_crossed_s"] is not None for item in ascent),
            "upward_step_total": len(ascent), "upward_steps": ascent,
            "top_reached_s": ascent[-1]["rear_feet_crossed_s"] if ascent else None,
            "downward_step_count": sum(item["rear_feet_crossed_s"] is not None for item in descent),
            "downward_step_total": len(descent), "downward_steps": descent,
            "bottom_reached_s": descent[-1]["rear_feet_crossed_s"] if descent else None,
            "sidewall_foot_substep_rate": float(values["side"][:, 0].sum() / substeps) if substeps else None,
            "sidewall_nonfoot_substep_rate": float(values["side"][:, 1].sum() / substeps) if substeps else None,
            "sidewall_foot_substep_rate_near_riser": (float(values["side"][near_riser, 0].sum() /
                (near_riser.sum() * self.substep_count)) if near_riser.any() else None),
            "effort_saturation_substep_rate": float(values["saturation"].sum() / (substeps * len(self.actuator_names))) if substeps else None,
            "effort_saturation_by_joint": dict(zip(self.actuator_names, (values["saturation"].sum(0) / substeps).tolist(), strict=True)) if substeps else None,
            "linear_tracking_rmse_mps": float(np.sqrt(values["linear_tracking_sq"].mean())) if final else None,
            "world_model_one_step": multi["1"], "world_model_one_step_near_riser": local["1"],
            "world_model_open_loop": multi, "world_model_open_loop_near_riser": local,
            "foot_contact_timing": self._contact_timing(values, np.ones(final, dtype=bool)),
            "foot_contact_timing_near_riser": self._contact_timing(values, near_riser),
            "imagination_seed_count": rollout_seeds,
            "imagination_transition_count": imagined,
            "imagination_cut_rate": rollout_cuts / imagined if imagined else None,
        }

    def _near_riser(self, coordinates):
        if not len(self.rises):
            return np.zeros(coordinates.shape, dtype=bool)
        return np.abs(coordinates[:, None] - self.rises[:, 0]).min(-1) <= NEAR_RISER_M

    @staticmethod
    def _contact_timing(values, selection):
        loaded = values["substep_loaded"][selection]
        terminal = values["terminal_contact"][selection]
        covered = int(loaded.sum())
        missed = int((loaded & ~terminal).sum())
        return {"foot_control_intervals": int(loaded.size), "loaded_in_any_substep": covered,
                "loaded_but_absent_at_end": missed, "end_snapshot_miss_rate": missed / covered if covered else None}

    @staticmethod
    def _errors(values):
        result = {"samples": len(values)}
        if len(values) == 0:
            return dict.fromkeys(ERROR_NAMES, None) | result
        means = values.mean(0)
        return result | {name: float(mean if name == "contact_brier" else np.sqrt(mean))
                         for name, mean in zip(ERROR_NAMES, means, strict=True)}
