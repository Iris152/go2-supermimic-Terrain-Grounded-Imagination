# Copyright (c) 2026-2027 zh
"""
内容：
    在真实 MuJoCo 高楼梯状态上对比策略方向导数，并记录想象路径项和分数项梯度。

用法：
    python tools/audit_grounded_gradients.py --checkpoint "$CHECKPOINT" \
        --output logs/gradient-audit/audit.json --seeds 33 41
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from agents.supermimic.buffer import Seed
from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.imagine import Imagination, likelihood_ratio_loss
from agents.supermimic.interfaces import TaskState, append_history
from agents.supermimic.policy import Critic
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import FEET, yaw_rotate_inverse
from src.tasks.locomotion.go2_supermimic.mdp.terrains import TerrainGeometry
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter
from src.tasks.locomotion.go2_supermimic.rl.world_model import Go2WorldModel
from tools.record_grounded_level5 import LEVEL, STAIRS, route_command

START_ALONG = -3.60
GOAL_ALONG = 3.55
METRICS = ("bootstrapped_return", "discounted_reward", "forward_displacement_m", "rear_min_elevation_change_m")
WM_SCORE_METRICS = ("event_gated_bootstrapped_return", *METRICS[1:])
WM_SCORE_BATCH_SIZE = 32


@dataclass(frozen=True)
class Route:
    origin: Tensor
    direction: Tensor
    speed: Tensor
    heading: float
    family_id: int


@dataclass(frozen=True)
class ReferenceStep:
    seed: Seed
    action: Tensor
    native_state: Tensor
    rng: Tensor


# ---------- 真实起点和可复现的分支 ----------

def make_route(adapter, speed, heading_deg):
    """沿碰撞箱体计算上行立缘的实际坐标与上一级表面。"""
    family_id = adapter.map.family_names.index(STAIRS[0])
    origin = adapter.map.origins[LEVEL, family_id]
    axis = int(heading_deg == 90)
    direction = torch.eye(2)[axis:axis + 1]
    route = Route(origin, direction, torch.tensor([speed]), math.radians(heading_deg), family_id)
    geometry = TerrainGeometry.from_model(adapter.raw_env.sim.mj_model, terrain_map=adapter.map)
    boxes = geometry.boxes[LEVEL * adapter.map.cols + family_id]
    centers = boxes[:, :2] - origin[:2]
    sizes = boxes[:, 2:4]
    other = 1 - axis
    on_line = centers[:, other].abs() <= sizes[:, other]
    centers, sizes, heights = centers[on_line, axis], sizes[on_line, axis], boxes[on_line, 4]
    starts, ends = centers - sizes, centers + sizes
    edges = torch.unique((torch.cat((starts, ends)) * 1e6).round() / 1e6)
    edges = edges[(edges > START_ALONG) & (edges < GOAL_ALONG)]
    probes = edges[:, None] + torch.tensor((-0.001, 0.001))
    inside = (probes[..., None] > starts) & (probes[..., None] < ends)
    before_after = torch.where(inside, heights, -torch.inf).amax(-1)
    rises = torch.isfinite(before_after).all(-1) & (before_after[:, 1] - before_after[:, 0] > 0.04)
    return route, torch.column_stack((edges[rises], before_after[rises, 1])).float()


def reset_route(adapter, route, seed):
    """常规重置重采执行器延迟的相位及 RNG，保留 startup 随机化。"""
    adapter.terrain_curriculum.family_ids.fill_(route.family_id)
    adapter.terrain_curriculum.levels.fill_(LEVEL)
    along = route.direction[0]
    lateral = torch.stack((-along[1], along[0]))
    offsets = route.origin.new_tensor(((0.0, 0.0), (0.17, 0.12), (0.17, -0.12),
                                       (-0.17, 0.12), (-0.17, -0.12)))
    footprint = offsets[:, :1] * along + offsets[:, 1:] * lateral
    start = START_ALONG * along
    ground = adapter.task.surface_height(route.origin[:2] + start + footprint).amax()
    z = float(ground - route.origin[2]) + 0.02
    reset_pose = adapter.raw_env.event_manager.get_term_cfg("reset_root").params["pose_range"]
    reset_pose.update(x=(float(start[0]),) * 2, y=(float(start[1]),) * 2,
                      z=(z,) * 2, yaw=(route.heading,) * 2)
    adapter.raw_env.seed(seed)
    adapter.set_play_commands()
    state = adapter.reset()
    adapter.set_play_commands(route_command(adapter.task, state, route.direction, route.origin, route.speed))
    frame = adapter.task.observe(adapter.get_state())
    return frame[:, None].repeat(1, adapter.task.spec.history_length, 1)


def decision_seed(adapter, history, command):
    adapter.set_play_commands(command)
    state = adapter.get_state()
    history[:, -1].copy_(adapter.task.observe(state))
    return Seed(state, history)


def native_state(adapter):
    data = adapter.raw_env.sim.data
    return torch.cat((data.time.clone()[:, None], data.qpos.clone(), data.qvel.clone(),
                      data.qacc_warmstart.clone(), data.ctrl.clone()), dim=-1)


@torch.no_grad()
def collect_reference(adapter, actor, route, seed, steps):
    """中心线执行产生审计起点及已执行前缀。"""
    task = adapter.task
    history = reset_route(adapter, route, seed)
    trace = []
    for _ in range(steps):
        current = adapter.get_state()
        position = task.world_position(current)[:, :2] - route.origin[:2]
        if bool(task.hard_termination(current).any() | (position.abs() >= 4).any()
                | ((position * route.direction).sum(-1) >= GOAL_ALONG).any()):
            break
        command = route_command(task, current, route.direction, route.origin, route.speed)
        frame = decision_seed(adapter, history, command)
        action = actor(frame.history)
        trace.append(ReferenceStep(frame, action, native_state(adapter), torch.get_rng_state()))
        result = adapter.step(action)
        history = append_history(frame.history, task.observe(result.next_state))
    return trace


def rear_positions(task, state: TaskState):
    """足端储存在航向系，转换到当前世界系后比较台阶及升高量。"""
    feet = state.physical[:, FEET].reshape(-1, 4, 3)[:, 2:]
    relative = yaw_rotate_inverse(feet, -task.yaw(state)[:, None])
    return task.world_position(state)[:, None] + relative


@torch.no_grad()
def select_anchors(task, trace, route, risers):
    """分别取外缘平整段及两后足尚未同时登台的最高已达立缘。"""
    widths = trace[0].seed.state.widths
    state = TaskState.from_flat(torch.cat([entry.seed.state.data for entry in trace]), widths)
    along = ((task.world_position(state)[:, :2] - route.origin[:2]) * route.direction).sum(-1)
    rear = rear_positions(task, state)
    rear_along = ((rear[..., :2] - route.origin[:2]) * route.direction).sum(-1)
    stable = ((along < risers[0, 0] - 0.48) & (torch.arange(along.numel()) >= 15)).nonzero().flatten()
    if not stable.numel():
        raise RuntimeError("No stable-ground gradient anchor before the first riser")
    stable_index = int(stable[stable.numel() // 2])
    chosen = [{"stratum": "stable", "index": stable_index, "base_along_m": float(along[stable_index])}]
    for rank in range(risers.shape[0] - 1, -1, -1):
        edge, upper = risers[rank]
        below_riser = (rear_along <= edge + 0.02) & (rear[..., 2] < upper + 0.04)
        candidates = ((along - edge).abs() <= 0.28) & below_riser.any(-1)
        if bool(candidates.any()):
            # 在机身接近越缘且仍有后足低于上踏面时量测，避免已登台的状态充当上行样本。
            distance = (along - (edge + 0.10)).abs().masked_fill(~candidates, torch.inf)
            index = int(distance.argmin())
            chosen.append({"stratum": "near_riser", "index": index, "base_along_m": float(along[index]),
                           "riser": rank + 1, "riser_along_m": float(edge), "upper_elevation_m": float(upper),
                           "rear_along_m": rear_along[index].tolist(), "rear_elevation_m": rear[index, :, 2].tolist()})
            break
    return chosen


@torch.no_grad()
def replay_prefix(adapter, route, seed, trace, index):
    """精确重播至采样点，核对任务态、积分量、历史和 Torch RNG。"""
    task = adapter.task
    history = reset_route(adapter, route, seed)
    for entry in trace[:index]:
        frame = decision_seed(adapter, history, entry.seed.state.command)
        result = adapter.step(entry.action)
        history = append_history(frame.history, task.observe(result.next_state))
    expected = trace[index]
    start = decision_seed(adapter, history, expected.seed.state.command)
    fields = {"task_state": (start.state.data, expected.seed.state.data),
              "actor_history": (start.history, expected.seed.history),
              "native_state": (native_state(adapter), expected.native_state),
              "torch_rng": (torch.get_rng_state(), expected.rng)}
    for name, (actual, recorded) in fields.items():
        if not torch.equal(actual, recorded):
            raise RuntimeError(f"Reference replay mismatch at seed={seed}, step={index}, field={name}")
    return start


def endpoint_motion(task, initial, final, direction):
    displacement = task.world_position(final) - task.world_position(initial)
    forward = (displacement[:, :2] * direction).sum(-1)
    rear_gain = rear_positions(task, final)[..., 2].amin(-1) - rear_positions(task, initial)[..., 2].amin(-1)
    return forward.mean(), rear_gain.mean()


@torch.no_grad()
def real_objective(adapter, actor, critic, cfg, start, direction, offset, action_noise):
    """同一固定命令下执行偏置后的闭环 actor，使用软终止期望回报评分。"""
    task = adapter.task
    state, history = start.state, start.history
    survival, discounted = 1.0, 0.0
    for step in range(cfg.horizon):
        action = actor(history) + offset + cfg.imagination_action_noise * action_noise[step]
        result = adapter.step(action)
        final = result.final_state
        failure = task.soft_termination(final)
        reward = task.reward(state, action, final, failure)
        discounted = discounted + cfg.gamma ** step * survival * reward
        survival = survival * (1 - failure)
        state = final
        history = append_history(history, task.observe(state))
    objective = discounted + cfg.gamma ** cfg.horizon * survival * critic(task.privileged(state))
    return torch.stack((objective.mean(), discounted.mean(),
                        *endpoint_motion(task, start.state, state, direction))), native_state(adapter)


# ---------- 想象方向导数及真实有限差分 ----------

class ProbedImagination(Imagination):
    """复用训练单步记录末状态与端点价值，用同一条想象轨迹计算两种目标。"""

    def _step(self, *args):
        result = super()._step(*args)
        self.final_state = result[0]
        self.cuts.append(result[-2])
        return result

    def _endpoint(self, *args):
        features, self.endpoint_value = super()._endpoint(*args)
        return features, self.endpoint_value


def model_objective(task, actor, model, critic, cfg, start, direction, offset, noise_seed):
    offset = offset.detach().clone().requires_grad_(True)
    imagination = ProbedImagination(task, lambda history: actor(history) + offset, model, critic, cfg)
    imagination.cuts = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(noise_seed)
        action_noise = []
        randn_like = torch.randn_like

        def capture_action_noise(tensor, *args, **kwargs):
            noise = randn_like(tensor, *args, **kwargs)
            action_noise.append(noise.detach().clone())
            return noise

        with patch("torch.randn_like", capture_action_noise):
            data = imagination.rollout(start)
    full = data.discounted_reward + cfg.gamma ** cfg.horizon * data.survival * imagination.endpoint_value
    motion = endpoint_motion(task, start.state, imagination.final_state, direction)
    cut_steps = ([step for step, cut in enumerate(imagination.cuts) if bool(cut.item())]
                 if imagination.event_gated else [])
    targets, values = imagination.lambda_returns(data)
    score_loss, _ = likelihood_ratio_loss(data.log_probabilities, targets - values,
                                          data.survivals[:, :-1], cfg.likelihood_ratio_coef)
    full_gradient = torch.autograd.grad(full.mean(), offset, retain_graph=True)[0][0]
    reward_gradient = torch.autograd.grad(data.discounted_reward.mean(), offset, retain_graph=True)[0][0]
    forward_gradient = torch.autograd.grad(motion[0], offset, retain_graph=True)[0][0]
    rear_gradient = torch.autograd.grad(motion[1], offset, retain_graph=True)[0][0]
    gated_gradient = torch.autograd.grad(data.objective.mean(), offset, retain_graph=True)[0][0]
    score_gradient = -torch.autograd.grad(score_loss, offset)[0][0]
    combined_gradient = gated_gradient + score_gradient
    gradients = torch.stack((full_gradient, reward_gradient, forward_gradient, rear_gradient, gated_gradient))
    model_values = torch.stack((full.mean(), data.discounted_reward.mean(), *motion, data.objective.mean()))
    directions = torch.stack((gated_gradient, score_gradient, combined_gradient))
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return {"values": model_values, "gradients": gradients, "directions": directions,
            "action_noise": torch.stack(action_noise), "event_cut_steps": cut_steps,
            "gradient_norms": {"event_gated_path": float(gated_gradient.norm()),
                               "score_function": float(score_gradient.norm()),
                               "combined": float(combined_gradient.norm()),
                               "path_score_cosine": float(torch.nn.functional.cosine_similarity(
                                   gated_gradient[None], score_gradient[None]).item())}}


def model_sample(task, actor, model, critic, cfg, start, direction, offset, action_noise, noise_seed):
    """批量运行固定动作高斯噪声的想象轨迹，返回每条轨迹的四项任务值。"""
    imagination = ProbedImagination(task, lambda history: actor(history) + offset, model, critic, cfg)
    imagination.cuts = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(noise_seed)
        action_noises = iter(action_noise.unbind(dim=0))

        def feed_action_noise(tensor):
            noise = next(action_noises)
            if noise.shape != tensor.shape:
                raise RuntimeError("Action noise shape differs from policy output")
            return noise

        with patch("torch.randn_like", feed_action_noise), torch.no_grad():
            data = imagination.rollout(start)
    displacement = task.world_position(imagination.final_state) - task.world_position(start.state)
    forward = (displacement[:, :2] * direction).sum(dim=-1)
    initial_rear = rear_positions(task, start.state)[..., 2].amin(dim=-1)
    final_rear = rear_positions(task, imagination.final_state)[..., 2].amin(dim=-1)
    return torch.stack((data.objective, data.discounted_reward, forward, final_rear - initial_rear), dim=-1)


def model_metric_samples(task, actor, model, critic, cfg, start, direction, offset, noise, seed):
    """按固定批大小运行共同噪声样本，控制地形查询的 CPU 内存峰值。"""
    outputs = []
    for index, chunk in enumerate(noise.split(WM_SCORE_BATCH_SIZE, dim=1)):
        count = chunk.shape[1]
        states = TaskState.from_flat(start.state.data.repeat(count, 1), start.state.widths)
        batch = Seed(states, start.history.repeat(count, 1, 1))
        outputs.append(model_sample(task, actor, model, critic, cfg, batch, direction, offset, chunk, seed + index))
    return torch.cat(outputs, dim=0)


def bootstrap_direction_comparison(score_samples, fd_samples, bootstrap_draws, bootstrap_seed):
    """对配对轨迹重采样，汇总方向余弦、相对尺度和分方向差异区间。"""
    if not bool(torch.isfinite(score_samples).all() & torch.isfinite(fd_samples).all()):
        raise RuntimeError("Nonfinite World Model score or finite-difference sample")
    score_samples, fd_samples = score_samples.double(), fd_samples.double()
    sample_count = score_samples.shape[0]
    generator = torch.Generator().manual_seed(bootstrap_seed)
    indices = torch.randint(sample_count, (bootstrap_draws, sample_count), generator=generator)
    score_means = score_samples[indices].mean(dim=1)
    fd_means = fd_samples[indices].mean(dim=1)
    cosine = torch.nn.functional.cosine_similarity(score_means, fd_means, dim=-1)
    relative_magnitude = score_means.norm(dim=-1) / fd_means.norm(dim=-1).clamp_min(1e-12)
    paired_difference = score_means - fd_means
    interval = score_samples.new_tensor((0.025, 0.975))
    cosine_interval = torch.quantile(cosine, interval).tolist()
    magnitude_interval = torch.quantile(relative_magnitude, interval).tolist()
    difference_interval = torch.quantile(paired_difference, interval, dim=0).T.tolist()
    score_mean, fd_mean = score_samples.mean(dim=0), fd_samples.mean(dim=0)
    return {
        "sample_count": sample_count,
        "score_projection_mean": score_mean.tolist(),
        "fd_projection_mean": fd_mean.tolist(),
        "direction_cosine": float(torch.nn.functional.cosine_similarity(score_mean, fd_mean, dim=0)),
        "score_to_fd_relative_magnitude": float(score_mean.norm() / fd_mean.norm().clamp_min(1e-12)),
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_95_ci": {
            "direction_cosine": cosine_interval,
            "score_to_fd_relative_magnitude": magnitude_interval,
            "paired_score_minus_fd_by_direction": difference_interval,
        },
    }


def model_score_vs_common_noise_fd(task, actor, model, critic, cfg, start, directions,
                                   forward_direction, epsilons, sample_count, bootstrap_draws, seed):
    """在同一批策略噪声下比较想象期望回报的 score 估计与中心差分。"""
    noise_seed = seed + 900000000
    # 命令记忆的随机流与独立采样的策略噪声使用不同种子。
    rollout_seed = seed + 800000000
    generator = torch.Generator().manual_seed(noise_seed)
    shape = (cfg.horizon, sample_count, directions.shape[-1])
    noise = torch.randn(shape, generator=generator, dtype=directions.dtype)
    zero = directions.new_zeros((1, directions.shape[-1]))
    zero_noise = noise.new_zeros((cfg.horizon, 1, directions.shape[-1]))
    baseline = model_sample(task, actor, model, critic, cfg, start, forward_direction,
                            zero, zero_noise, rollout_seed)[0]
    center = model_metric_samples(task, actor, model, critic, cfg, start, forward_direction,
                                  zero, noise, rollout_seed)
    if not bool(torch.isfinite(center).all() & torch.isfinite(baseline).all()):
        raise RuntimeError(f"Nonfinite World Model return or baseline at noise seed {noise_seed}")

    projected_score = (noise.sum(dim=0) @ directions.T) / cfg.imagination_action_noise
    score_samples = (center - baseline)[:, :, None] * projected_score[:, None, :]
    results = []
    for epsilon in epsilons:
        direction_differences = []
        for direction in directions:
            offset = epsilon * direction[None]
            positive = model_metric_samples(task, actor, model, critic, cfg, start, forward_direction,
                                            offset, noise, rollout_seed)
            negative = model_metric_samples(task, actor, model, critic, cfg, start, forward_direction,
                                            -offset, noise, rollout_seed)
            direction_differences.append((positive - negative) / (2 * epsilon))
        fd_samples = torch.stack(direction_differences, dim=-1)
        results.append({
            "epsilon": epsilon,
            "metrics": {metric: bootstrap_direction_comparison(score_samples[:, index], fd_samples[:, index],
                                                               bootstrap_draws, seed + int(epsilon * 1e6))
                        for index, metric in enumerate(WM_SCORE_METRICS)},
        })
    return {
        "estimator": "world-model event-gated expected return, separate from real MuJoCo FD",
        "score_gradient": "Raw trajectory score times centered outcome; the training lambda-advantage "
                          "normalization and score coefficient are excluded.",
        "projection_space": "The three reference directions are nonorthogonal and span at most two dimensions.",
        "action_noise_sigma": cfg.imagination_action_noise,
        "fixed_zero_action_noise_baseline": dict(zip(WM_SCORE_METRICS, baseline.tolist())),
        "center_metric_means": dict(zip(WM_SCORE_METRICS, center.mean(dim=0).tolist())),
        "score_function_samples": sample_count,
        "directions": ["event_gated_path", "score_function", "combined"],
        "sample_noise_seed": noise_seed,
        "rollout_randomness_seed": rollout_seed,
        "sample_noise_shape": list(shape),
        "model_batch_size": WM_SCORE_BATCH_SIZE,
        "results_by_epsilon": results,
    }


def audit_model_score_only(task, actor, model, direction_model, direction_critic,
                           candidate_cfg, direction_cfg, route, trace, anchors, epsilons,
                           score_samples, bootstrap_draws, seed):
    """复用真实锚点，只评估世界模型期望回报的分数项与共同噪声差分。"""
    results = []
    for anchor in anchors:
        index = anchor["index"]
        start = trace[index].seed
        noise_seed = seed * 100000 + index
        zero = torch.zeros_like(trace[index].action)
        reference = model_objective(task, actor, direction_model, direction_critic, direction_cfg,
                                    start, route.direction, zero, noise_seed)
        directions = reference["directions"]
        estimate = model_score_vs_common_noise_fd(task, actor, model, direction_critic, candidate_cfg,
                                                  start, directions, route.direction, epsilons, score_samples,
                                                  bootstrap_draws, noise_seed)
        results.append({**anchor, "seed": seed, "reference_prefix_control_steps": index,
                        "anchor_command": start.state.command.tolist(), "direction_seed": noise_seed,
                        "reference_event_cut_steps": reference["event_cut_steps"],
                        "reference_action_bias_directions": directions.tolist(),
                        "world_model_score_vs_common_noise_fd": estimate})
    return results


def audit_anchor(adapter, actor, model, critic, direction_model, direction_critic, cfg, direction_cfg,
                 route, seed, trace, anchor, epsilons, noise_seed, score_samples, bootstrap_draws):
    """每个有限差分分支均复演同一起点，通过两个零扰动分支校验后续时序。"""
    task = adapter.task
    index = anchor["index"]
    start = trace[index].seed
    base = torch.zeros_like(trace[index].action, requires_grad=True)

    imagined = model_objective(task, actor, model, critic, cfg, start, route.direction, base, noise_seed)
    direction_probe = (imagined if model is direction_model else
                       model_objective(task, actor, direction_model, direction_critic, direction_cfg, start,
                                       route.direction, base, noise_seed))
    directions, action_noise = direction_probe["directions"], imagined["action_noise"]
    world_model_score = model_score_vs_common_noise_fd(task, actor, model, direction_critic, cfg, start, directions,
                                                       route.direction, epsilons, score_samples,
                                                       bootstrap_draws, noise_seed)
    paired = replay_prefix(adapter, route, seed, trace, index)
    real_center, endpoint = real_objective(adapter, actor, critic, cfg, paired, route.direction,
                                           base.detach(), action_noise)
    paired = replay_prefix(adapter, route, seed, trace, index)
    repeat, repeat_endpoint = real_objective(adapter, actor, critic, cfg, paired, route.direction,
                                             base.detach(), action_noise)
    if not (torch.equal(real_center, repeat) and torch.equal(endpoint, repeat_endpoint)):
        raise RuntimeError(f"Zero-perturbation real branches disagree at seed={seed}, step={index}")

    gradient = imagined["gradients"]
    cut_steps = imagined["event_cut_steps"]
    finite_differences = []
    for epsilon in epsilons:
        real_fd, model_fd, event_mask_change = [], [], []
        for direction in directions:
            delta = epsilon * direction[None]
            paired = replay_prefix(adapter, route, seed, trace, index)
            positive, _ = real_objective(adapter, actor, critic, cfg, paired, route.direction, delta, action_noise)
            paired = replay_prefix(adapter, route, seed, trace, index)
            negative, _ = real_objective(adapter, actor, critic, cfg, paired, route.direction, -delta, action_noise)
            real_fd.append((positive - negative) / (2 * epsilon))
            model_positive = model_objective(task, actor, model, critic, cfg, start, route.direction,
                                             delta, noise_seed)
            model_negative = model_objective(task, actor, model, critic, cfg, start, route.direction,
                                             -delta, noise_seed)
            positive_cuts, negative_cuts = model_positive["event_cut_steps"], model_negative["event_cut_steps"]
            model_fd.append((model_positive["values"] - model_negative["values"]) / (2 * epsilon))
            event_mask_change.append(positive_cuts != cut_steps or negative_cuts != cut_steps)
        finite_differences.append({
            "epsilon": epsilon,
            "real": torch.stack(real_fd, dim=-1).tolist(),
            "world_model": torch.stack(model_fd, dim=-1).tolist(),
            "changed_event_mask_direction_count": sum(event_mask_change),
        })
    return {**anchor, "seed": seed, "real_center": real_center.tolist(),
            "world_model_center": imagined["values"].detach().tolist(), "event_cut_steps": cut_steps,
            "gradient_norms": imagined["gradient_norms"],
            "gradient_directions": directions.tolist(), "action_noise": action_noise.tolist(),
            "noise_seed": noise_seed, "anchor_command": start.state.command.tolist(),
            "reference_prefix_control_steps": index,
            "world_model_autograd": gradient.tolist(),
            "world_model_directional_autograd": (gradient @ directions.T).tolist(),
            "world_model_score_vs_common_noise_fd": world_model_score,
            "paired_real_replays": 2 + 2 * len(directions) * len(epsilons),
            "paired_zero_replay_exact": True, "finite_differences": finite_differences}


def vector_agreement(reference, estimate, tolerance):
    """在相同单位方向投影上汇总余弦、符号、幅度和误差。"""
    reference, estimate = reference.double().flatten(), estimate.double().flatten()
    ref_norm, est_norm = reference.norm(), estimate.norm()
    active = reference.abs() > tolerance
    return {
        "direction_count": reference.numel(),
        "reference_nonzero_count": int(active.sum()),
        "cosine": float(torch.dot(reference, estimate) / (ref_norm * est_norm))
        if ref_norm > tolerance and est_norm > tolerance else None,
        "sign_agreement": float((reference[active].sign() == estimate[active].sign()).double().mean())
        if active.any() else None,
        "gradient_norm_ratio": float(est_norm / ref_norm) if ref_norm > tolerance else None,
        "rmse": float((reference - estimate).square().mean().sqrt()),
    }


def comparison_summary(samples, epsilons):
    summary = []
    for epsilon_index, epsilon in enumerate(epsilons):
        true = torch.tensor([sample["finite_differences"][epsilon_index]["real"] for sample in samples])
        model_fd = torch.tensor([sample["finite_differences"][epsilon_index]["world_model"] for sample in samples])
        gradients = torch.tensor([sample["world_model_directional_autograd"] for sample in samples])
        objective = {metric: {
            "ungated_autograd_vs_real_fd": vector_agreement(true[:, row], gradients[:, row], 1e-6),
            "ungated_autograd_vs_matching_model_fd": vector_agreement(model_fd[:, row], gradients[:, row], 1e-6),
        } for row, metric in enumerate(METRICS)}
        objective["bootstrapped_return"].update({
            "event_gated_autograd_vs_real_ungated_fd": vector_agreement(true[:, 0], gradients[:, -1], 1e-6),
            "event_gated_autograd_vs_matching_model_fd": vector_agreement(model_fd[:, -1], gradients[:, -1], 1e-6),
        })
        directions = []
        for index, name in enumerate(("event_gated_path", "score_function", "combined")):
            derivatives = true[:, 0, index]
            directions.append({"name": name, "mean_real_return_derivative": float(derivatives.mean()),
                               "positive_real_return_share": float((derivatives > 1e-6).float().mean()),
                               "mean_model_return_derivative": float(model_fd[:, 0, index].mean())})
        summary.append({"epsilon": epsilon, "metrics": objective, "reference_gradient_directions": directions})
    return summary


def stochastic_gradients(task, actor, model, critic, cfg, starts, noise_draws, noise_seed):
    """从同一批随机想象计算训练路径项及分数项的完整 Actor 参数梯度。"""
    data = torch.cat([start.state.data for start in starts]).repeat_interleave(noise_draws, dim=0)
    history = torch.cat([start.history for start in starts]).repeat_interleave(noise_draws, dim=0)
    seed = Seed(TaskState.from_flat(data, starts[0].state.widths), history)
    actor.requires_grad_(True)
    parameters = tuple(actor.policy_parameters())
    imagination = Imagination(task, actor, model, critic, cfg)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(noise_seed)
        rollout = imagination.rollout(seed)
        targets, values = imagination.lambda_returns(rollout)
        advantages = targets - values
        score_loss, _ = likelihood_ratio_loss(rollout.log_probabilities, advantages,
                                              rollout.survivals[:, :-1], cfg.likelihood_ratio_coef)
        path = torch.autograd.grad(-rollout.objective.mean(), parameters, retain_graph=True)
        score = torch.autograd.grad(score_loss, parameters)
    actor.requires_grad_(False)
    path, score = [torch.cat([gradient.flatten() for gradient in group]).double() for group in (path, score)]
    return {
        "rollouts": data.shape[0],
        "total_steps": data.shape[0] * cfg.horizon,
        "path_gradient_norm": float(path.norm()),
        "score_gradient_norm_with_coefficient": float(score.norm()),
        "combined_gradient_norm": float((path + score).norm()),
        "path_vs_score": vector_agreement(path, score, 1e-12),
        "advantage_std": float(advantages.std(unbiased=False)),
        "event_cut_rate": float(rollout.gradient_cut_share),
    }


# ---------- 命令行入口 ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reference-checkpoint", type=Path,
                        help="Keep the actor and real anchors fixed across different world models")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(33, 41))
    parser.add_argument("--maximum-reference-steps", type=int, default=900)
    parser.add_argument("--speed", type=float, default=0.8)
    parser.add_argument("--heading-deg", type=int, choices=(0, 90), default=0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epsilons", type=float, nargs="+", default=(0.02, 0.05))
    parser.add_argument("--score-noise", type=float, default=0.2)
    parser.add_argument("--score-coef", type=float, default=0.1)
    parser.add_argument("--score-noise-draws", type=int, default=16)
    parser.add_argument("--wm-score-samples", type=int, default=32,
                        help="Common action-noise rollouts for the World Model score/FD comparison")
    parser.add_argument("--wm-score-bootstrap-draws", type=int, default=2000)
    parser.add_argument("--wm-score-only", action="store_true",
                        help="Audit common-noise World Model score/FD at real anchors without repeated real FD")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct nonnegative integers")
    positive_values = (args.speed, args.score_noise, args.score_coef, *args.epsilons)
    if min(args.maximum_reference_steps, args.score_noise_draws, args.horizon,
           args.wm_score_samples, args.wm_score_bootstrap_draws) <= 0:
        parser.error("Reference steps, horizon and noise draws must be positive")
    if args.wm_score_only and args.reference_checkpoint is None:
        parser.error("--wm-score-only requires --reference-checkpoint for shared actor and directions")
    if not all(math.isfinite(value) and value > 0 for value in positive_values):
        parser.error("Speed, score settings and finite-difference scales must be finite and positive")

    torch.set_num_threads(1)
    checkpoint = args.checkpoint.expanduser().resolve()
    reference = checkpoint if args.reference_checkpoint is None else args.reference_checkpoint.expanduser().resolve()
    source = load_playback_source(checkpoint)
    actor_source = source if reference == checkpoint else load_playback_source(reference)
    actor, reference_config = checkpoint_actor(actor_source.checkpoint)
    config = SuperMimicConfig(**source.checkpoint["config"])
    actor_source.cfg.env.num_envs = 1
    actor_source.cfg.terrain.mode = "rough"
    adapter = Go2TransitionAdapter(actor_source.cfg, play=True, device="cpu", no_terminations=True)
    try:
        task = adapter.task
        model = Go2WorldModel(task, config.wm_hidden)
        model.load_state_dict(source.checkpoint["world_model"], strict=True)
        model.eval().requires_grad_(False)
        critic = Critic(task.spec.privileged_dim, config.critic_hidden)
        critic.load_state_dict(source.checkpoint["critic"], strict=True)
        critic.eval().requires_grad_(False)
        direction_model, direction_critic = model, critic
        if reference != checkpoint:
            direction_model = Go2WorldModel(task, reference_config.wm_hidden)
            direction_model.load_state_dict(actor_source.checkpoint["world_model"], strict=True)
            direction_model.eval().requires_grad_(False)
            direction_critic = Critic(task.spec.privileged_dim, reference_config.critic_hidden)
            direction_critic.load_state_dict(actor_source.checkpoint["critic"], strict=True)
            direction_critic.eval().requires_grad_(False)
        paired_config = replace(config, horizon=args.horizon, compile_imagination=False,
                                imagination_action_noise=args.score_noise,
                                likelihood_ratio_coef=args.score_coef)
        direction_config = replace(reference_config, horizon=args.horizon, compile_imagination=False,
                                   imagination_action_noise=args.score_noise,
                                   likelihood_ratio_coef=args.score_coef)
        stochastic = replace(config, compile_imagination=False, imagination_action_noise=args.score_noise,
                             likelihood_ratio_coef=args.score_coef)
        route, risers = make_route(adapter, args.speed, args.heading_deg)
        if risers.numel() == 0:
            raise RuntimeError("The audit terrain has no up-risers on the centerline")
        if args.wm_score_only:
            samples = []
            for seed in args.seeds:
                trace = collect_reference(adapter, actor, route, seed, args.maximum_reference_steps)
                if len(trace) <= 15:
                    raise RuntimeError(f"The reference run ended before forming audit anchors at seed={seed}")
                anchors = select_anchors(task, trace, route, risers)
                for anchor in anchors:
                    print(f"[INFO] World Model score audit seed {seed}, {anchor['stratum']} "
                          f"at control step {anchor['index']}", flush=True)
                samples.extend(audit_model_score_only(task, actor, model, direction_model,
                                                       direction_critic, paired_config, direction_config,
                                                       route, trace, anchors, args.epsilons,
                                                       args.wm_score_samples, args.wm_score_bootstrap_draws,
                                                       seed))
            report = {
                "checkpoint": str(checkpoint), "reference_actor_checkpoint": str(reference),
                "reference_actor_iteration": actor_source.checkpoint["iteration"],
                "iteration": source.checkpoint["iteration"], "terrain_family": STAIRS[0], "level": LEVEL,
                "terrain_seed": actor_source.cfg.terrain.seed, "startup_seed": actor_source.cfg.env.seed,
                "physics": "MuJoCo Warp CPU reference prefix; World Model-only gradient comparison",
                "dt_s": task.dt, "speed_mps": args.speed, "heading_deg": args.heading_deg,
                "seeds": args.seeds, "paired_horizon_steps": paired_config.horizon,
                "finite_difference_epsilons": args.epsilons,
                "world_model_score_samples": args.wm_score_samples,
                "world_model_score_bootstrap_draws": args.wm_score_bootstrap_draws,
                "world_model_metrics": list(WM_SCORE_METRICS),
                "world_model_score_critic_checkpoint": str(reference),
                "real_mujoco_gradient_fd": "not_run_in_wm_score_only_mode",
                "protocol": {
                    "anchors": "Use the common reference Actor to collect deterministic real prefixes and select anchors.",
                    "directions": "Reuse the reference checkpoint's event-gated path, score and combined "
                                  "12-D action-mean-bias directions for every candidate.",
                    "estimators": "At each anchor, compare Gaussian score-function and central finite-difference "
                                 "projections for the same candidate World Model outcomes and common action noise. "
                                 "All candidates use the reference Critic, Actor, and action-bias directions. "
                                 "The score control variate is that candidate's zero-action-noise rollout from "
                                 "the same anchor, fixed independently of the sampled trajectories. "
                                 "Paired percentile bootstrap intervals quantify Monte Carlo uncertainty. "
                                 "These model-only estimates are separate from real MuJoCo finite differences.",
                },
                "samples": samples,
            }
        else:
            samples = []
            strata = {"stable": [], "near_riser": []}
            for seed in args.seeds:
                trace = collect_reference(adapter, actor, route, seed, args.maximum_reference_steps)
                if len(trace) <= 15:
                    raise RuntimeError(f"The reference run ended before forming audit anchors at seed={seed}")
                anchors = select_anchors(task, trace, route, risers)
                for anchor in anchors:
                    print(f"[INFO] Gradient audit seed {seed}, {anchor['stratum']} at control step {anchor['index']}",
                          flush=True)
                    noise_seed = seed * 100000 + anchor["index"]
                    sample = audit_anchor(adapter, actor, model, critic, direction_model, direction_critic,
                                          paired_config, direction_config, route, seed, trace, anchor,
                                          args.epsilons, noise_seed, args.wm_score_samples,
                                          args.wm_score_bootstrap_draws)
                    samples.append(sample)
                    strata[anchor["stratum"]].append(trace[anchor["index"]].seed)
            summaries = {}
            for name, starts in strata.items():
                observations = [sample for sample in samples if sample["stratum"] == name]
                summaries[name] = {"anchor_count": len(starts),
                                   "paired_fd": comparison_summary(observations, args.epsilons) if starts else [],
                                   "stochastic": stochastic_gradients(task, actor, model, critic, stochastic, starts,
                                                                      args.score_noise_draws, 8011)
                                   if starts else None}
            report = {
                "checkpoint": str(checkpoint), "reference_actor_checkpoint": str(reference),
                "reference_actor_iteration": actor_source.checkpoint["iteration"],
                "iteration": source.checkpoint["iteration"], "terrain_family": STAIRS[0], "level": LEVEL,
                "terrain_seed": actor_source.cfg.terrain.seed, "startup_seed": actor_source.cfg.env.seed,
                "physics": "MuJoCo Warp CPU", "dt_s": task.dt,
                "speed_mps": args.speed, "heading_deg": args.heading_deg, "seeds": args.seeds,
                "risers_along_and_upper_elevation_m": risers.tolist(),
                "paired_horizon_steps": paired_config.horizon,
                "stochastic_horizon_steps": stochastic.horizon,
                "stochastic_noise": stochastic.imagination_action_noise,
                "stochastic_score_coef": stochastic.likelihood_ratio_coef,
                "world_model_score_samples": args.wm_score_samples,
                "world_model_score_bootstrap_draws": args.wm_score_bootstrap_draws,
                "world_model_score_critic_checkpoint": str(reference),
                "action_directions": ["event_gated_path_gradient", "score_function_gradient", "their_sum"],
                "paired_metrics": list(METRICS),
                "world_model_metrics": list(METRICS) + ["event_gated_bootstrapped_return"],
                "protocol": {
                    "motion": "Progress and lowest rear foot elevation changes use the horizon endpoint.",
                    "paired_fd": "Inject the same additive 12-D bias into the closed-loop actor at each control step. "
                                 "After matched real prefix replay, keep the anchor command fixed within each probe. "
                                 "Use one identical sampled action-noise sequence across all paired real/model branches. "
                                 "The real and model objectives use task reward, soft failure and the candidate critic.",
                    "directions": "Normalize additive output-bias gradients of the reference checkpoint's world model "
                                  "and critic into path, score and combined directions. These reference directions are "
                                  "shared across candidate checkpoints. Reported cosines compare their three projections. "
                                  "The score direction estimates an expectation gradient from one sampled trajectory, "
                                  "whereas paired fixed-noise FD differentiates its conditional sample path.",
                    "event_gate": "Event-gated autograd versus real full-return FD compares different targets. "
                                  "The matching model FD uses the same forward objective under those gates. "
                                  "Training stop-gradients remain active in autograd, while finite differences "
                                  "recompute terrain features and normals, so their derivatives can differ.",
                    "score": "Full Actor parameter gradients on the same stochastic imagined rollouts. "
                             "The score coefficient is applied, the auxiliary velocity loss is excluded, "
                             "and each paired finite difference reuses one fixed sampled action-noise sequence.",
                },
                "strata": summaries,
                "samples": samples,
            }
    finally:
        adapter.close()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"[PASS] Saved {len(samples)} paired gradient anchors to {output}", flush=True)


if __name__ == "__main__":
    main()
