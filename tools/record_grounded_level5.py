# Copyright (c) 2026-2027 zh
"""
内容：
    录制固定 Level 5 地形上的 Go2 真实轨迹与逐帧 12 步世界模型预测。
    评估模式按固定中心线执行真实策略，记录台阶、物理子步和多步预测误差。

用法：
    MUJOCO_GL=egl python tools/record_grounded_level5.py --checkpoint /path/model_15000.pt --output-dir /path/demo
    python tools/record_grounded_level5.py --checkpoint /path/model_15000.pt --output-dir /path/results \
        --evaluate-only --levels 5 --seed 33
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.supermimic.interfaces import TaskState, append_history
from src.tasks.locomotion.go2_supermimic.mdp import terrains
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import JOINT_OFFSET, POSE
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import JOINT_NAMES
from src.tasks.locomotion.go2_supermimic.rl import playback
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter
from src.tasks.locomotion.go2_supermimic.rl.world_model import Go2WorldModel
from tools.stair_climb_metrics import (
    MULTISTEP_STRIDE, NEAR_RISER_M, NORMAL_LOAD_THRESHOLD_N, PREDICTION_HORIZONS, StairMetrics, open_loop_errors,
)

LEVEL = 5
FORECAST_STEPS = 12
FPS = 25
IMAGINATION_SEED_STRIDE = 25
SLOPES = ("hf_pyramid_slope", "hf_pyramid_slope_inv")
STAIRS = ("pyramid_stairs_3", "pyramid_stairs_inv_3")
TITLES = {
    "flat": "Flat reference",
    "box_random_grid": "Random-height blocks",
    "hf_pyramid_slope": "Pyramid slope",
    "hf_pyramid_slope_inv": "Inverted slope to basin",
    "pyramid_stairs_3": "Pyramid stairs",
    "pyramid_stairs_inv_3": "Inverted stairs",
}
FAMILIES = ("flat", "box_random_grid", *SLOPES, *STAIRS)
OUTCOMES = ("time_limit", "reached_goal", "fall", "left_terrain", "reset")


def slope_generator(cfg):
    """用 MjLab 原生斜坡参数构建补充地图，保留训练地图本身。"""
    from mjlab.terrains.config import ROUGH_TERRAINS_CFG

    generator = _NATIVE_GENERATOR(cfg)
    generator.sub_terrains = {
        name: deepcopy(ROUGH_TERRAINS_CFG.sub_terrains[name]) for name in SLOPES
    }
    generator.num_cols = len(SLOPES)
    return generator


_NATIVE_GENERATOR = terrains.reference_generator


def evaluation_generator(terrain_cfg, *, stair_height, tread_depth):
    """只替换评估地图的楼梯几何参数。"""
    generator = _NATIVE_GENERATOR(terrain_cfg)
    if stair_height is not None or tread_depth is not None:
        for family in STAIRS:
            stair = generator.sub_terrains[family]
            generator.sub_terrains[family] = replace(
                stair,
                step_height_range=((stair_height, stair_height) if stair_height is not None
                                   else stair.step_height_range),
                step_width=tread_depth if tread_depth is not None else stair.step_width,
            )
    return generator


@contextmanager
def capture_environment(args, source, *, supplemental_slopes):
    """装配固定地块播放环境及检查点网络，评估配置只在独立副本生效。"""
    cfg = deepcopy(source.cfg)
    cfg.env.num_envs = len(args.speeds)
    if args.startup_seed is not None:
        cfg.env.seed = args.startup_seed
    if args.terrain_seed is not None:
        cfg.terrain.seed = args.terrain_seed
    generator = (slope_generator if supplemental_slopes else
                 partial(evaluation_generator, stair_height=args.stair_height, tread_depth=args.tread_depth))
    torch.manual_seed(cfg.env.seed)
    with patch.object(terrains, "reference_generator", generator):
        adapter = Go2TransitionAdapter(cfg, device=args.device, play=True, no_terminations=True)
    try:
        env = playback.SuperMimicPlayEnv(adapter)
        policy = build_playback_policy(source, adapter)
        actor = lambda observations: policy(observations["history"])
        model = Go2WorldModel(adapter.task, tuple(source.checkpoint["config"]["wm_hidden"])).to(adapter.device)
        model.load_state_dict(source.checkpoint["world_model"], strict=True)
        model.eval().requires_grad_(False)
        yield env, actor, model
    finally:
        adapter.close()


def route_command(task, state, direction, origin, speed):
    """使用当前位置和朝向计算中心线反馈，只通过 Actor 原有速度命令接口。"""
    yaw = task.yaw(state)
    relative = state.physical[:, POSE.start:POSE.start + 2] - origin[:2]
    lateral_axis = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    lateral_error = (relative * lateral_axis).sum(-1)
    correction = (-1.3 * lateral_error).clamp(-0.6, 0.6)
    desired_xy = speed[:, None] * direction + correction[:, None] * lateral_axis
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)
    left = torch.stack((-yaw.sin(), yaw.cos()), -1)
    yaw_error = torch.atan2(
        forward[:, 0] * direction[:, 1] - forward[:, 1] * direction[:, 0],
        (forward * direction).sum(-1),
    )
    return torch.stack(((desired_xy * forward).sum(-1), (desired_xy * left).sum(-1),
                        (2.0 * yaw_error).clamp(-1.3, 1.3)), -1)


def imagined_route(task, actor, model, current, history, direction, origin, speed, steps):
    """对每个真实种子递归更新预测状态、命令及盲策略历史。"""
    for _ in range(steps):
        current.command.copy_(route_command(task, current, direction, origin, speed))
        frame = task.observe(current, noisy=False)
        history = torch.cat((history[:, :-1], frame[:, None]), dim=1)
        future = model(current, actor({"history": history}))
        yield current, future
        history = append_history(history, task.observe(future, noisy=False))
        current = future


@torch.inference_mode()
def forecast(task, actor, model, states, histories, qpos, addresses, direction, origin, speed):
    """每一批元素从各自真实帧开始，预测状态和 Actor 历史逐步自回归。"""
    root, joints = addresses
    endpoints, paths = [], []
    for start in range(0, qpos.shape[0], 128):
        rows = slice(start, start + 128)
        current = states.index(rows).detached_clone()
        history = histories[rows]
        route = direction.expand(history.shape[0], -1)
        requested_speed = speed.expand(history.shape[0])
        path = [task.world_position(current)]
        for _, current in imagined_route(task, actor, model, current, history, route, origin, requested_speed,
                                         FORECAST_STEPS):
            path.append(task.world_position(current))
        pose = qpos[rows].clone()
        pose[:, root:root + 3] = path[-1]
        pose[:, root + 3:root + 7] = current.physical[:, task.root_quat]
        pose[:, joints] = current.physical[:, JOINT_OFFSET] + task.default_joint_pos
        endpoints.append(pose)
        paths.append(torch.stack(path, 1))
    endpoints, paths = torch.cat(endpoints), torch.cat(paths)
    if not (torch.isfinite(endpoints).all() and torch.isfinite(paths).all()):
        raise FloatingPointError("The world model produced a non-finite prediction")
    return endpoints, paths


def count_imagined_cuts(task, actor, model, states, histories, direction, origin, speed, steps, valid_steps):
    """从未终止的真实种子估计部署式闭环想象中的事件比例。"""
    time = torch.arange(states.data.shape[0], device=states.data.device)[:, None]
    samples = (time < valid_steps) & (time % IMAGINATION_SEED_STRIDE == 0)
    seeds, rows = samples.nonzero(as_tuple=True)
    counts = torch.zeros_like(rows)
    if task.event_gated_return and len(rows):
        for before, after in imagined_route(task, actor, model, states.index((seeds, rows)), histories[seeds, rows],
                                            direction[rows], origin, speed[rows], steps):
            counts += task.policy_gradient_cut(before, after)
    totals = torch.zeros_like(valid_steps).scatter_add_(0, rows, counts)
    return samples.sum(0).tolist(), totals.tolist()


def prediction_error(real, predicted, addresses):
    """只评价片段中具备未来 12 步真实参考的预测种子。"""
    root, joints = addresses
    count = real.shape[0] - FORECAST_STEPS
    if count <= 0:
        return {"sample_count": 0, "base_position_rmse_m": None,
                "base_orientation_rmse_deg": None, "joint_position_rmse_rad": None}
    real, predicted = real[FORECAST_STEPS:], predicted[:-FORECAST_STEPS]
    pos_error = predicted[:, root:root + 3] - real[:, root:root + 3]
    actual_quat = torch.nn.functional.normalize(real[:, root + 3:root + 7])
    predicted_quat = torch.nn.functional.normalize(predicted[:, root + 3:root + 7])
    angle_deg = torch.rad2deg(2 * torch.acos((actual_quat * predicted_quat).sum(-1).abs().clamp_max(1)))
    return {"sample_count": count, "base_position_rmse_m": float(pos_error.square().sum(-1).mean().sqrt()),
            "base_orientation_rmse_deg": float(angle_deg.square().mean().sqrt()),
            "joint_position_rmse_rad": float((predicted[:, joints] - real[:, joints]).square().mean().sqrt())}


@torch.inference_mode()
def capture(env, actor, model, family, *, seed, speeds, duration, level=LEVEL, stair_route="across",
            imagination_steps=None, video_heading_deg=None):
    """在固定中心线播真实策略，按所选模式评估每个尝试或录制代表路线。"""
    adapter, task = env.adapter, env.adapter.task
    family_index = adapter.map.family_names.index(family)
    origin = adapter.map.origins[level, family_index]
    adapter.terrain_curriculum.family_ids.fill_(family_index)
    adapter.terrain_curriculum.levels.fill_(level)
    sim = env.sim
    root = int(sim.mj_model.joint("robot/floating_base_joint").qposadr[0])
    joints = [int(sim.mj_model.joint("robot/" + name).qposadr[0]) for name in JOINT_NAMES]
    addresses = (root, joints)
    if family in STAIRS and stair_route == "down":
        route_limits = (0.0, 3.55) if family == STAIRS[0] else (-3.60, 0.0)
    else:
        route_limits = (-3.60, 0.45 if family == SLOPES[1] else 3.55)
    route_length = route_limits[1] - route_limits[0]
    trial_results, best_data, best_score = [], None, None
    assess = imagination_steps is not None
    riser_heights = set()
    headings = ((0.0, (1.0, 0.0)), (math.pi / 2, (0.0, 1.0)))
    if video_heading_deg is not None:
        headings = (headings[video_heading_deg // 90],)
    for heading, xy in headings:
        speed = origin.new_tensor(speeds)
        direction = origin.new_tensor(xy).expand(speed.shape[0], -1)
        lateral_axis = origin.new_tensor((-xy[1], xy[0]))
        start = route_limits[0] * direction[0]
        footprint = origin.new_tensor(((0.0, 0.0), (0.17, 0.12), (0.17, -0.12),
                                       (-0.17, 0.12), (-0.17, -0.12)))
        footprint = footprint[:, :1] * direction[0] + footprint[:, 1:] * lateral_axis
        z_offset = float(task.surface_height(origin[:2] + start + footprint).amax() - origin[2]) + 0.02
        pose_range = env.event_manager.get_term_cfg("reset_root").params["pose_range"]
        pose_range.update(x=(float(start[0]),) * 2, y=(float(start[1]),) * 2,
                          z=(z_offset,) * 2, yaw=(heading,) * 2)
        env.seed(seed)
        observations = env.reset()
        initial = adapter.get_state()
        adapter.set_play_commands(route_command(task, initial, direction, origin, speed))
        initial_frame = task.observe(adapter.get_state(), noisy=False)
        observations["history"].copy_(initial_frame[:, None].expand_as(observations["history"]))
        if assess:
            metrics = StairMetrics(env, origin, direction, route_limits, stairs=family in STAIRS)
            riser_heights.update(np.round(np.abs(metrics.edges[:, 2] - metrics.edges[:, 1]), 6).tolist())
        poses, states, histories, targets, executed = [], [], [], [], []
        steps = math.ceil(duration / adapter.step_dt)
        ends = torch.full((len(speeds),), steps, device=adapter.device, dtype=torch.long)
        outcome = torch.zeros_like(ends)
        for step in range(steps + 1):
            current = adapter.get_state()
            adapter.set_play_commands(route_command(task, current, direction, origin, speed))
            current = adapter.get_state()
            frame = task.observe(current, noisy=False)
            observations["observation"].copy_(frame)
            observations["history"][:, -1].copy_(frame)
            poses.append(sim.data.qpos.clone())
            states.append(current.data)
            histories.append(observations["history"].clone())

            tile_xy = poses[-1][:, root:root + 2] - origin[:2]
            progress = (tile_xy * direction).sum(-1) - route_limits[0]
            fell = task.hard_termination(current)
            escaped = (tile_xy.abs() >= tile_xy.new_tensor(adapter.map.size) / 2).any(-1)
            reached = (progress >= route_length) & ~(fell | escaped)
            status = torch.where(fell, 2, torch.where(escaped, 3, reached.long()))
            first_end = (outcome == 0) & (status > 0)
            ends = torch.where(first_end, step, ends)
            outcome = torch.where(first_end, status, outcome)
            if step == steps or bool((outcome > 0).all()):
                break
            action = actor(observations)
            if assess:
                metrics.begin_control()
                with patch.object(sim, "step", metrics.physics_step):
                    observations, _, terminated, truncated, information = env.step(action)
                target = information["final_state"]
                targets.append(target.data)
                executed.append(action)
                metrics.transition(current, target)
                first_reset = (outcome == 0) & (terminated | truncated)
                ends = torch.where(first_reset, step + 1, ends)
                outcome = torch.where(first_reset, 4, outcome)
            else:
                observations, _, _, _, _ = env.step(action)

        poses = torch.stack(poses)
        state = TaskState.from_flat(torch.stack(states), initial.widths)
        history = torch.stack(histories)
        if assess:
            target = TaskState.from_flat(torch.stack(targets), initial.widths)
            actions = torch.stack(executed)
            valid_steps = (ends - (outcome >= 2).long()).clamp_min(0)
            along_start = ((state.physical[..., POSE][..., :2] - origin[:2]) * direction).sum(-1).numpy()
            with torch.random.fork_rng(devices=[]):
                errors, first_step_cuts = open_loop_errors(task, model, state, target, actions, valid_steps)
                rollout_seeds, rollout_cuts = count_imagined_cuts(
                    task, actor, model, state, history, direction, origin, speed, imagination_steps, valid_steps)
        for index, target_speed in enumerate(speeds):
            final = int(ends[index])
            code = int(outcome[index])
            trace = poses[:final + 1, index]
            relative = trace[:, root:root + 2] - origin[:2]
            along = (relative * direction[index]).sum(-1)
            lateral = (relative * lateral_axis).sum(-1).abs()
            ground = task.surface_height(trace[:, root:root + 2])
            stats = {
                "heading_deg": math.degrees(heading), "speed_command_mps": target_speed,
                "outcome": OUTCOMES[code], "reached_goal": code == 1,
                "crossed": code == 1 and family != SLOPES[1], "seconds": final * adapter.step_dt,
                "route_length_m": route_length, "forward_m": float(along[-1] - route_limits[0]),
                "max_forward_m": float(along.max() - route_limits[0]), "max_centerline_error_m": float(lateral.max()),
                "surface_elevation_range_m": float(ground.max() - ground.min()),
            }
            trial_results.append(stats)
            if assess:
                stats.update(metrics.result(index, final, int(valid_steps[index]), along_start, errors,
                                            first_step_cuts, rollout_seeds[index], rollout_cuts[index],
                                            imagination_steps))
                if family in STAIRS:
                    ascents, descents = stats["upward_step_total"], stats["downward_step_total"]
                    stats["crossed"] = (stats["reached_goal"] and ascents + descents > 0
                                        and stats["upward_step_count"] == ascents
                                        and stats["downward_step_count"] == descents)
                stats["full_stair_crossing"] = stats["crossed"]
                stats["route_completed"] = stats["crossed"] if family in STAIRS else stats["reached_goal"]
                continue
            successful = code == 1 and (family not in STAIRS or stats["surface_elevation_range_m"] >= 0.60)
            score = (not successful, stats["max_centerline_error_m"] if successful else -stats["max_forward_m"],
                     stats["seconds"] if successful else stats["max_centerline_error_m"])
            if best_score is None or score < best_score:
                best_score = score
                best_data = (stats, trace.clone(), state.data[:final + 1, index].clone(),
                             history[:final + 1, index].clone(), direction[index].clone(), speed[index].clone())

    tread_depth = float(adapter.map.generator.sub_terrains[family].step_width) if family in STAIRS else None
    title = TITLES[family]
    if tread_depth is not None:
        title = f"{title} | {100 * tread_depth:g} cm tread"
    record = {
        "family": family, "title": title, "level": level, "seed": seed,
        "supplemental_terrain": family in SLOPES,
        "route": stair_route if family in STAIRS else "to_basin" if family == SLOPES[1] else "across_tile",
        "route_limits_m": route_limits, "terrain_geometry": adapter.surface.geometry_hash,
        "tread_depth_m": tread_depth, "trials": trial_results,
    }
    if assess:
        record["riser_heights_m"] = sorted(riser_heights)
        record["summary"] = {
            "route_count": len(trial_results),
            "goals_reached": sum(trial["reached_goal"] for trial in trial_results),
            "full_crossings": sum(trial["crossed"] for trial in trial_results),
            "routes_completed": sum(trial["route_completed"] for trial in trial_results),
            "tops_reached": sum(trial["top_reached_s"] is not None for trial in trial_results),
            "bottoms_reached": sum(trial["bottom_reached_s"] is not None for trial in trial_results),
            "falls": sum(trial["outcome"] == "fall" for trial in trial_results),
            "upward_steps": sum(trial["upward_step_count"] for trial in trial_results),
            "upward_steps_possible": sum(trial["upward_step_total"] for trial in trial_results),
            "downward_steps": sum(trial["downward_step_count"] for trial in trial_results),
            "downward_steps_possible": sum(trial["downward_step_total"] for trial in trial_results),
        }
        return record
    chosen, real, state_data, history, direction, speed = best_data
    state = TaskState.from_flat(state_data, initial.widths)
    predicted, path = forecast(task, actor, model, state, history, real, addresses, direction, origin, speed)
    record.update(selected=chosen, prediction_error=prediction_error(real, predicted, addresses))
    return record, real.cpu().numpy(), predicted.cpu().numpy(), path.cpu().numpy(), root, direction.cpu().numpy()


def draw_forecast(renderer, model, data, option, ghost_pose, path):
    """在真实画面上叠加蓝色模型姿态和 12 步基座轨迹。"""
    scene = renderer.scene
    data.qpos[:] = ghost_pose
    mujoco.mj_kinematics(model, data)
    first = scene.ngeom
    mujoco.mjv_addGeoms(model, data, option, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for index in range(first, scene.ngeom):
        geom = scene.geoms[index]
        geom.matid = -1
        geom.texid = -1
        geom.rgba[:] = (0.10, 0.43, 1.0, 0.54)
        geom.transparent = 1
        geom.emission = 0.42
    line_color = np.array((0.18, 0.60, 1.0, 0.90), dtype=np.float32)
    elevated = path + (0.0, 0.0, 0.10)
    for start, end in zip(elevated[:-1], elevated[1:], strict=True):
        if np.linalg.norm(end - start) < 1e-6 or scene.ngeom >= scene.maxgeom:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), line_color)
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.013, start, end)
        scene.ngeom += 1


def render_clip(sim_model, capture_data, output, width, height, dt):
    """跟随相机离屏渲染，并把 RGB 帧流交给 FFmpeg。"""
    record, real, ghost, path, root, direction = capture_data
    family, chosen = record["family"], record["selected"]
    sim_model.vis.global_.offwidth = width
    sim_model.vis.global_.offheight = height
    sim_model.vis.global_.fovy = 38
    sim_model.vis.quality.shadowsize = 2048
    sim_model.stat.extent = 9
    sim_model.vis.map.zfar = 10
    data, ghost_data = mujoco.MjData(sim_model), mujoco.MjData(sim_model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = (126 if family in STAIRS else 116) + chosen["heading_deg"]
    camera.elevation = -56 if family in SLOPES else -39 if family in STAIRS else -28
    camera.distance = 3.55 if family in STAIRS else 3.1
    option = mujoco.MjvOption()
    option.geomgroup[:] = (1, 1, 1, 0, 0, 0)
    option.sitegroup[:] = 0
    ghost_option = mujoco.MjvOption()
    ghost_option.geomgroup[:] = (0, 0, 1, 0, 0, 0)
    ghost_option.sitegroup[:] = 0
    base = real[:, root:root + 3]
    camera_path = np.apply_along_axis(
        lambda trace: np.convolve(np.pad(trace, (6, 6), mode="edge"), np.ones(13) / 13, mode="valid"),
        0, base)
    count = math.ceil((len(real) - 1) * dt * FPS) + 1
    frames = np.minimum(np.rint(np.arange(count) / (dt * FPS)).astype(int), len(real) - 1)
    font = ImageFont.load_default(size=max(10, width // 65))
    title_font = ImageFont.load_default(size=max(12, width // 46))
    pad = max(8, width // 64)
    hold_frames = FPS // 2
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(FPS),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]

    with mujoco.Renderer(sim_model, height=height, width=width) as renderer, subprocess.Popen(
            args, stdin=subprocess.PIPE) as encoder:
        for index, step in enumerate(frames):
            data.qpos[:] = real[step]
            mujoco.mj_kinematics(sim_model, data)
            camera.lookat[:] = camera_path[step]
            camera.lookat[:2] += 0.32 * direction
            renderer.update_scene(data, camera=camera, scene_option=option)
            draw_forecast(renderer, sim_model, ghost_data, ghost_option, ghost[step], path[step])
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image, "RGBA")
            title = f"Level {record['level']}  /  {record['title']}"
            draw.rectangle((0, 0, width, pad * 2 + title_font.size), fill=(9, 23, 34, 220))
            draw.text((pad, pad), title, font=title_font, fill=(247, 251, 255), anchor="lt")
            legend = f"MuJoCo  |  Blue: world model +{FORECAST_STEPS * dt:.2f} s"
            bottom = height - pad * 2 - font.size
            draw.rectangle((0, bottom, width, height), fill=(9, 23, 34, 225))
            draw.text((pad, bottom + pad), legend, font=font, fill=(146, 201, 255), anchor="lt")
            if width >= 640:
                detail = f"{chosen['speed_command_mps']:.2f} m/s  |  {step * dt:05.2f} s"
                if index == len(frames) - 1:
                    detail += "  |  " + chosen["outcome"].replace("_", " ")
                draw.text((width - pad, bottom + pad), detail, font=font, fill=(247, 251, 255), anchor="rt")
            encoded_frame = image.tobytes()
            encoder.stdin.write(encoded_frame)
        for _ in range(hold_frames):
            encoder.stdin.write(encoded_frame)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg encoding failed: {output}")

    record.update({"video": output.name, "encoded_frames": count + hold_frames})


def merge_clips(directory, records):
    """用 FFmpeg 合并同编码片段并验证章节数。"""
    index = directory / "clips.ffconcat"
    chapters = directory / "chapters.ffmeta"
    output = directory / "go2_grounded_level5.mp4"
    index.write_text("ffconcat version 1.0\n" + "".join(f"file '{item['video']}'\n" for item in records),
                     encoding="utf-8")
    sections, position_ms = [";FFMETADATA1", "title=Go2 Grounded SuperMimic Level 5"], 0
    for item in records:
        duration_ms = round(item["encoded_frames"] * 1000 / FPS)
        item["montage_start_s"] = position_ms / 1000
        sections.extend(("[CHAPTER]", "TIMEBASE=1/1000", f"START={position_ms}",
                         f"END={position_ms + duration_ms}", f"title={item['title']}"))
        position_ms += duration_ms
    chapters.write_text("\n".join(sections) + "\n", encoding="utf-8")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat",
                    "-safe", "0", "-i", str(index), "-f", "ffmetadata", "-i", str(chapters), "-map", "0:v:0",
                    "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart",
                    str(output)], check=True)
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", str(output)], text=True))
    if len(probe["chapters"]) != len(records) or abs(float(probe["format"]["duration"]) - position_ms / 1000) > 0.1:
        raise RuntimeError("The Level 5 montage chapter count or duration is incorrect")
    return output



def requested_terrain_groups(families):
    """原生地图和补充坡道分开构建，避免修改原生粗糙地形布局。"""
    for slopes in (False, True):
        group = tuple(family for family in families if (family in SLOPES) == slopes)
        if group:
            yield slopes, group


def evaluation_seeds(args, source):
    return {
        "capture_seed": args.seed,
        "terrain_seed": source.cfg.terrain.seed if args.terrain_seed is None else args.terrain_seed,
        "environment_startup_seed": source.cfg.env.seed if args.startup_seed is None else args.startup_seed,
    }


def run_evaluation(args, checkpoint, destination, source, dt):
    """每种几何共用真实仿真环境，保存全部尝试和对应模型诊断。"""
    imagination_steps = int(source.checkpoint["config"]["horizon"])
    results = {}
    for supplemental_slopes, families in requested_terrain_groups(args.families):
        with capture_environment(args, source, supplemental_slopes=supplemental_slopes) as (env, actor, model):
            if max(args.levels) >= env.adapter.map.rows:
                raise ValueError("The requested terrain level is missing from the checkpoint map")
            for level in args.levels:
                for family in families:
                    result = capture(env, actor, model, family, seed=args.seed, speeds=tuple(args.speeds),
                                     duration=args.duration, level=level, stair_route=args.stair_route,
                                     imagination_steps=imagination_steps)
                    results[level, family] = result
                    print(f"[INFO] Evaluated Level {level} {family}: {result['summary']}", flush=True)
    report = {
        "checkpoint": str(checkpoint), "training_iteration": source.checkpoint["iteration"],
        "levels": args.levels, "families": args.families, "control_dt_s": dt, "duration_s": args.duration,
        **evaluation_seeds(args, source),
        "stair_height_override_m": args.stair_height, "tread_depth_override_m": args.tread_depth,
        "imagination_steps": imagination_steps, "prediction_horizons_steps": PREDICTION_HORIZONS,
        "multistep_seed_stride": MULTISTEP_STRIDE, "imagination_seed_stride": IMAGINATION_SEED_STRIDE,
        "normal_load_threshold_n": NORMAL_LOAD_THRESHOLD_N, "near_riser_distance_m": NEAR_RISER_M,
        "event_gated_return": source.cfg.experiment.unsupported_event_threshold < 1,
        "unsupported_event_threshold": source.cfg.experiment.unsupported_event_threshold,
        "metric_definitions": {
            "upward_step": "Both rear foot sites at least 2 cm past the riser and at or above the upper tread, with a loaded near-horizontal rear support at upper tread height during that control interval",
            "downward_step": "Both rear foot sites at least 2 cm past the drop and within 6 cm above the lower tread or lower, with loaded rear support at lower tread height or lower during that control interval",
            "full_stair_crossing": "Centerline goal reached and every route step completed in order",
            "sidewall": "Share of native physics substeps with terrain-robot contact above the normal load threshold and abs(world-normal-z) <= 0.5, separated by foot and non-foot geometry",
            "effort_saturation": "Native qfrc_actuator within 0.01 Nm of the MuJoCo directional actuator force limit times joint gear at each physics substep",
            "open_loop": "Start from actual decision state, repeatedly apply the actions submitted to MjLab and query terrain on predicted states. Compare predicted physics to the real pre-reset state at each horizon. Exclude windows that include a fall, terrain exit or reset",
            "foot_contact_timing": "Count foot intervals with a loaded terrain contact in any native substep and record whether CONTACT_FOUND is false at the final forward snapshot",
            "near_riser": "Base projection is close to an upward riser at the seed for model errors and at the ending state for substep measurements",
            "imagination": "Deterministic blind policy and centerline command from predicted state, seeded from actual state and history; fraction of imagined steps triggering the event gate",
        },
        "fields": [results[level, family] for level in args.levels for family in args.families],
    }
    with TemporaryDirectory(prefix=".stair-eval-", dir=destination) as staging:
        evaluation = Path(staging) / "evaluation.json"
        evaluation.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        evaluation.replace(destination / evaluation.name)
    print(f"[INFO] Saved evaluation to {destination}", flush=True)


def record_video(args, checkpoint, destination, source, dt):
    """录制各地形的代表路线和真实逐帧预测叠加。"""
    with TemporaryDirectory(prefix=".record-level5-", dir=destination) as staging:
        directory = Path(staging)
        results = {}
        for supplemental_slopes, families in requested_terrain_groups(args.families):
            with capture_environment(args, source, supplemental_slopes=supplemental_slopes) as (env, actor, model):
                if LEVEL >= env.adapter.map.rows:
                    raise ValueError("The checkpoint terrain map has no Level 5")
                for family in families:
                    captured = capture(env, actor, model, family, seed=args.seed,
                                       speeds=tuple(args.speeds), duration=args.duration, stair_route=args.stair_route,
                                       video_heading_deg=args.video_heading_deg)
                    record = captured[0]
                    render_clip(env.sim.mj_model, captured, directory / f"level5_{family}.mp4",
                                args.width, args.height, dt)
                    results[family] = record
                    print(f"[INFO] Recorded {family}: {record['selected']['outcome']}", flush=True)
        records = [results[family] for family in args.families]
        video = merge_clips(directory, records)
        report = {
            "checkpoint": str(checkpoint), "training_iteration": source.checkpoint["iteration"],
            "video": video.name, "control_dt_s": dt, "prediction_steps": FORECAST_STEPS,
            "prediction_horizon_s": dt * FORECAST_STEPS,
            "prediction_seed": "current MuJoCo state and current blind actor history",
            "commands": "centerline speed and yaw feedback from each rollout's own state",
            "video_heading_deg": args.video_heading_deg,
            "selection": ("fixed heading and speed" if args.video_heading_deg is not None and len(args.speeds) == 1
                          else "successful trial with smallest centerline error, otherwise greatest progress"),
            **evaluation_seeds(args, source), "fields": records,
        }
        evaluation = directory / "evaluation.json"
        evaluation.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in (*(item["video"] for item in records), video.name, evaluation.name):
            (directory / name).replace(destination / name)
    print(f"[INFO] Saved video and evaluation to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Go2 terrain traversal or record true 12-step world model predictions.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--families", nargs="+", choices=FAMILIES)
    parser.add_argument("--evaluate-only", action="store_true", help="Save all trials and model diagnostics without rendering")
    parser.add_argument("--levels", nargs="+", type=int)
    parser.add_argument("--speeds", nargs="+", type=float, default=(0.50, 0.65, 0.80, 0.95))
    parser.add_argument("--duration", type=float, default=19.8)
    parser.add_argument("--seed", type=int, default=33, help="Reset and rollout random seed")
    parser.add_argument("--startup-seed", type=int, help="Override the environment startup randomization seed")
    parser.add_argument("--terrain-seed", type=int, help="Override the map generator seed")
    parser.add_argument("--stair-height", type=float, help="Override the staircase riser height in meters")
    parser.add_argument("--tread-depth", type=float, help="Override the staircase tread depth in meters")
    parser.add_argument("--stair-route", choices=("across", "down"), default="across")
    parser.add_argument("--video-heading-deg", type=int, choices=(0, 90),
                        help="Record a fixed heading for the demonstration")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    if args.families is None:
        args.families = STAIRS if args.evaluate_only else FAMILIES
    if len(set(args.families)) != len(args.families):
        parser.error("Terrain families must be distinct")
    if args.evaluate_only:
        if args.video_heading_deg is not None:
            parser.error("--video-heading-deg requires video recording")
        if args.levels is None:
            args.levels = [LEVEL]
        if len(set(args.levels)) != len(args.levels) or min(args.levels) < 0:
            parser.error("Evaluation levels must be distinct and non-negative")
        if torch.device(args.device).type != "cpu":
            parser.error("Physics substep diagnostics require CPU evaluation")
    elif args.levels is not None:
        parser.error("--levels requires --evaluate-only")
    values = (args.duration, *args.speeds, *(value for value in (args.stair_height, args.tread_depth) if value is not None))
    if any(not math.isfinite(value) or value <= 0 for value in values):
        parser.error("Duration, speed commands, stair height and tread depth must be finite and positive")
    if not args.evaluate_only and (args.width < 320 or args.height < 176 or args.width % 2 or args.height % 2):
        parser.error("Video requires even dimensions of at least 320 x 176")
    for seed in (args.seed, args.startup_seed, args.terrain_seed):
        if seed is not None and seed < 0:
            parser.error("Seeds must be non-negative")
    torch.set_num_threads(2)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    destination = args.output_dir.expanduser().resolve()
    source = load_playback_source(checkpoint)
    if not source.cfg.experiment.grounded_world_model or source.cfg.terrain.mode != "rough":
        raise ValueError("This tool requires a grounded rough-terrain checkpoint")
    dt = float(source.cfg.sim.timestep * source.cfg.control.decimation)
    if not args.evaluate_only and not math.isclose(dt * FORECAST_STEPS, 0.24, abs_tol=1e-8):
        raise ValueError("The checkpoint control period must support a 0.24 s prediction in 12 steps")
    destination.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        run_evaluation(args, checkpoint, destination, source, dt)
    else:
        record_video(args, checkpoint, destination, source, dt)


if __name__ == "__main__":
    main()
