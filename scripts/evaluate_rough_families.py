# Copyright (c) 2026-2027 zh
"""
内容：在固定粗糙地形族与等级上评估Go2盲策略的速度跟踪、跌倒和动作幅度。

用法：
    python scripts/evaluate_rough_families.py <checkpoint> --device cuda:0 --output-json result.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import make_actor
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.playback import SuperMimicPlayEnv
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter


@torch.no_grad()
def evaluate(checkpoint_path, *, device, num_envs, seconds, terrain_level, seed):
    source = load_playback_source("Unitree-Go2-SuperMimic-Rough", checkpoint_path)
    cfg = source.cfg
    if not 0 <= terrain_level < cfg.terrain.core_rows:
        raise ValueError(f"Terrain level must be within [0, {cfg.terrain.core_rows - 1}]")
    cfg.env.num_envs = num_envs
    cfg.experiment.grounded_world_model = False
    cfg.env.seed = seed
    cfg.terrain.seed = seed
    adapter = Go2TransitionAdapter(cfg, device=device, play=True)
    try:
        checkpoint = source.checkpoint
        spec = AlgorithmSpec(**checkpoint["spec"])
        algorithm = SuperMimicConfig(**checkpoint["config"])
        actor = make_actor(spec, algorithm, adapter.task.observation_term_dims).to(adapter.device)
        actor.load_state_dict(checkpoint["actor"], strict=True)
        actor.eval().requires_grad_(False)

        env = SuperMimicPlayEnv(adapter)
        ids = torch.arange(num_envs, device=adapter.device)
        command = torch.tensor((0.5, 0.0, 0.0), device=adapter.device).expand(num_envs, -1).clone()
        count = math.ceil(seconds / adapter.step_dt)
        results = []
        terrain = adapter.raw_env.scene.terrain
        for family, family_name in enumerate(adapter.map.family_names):
            if family_name == "flat":
                continue
            adapter.terrain_curriculum.family_ids.fill_(family)
            adapter.terrain_curriculum.levels.fill_(terrain_level)
            terrain.env_origins[ids] = adapter.terrain_curriculum.origins(ids)
            terrain.terrain_levels[ids] = terrain_level + adapter.map.row_offset
            terrain.terrain_types[ids] = family + adapter.map.rings
            adapter.set_play_commands(command)
            torch.manual_seed(seed + family)
            observations = env.reset()
            start = adapter.get_state()
            initial_position = adapter.task.world_position(start)
            initial_ground = adapter.task.surface_height(initial_position[:, :2])
            direction = torch.stack((adapter.task.yaw(start).cos(), adapter.task.yaw(start).sin()), -1)
            forward = torch.zeros(num_envs, device=adapter.device)
            max_elevation_change = torch.zeros_like(forward)
            velocity_error = torch.zeros(num_envs, device=adapter.device, dtype=torch.float64)
            action_error = torch.zeros_like(velocity_error)
            failure_count = torch.zeros(num_envs, device=adapter.device, dtype=torch.long)
            for _ in range(count):
                actions = actor(observations["history"])
                observations, _, terminated, _, info = env.step(actions)
                final = info["final_state"]
                measured = adapter.task.tracking_velocity(final)
                position = adapter.task.world_position(final)
                ahead = ((position[:, :2] - initial_position[:, :2]) * direction).sum(-1)
                ground = adapter.task.surface_height(position[:, :2])
                first_episode = failure_count == 0
                forward = torch.where(first_episode, ahead, forward)
                max_elevation_change = torch.where(
                    first_episode, torch.maximum(max_elevation_change, (ground - initial_ground).abs()),
                    max_elevation_change)
                velocity_error += (measured[:, :2] - command[:, :2]).double().square().sum(-1)
                action_error += actions.double().square().mean(-1)
                failure_count += terminated.long()
            result = {
                "terrain_family": family_name,
                "terrain_level": terrain_level,
                "num_envs": num_envs,
                "seconds": count * adapter.step_dt,
                "command_vx_mps": 0.5,
                "linear_velocity_rmse_mps": float((velocity_error.mean() / count).sqrt()),
                "environments_with_failure_fraction": float((failure_count > 0).double().mean()),
                "failure_events": int(failure_count.sum()),
                "first_episode_forward_m": float(forward.mean()),
                "elevation_change_over_4cm_fraction": float((max_elevation_change >= 0.04).float().mean()),
                "stair_progress_fraction": float(((failure_count == 0) & (max_elevation_change >= 0.04)
                                                  & (forward >= 0.25 * count * adapter.step_dt)).float().mean()),
                "action_rms": float((action_error.mean() / count).sqrt()),
            }
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        return {
            "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
            "seed": seed,
            "num_envs_per_family": num_envs,
            "seconds": count * adapter.step_dt,
            "command_frame": cfg.reward.tracking_linear_frame,
            "geometry_hash": adapter.surface.geometry_hash,
            "command_xy_yaw": [0.5, 0.0, 0.0],
            "terrain_level": terrain_level,
            "results": results,
        }
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate one Go2 policy on each rough-terrain family.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs-per-family", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--terrain-level", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.num_envs_per_family < 1 or args.seconds <= 0:
        raise ValueError("Evaluation environment count and duration must be positive")
    result = evaluate(args.checkpoint, device=args.device, num_envs=args.num_envs_per_family,
                      seconds=args.seconds, terrain_level=args.terrain_level, seed=args.seed)
    payload = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    if args.output_json is None:
        print(payload, flush=True)
    else:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload, encoding="utf-8")
        print(f"[INFO] Saved evaluation results: {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
