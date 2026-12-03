# Copyright (c) 2026-2027 zh
"""
内容：以现有Go2粗糙地形策略热启动并训练grounded SuperMimic。

用法：
    PYTHONPATH=. python tests/test_grounded_training.py --device cuda:0 --iterations 3200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.training import launch_training


BASELINE = Path(
    "/home/a/文档/supermimic-go2/quadruped_lab-main/logs/supermimic/go2_supermimic/"
    "2026-11-24_18-06-48_528201_rough-baseline-s0-20k/model_20000.pt"
)
TASK = "Unitree-Go2-SuperMimic-Rough"


def main():
    parser = argparse.ArgumentParser(description="Train the grounded Go2 SuperMimic model.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=3200)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--save-interval", type=int, default=800)
    parser.add_argument("--task-config", type=Path, default=Path("docs/work/grounded_warmstart_config.json"))
    parser.add_argument("--reuse-world-model", type=Path)
    parser.add_argument("--run-name", default="grounded-corrected-s0")
    parser.add_argument("--checkpoint", type=Path, default=BASELINE)
    args = parser.parse_args()
    resume = args.checkpoint
    if args.reuse_world_model is not None:
        actor_source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model_source = torch.load(args.reuse_world_model, map_location="cpu", weights_only=False)
        model_source["actor"] = actor_source["actor"]
        model_source["learner"].pop("actor")
        reuse_directory = Path("logs/evaluations") / (args.run_name + "_init")
        reuse_directory.mkdir(parents=True, exist_ok=False)
        resume = reuse_directory / "baseline_actor.pt"
        torch.save(model_source, resume)
    run = SuperMimicTrainConfig(
        device=args.device,
        max_iterations=args.iterations,
        num_envs=args.num_envs,
        save_interval=args.save_interval,
        log_interval=100,
        imag_microbatch=512,
        task_config=args.task_config,
        resume=resume,
        continue_run=False,
        grounded_world_model=True,
        run_name=args.run_name,
    )
    destination = launch_training(TASK, run)
    print(f"Grounded Go2 training completed: {destination}", flush=True)


if __name__ == "__main__":
    main()
