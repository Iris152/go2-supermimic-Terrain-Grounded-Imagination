# Copyright (c) 2026-2027 zh
"""
内容：
    从指定 Go2 checkpoint 续训固定预算，作为原算法／TGI 分数梯度集成验证。

用法：
    python tests/run_go2_score_function_training.py --checkpoint logs/.../model_15000.pt \
        --target-iteration 21000 --run-name baseline-1207
    增强组再传入 --likelihood-ratio-coef 0.1 --imagination-action-noise 0.2。
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.training import launch_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target-iteration", type=int, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--likelihood-ratio-coef", type=float)
    parser.add_argument("--imagination-action-noise", type=float)
    parser.add_argument("--task-config", type=Path)
    parser.add_argument("--minimum-runtime-seconds", type=float, default=600.0)
    args = parser.parse_args()

    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    settings = SuperMimicTrainConfig(
        device=args.device,
        seed=0,
        max_iterations=args.target_iteration,
        save_interval=1000,
        log_interval=100,
        log_root=str(args.log_root),
        experiment_name="stair-climb-1209",
        run_name=args.run_name,
        resume=args.checkpoint,
        continue_run=True,
        detailed_timing=True,
        timing_interval=100,
        task_config=args.task_config,
        likelihood_ratio_coef=args.likelihood_ratio_coef,
        imagination_action_noise=args.imagination_action_noise,
    )
    started = time.monotonic()
    log_dir = launch_training("Unitree-Go2-SuperMimic-Rough", settings)
    elapsed = time.monotonic() - started
    summary = json.loads((log_dir / "timing_summary.json").read_text(encoding="utf-8"))
    final = torch.load(log_dir / f"model_{args.target_iteration}.pt", map_location="cpu", weights_only=False)
    steps = args.target_iteration - initial["iteration"]
    algo = final["config"]
    assert summary["run"]["success"]
    assert summary["run"]["start_iteration"] == initial["iteration"]
    assert summary["run"]["final_iteration"] == args.target_iteration
    assert summary["run"]["new_training_real_steps"] == (
        math.floor(steps * algo["collect_steps"]) * summary["run"]["num_envs"])
    steady_seconds = summary["iterations"]["groups"]["training/steady"]["wall"]["total_seconds"]
    assert steady_seconds >= args.minimum_runtime_seconds, f"Steady training ran for only {steady_seconds:.1f} seconds"
    expected = {"actor_updates": steps, "model_updates": steps * algo["wm_updates"],
                "critic_updates": steps * algo["critic_epochs"] * algo["critic_minibatches"]}
    for counter, delta in expected.items():
        assert final["learner"][counter] - initial["learner"][counter] == delta, counter
    assert final["learner"]["nonfinite_steps"] == 0
    print(f"[PASS] {args.run_name}: {steps} new iterations, {steady_seconds:.1f}s steady, "
          f"{elapsed:.1f}s wall at {log_dir}")


if __name__ == "__main__":
    main()
