# Copyright (c) 2026-2027 zh
"""
内容：
    使用真实 MjLab 台阶和小批次运行 Grounded SuperMimic 的训练回归测试。
用法：
    python tests/run_go2_grounded_smoke.py --device cuda:0
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from agents.supermimic.logging import TrainingLogger
from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.training import launch_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs" / "grounded_smoke")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--likelihood-ratio-coef", type=float, default=0.0)
    parser.add_argument("--imagination-action-noise", type=float, default=0.0)
    args = parser.parse_args()
    cuda = torch.device(args.device).type == "cuda"
    compiled = cuda and not args.eager
    with TemporaryDirectory() as temp:
        path = Path(temp) / "task.json"
        config = {
            "experiment": {"grounded_world_model": True},
            "algo": {
                "replay_capacity": 16, "collect_steps": 2.5,
                "wm_hidden": [64, 64], "wm_window": 2, "wm_batch": 16, "wm_updates": 1,
                "imag_batch": 16, "horizon": 3, "critic_epochs": 1, "critic_minibatches": 1,
                "archive_size": 128, "wm_rewarmup_iterations": 0, "critic_warmup_iterations": 0,
                "actor_ramp_iterations": 1, "compile_imagination": compiled,
                "likelihood_ratio_coef": args.likelihood_ratio_coef,
                "imagination_action_noise": args.imagination_action_noise,
            },
            "terrain": {"max_init_level": 5},
        }
        path.write_text(json.dumps(config))
        defaults = SuperMimicTrainConfig(device=args.device, num_envs=20, max_iterations=8, save_interval=8,
                                         task_config=path, log_root=str(args.log_root), run_name="smoke")
        settings = replace(defaults, cuda_graph=compiled, wm_compile=compiled,
                           wm_bf16=cuda, actor_bf16=cuda, critic_bf16=cuda, fused_adam=cuda)
        logs = []
        record = TrainingLogger.record

        def capture_metrics(logger, metrics, **kwargs):
            logs.append(metrics)
            record(logger, metrics, **kwargs)

        with patch.object(TrainingLogger, "record", capture_metrics):
            result = launch_training("Unitree-Go2-SuperMimic-Rough", settings)
    checkpoint = torch.load(result / "model_8.pt", map_location="cpu", weights_only=True)
    assert checkpoint["spec"]["history_length"] == 5 and checkpoint["spec"]["observation_dim"] == 47
    assert all(torch.isfinite(parameter).all() for parameter in checkpoint["world_model"].values())
    for counter in ("model_updates", "actor_updates", "critic_updates"):
        assert checkpoint["learner"][counter] > 0, counter
    if compiled:
        assert logs[-1]["cuda_graph/actor_replays"] > 0
    if args.likelihood_ratio_coef > 0:
        last = logs[-1]
        assert -12 < last["likelihood_ratio_log_probability"] < -2
        assert last["likelihood_ratio_advantage_std"] > 0
        assert torch.isfinite(torch.tensor(last["likelihood_ratio_loss"]))
    print(f"[PASS] Grounded Go2 MuJoCo, world model, actor and critic: {result}")


if __name__ == "__main__":
    main()
