# Copyright (c) 2026-2027 zh
"""
内容：
    独立导出 Go2 检查点的 TorchScript、ONNX 和部署元数据。

用法：
    python scripts/export.py /path/model_5000.pt /path/export
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import configure_dependency_warnings

configure_dependency_warnings()

from src.tasks.locomotion.go2_supermimic.rl.deployment import export_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = export_checkpoint(args.checkpoint, args.output)
    print(f"[INFO] Exported deployment artifacts: {result}", flush=True)


if __name__ == "__main__":
    main()
