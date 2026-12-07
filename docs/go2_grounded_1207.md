# Go2 SuperMimic 1207 地形条件训练

`baseline-1207` 保存 1207 原始代码，`terrain-grounded-1207` 保存本次实现。默认配置仍可用于基线复现；`configs/go2_grounded_1207.json` 开启本次实验。Actor 的部署输入是最近 5 帧，每帧 47 维，包含原有本体、上一动作、速度指令和步态相位。增加的地形与反力数据只由训练世界模型和 Critic 使用。

## 从仿真到想象

1. MjLab 和 MuJoCo 收集真实转移、接触标签和世界系反力，按 4 个足端、4 个小腿、4 个大腿和髋、1 个机身和头部分组。接触传感器使用主对象施力方向，训练标签采用地面对机器人的反力。模型和 Critic 的状态输入把上一时刻反力转到航向系。真实步进、奖励和课程继续使用 1207 的实现。
2. 世界模型输入原有 77 点机身高度扫描。可微 FK 从当前位姿和关节角计算足端、碰撞代表球、铰链轴与原点。每足再查询一个 3×3 局部高度网格，中心量为足底离地高度。最近竖直地形柱面的有符号间隙和法向共为 13 组提供几何条件。栅格来自 MuJoCo 场景，柱面间距约 4 cm。最近柱和代表球的选择固定在当前分段，距离在分段内对查询位置可导，法向作为固定几何条件。该近似能提供楼梯立面的侧向法向，分辨率和查询邻域会限制细小或深度穿透接触的精度。
3. 预测头使用间隙 sigmoid 和学习的接触概率门控法向软正载荷，再将切向力限制在 `||F_t|| ≤ μ F_n` 内。默认门控距离 4 cm、柔度 1 cm、有效摩擦系数 0.8。对各组累加世界系反力和力矩，关节项由转轴与接触点力矩的投影给出。把基座项转到起点机身系并与关节力矩组成 18 维 `JᵀF`。学习的 36×18 响应矩阵把经尺度归一化的广义力加到 BlinkMimic 的归一化残差，再用原 1207 动力学积分推进。
4. 世界模型用回放窗口逐步预测。训练用每一步的预测位姿查询机身扫描、足端扫描和碰撞几何，记录的动作和外生命令来自回放。想象 rollout 用同一模型和状态积分，动作由盲策略根据历史产生。落足触发分数为相邻状态软接触量 `c_next * (1 - c_prev)` 乘以落足区域的不稳定支撑分数。超过默认阈值 0.3 时，Actor 回报保留该步奖励和下一状态的 Critic bootstrap，截断该事件后的模型回报。Critic 仍用原 lambda-return 监督。
5. 消融可在 `experiment` 段分别设置 `grounded_foot_scan`、`grounded_geometry_features`、`grounded_contact_forces` 和 `grounded_dynamic_query`。将 `unsupported_event_threshold` 设置为 1 可关闭事件截断。消融中的记录位姿重查开关控制监督的网络特征，结构化力仍依据正在积分的预测状态计算作用点与 Jacobian。

相应上游位置为 Terrain-Grounded Imagination 的 `tgi_anymal/src/tgi_anymal/{mdp,world_model,training}`。Go2 的 MJCF、接触分组、状态、控制及积分接在本项目自己的 1207 训练器上。[Terrain-Grounded Imagination](https://github.com/leggedrobotics/terrain-grounded-imagination)

## 复现实验

从仓库根目录执行。需要项目 Python 环境中的 CUDA 版 PyTorch、MjLab 以及 FFmpeg 和 FFprobe。正式配置使用种子 0、2,048 并行环境、512 条世界模型窗口和 512 个想象起点，运行 15,000 轮。正式运行从随机初始化开始，使用 1207 的 Inductor、CUDA Graph 和 BF16 模式。每 1,000 轮保存检查点，最终检查点由训练器写出。

```bash
PYTHONPATH=. python tests/test_grounded_geometry.py
python tests/run_go2_grounded_smoke.py --device cuda:0
python scripts/train.py Unitree-Go2-SuperMimic-Rough --device cuda:0 \
  --task-config configs/go2_grounded_1207.json --run-name grounded1207-s0-15k
```

定位本次训练日志打印的运行目录，把它填入以下命令。

```bash
RUN_DIR="/实际训练运行目录"
MUJOCO_GL=egl python tools/record_grounded_level5.py \
  --checkpoint "$RUN_DIR/model_15000.pt" --output-dir "$RUN_DIR/level5_world_model"
```

录像每帧的蓝色虚影用该帧实际 MuJoCo 状态和 Blind Actor 历史初始化。世界模型和 Actor 自回归 12 个 20 ms 控制步。蓝线是这 12 步的预测基座位置，蓝色虚影是第 12 步预测的机器人位姿。真实未来帧用于计算预测末点误差。楼梯使用 25 cm 踏面和中心线起步，斜坡上下作为补充评测。录像会从同一场景的几档速度命令中选出演示，`evaluation.json` 记录全部尝试及选中速度。各片段用于展示完成度、失败和预测误差。

## 验证记录

- 几何单测覆盖楼梯侧壁距离与梯度、足端 Jacobian 有限差分、间隙门控与摩擦锥、事件回报梯度和 MuJoCo 反力符号。
- CUDA 编译冒烟运行完成 8 轮，检查了世界模型、Actor 和 Critic 均执行更新，模型参数均为有限值。
- CPU 录制冒烟验证了六段 Level 5 视频、逐帧预测、章节合并和评估 JSON。此检查使用 8 轮冒烟权重。正式评估由 15,000 轮权重单独生成，同一运行目录保存检查点、视频和评估 JSON。

## 15,000 轮正式结果

2026 年 12 月 7 日，种子 0 的训练完成 15,000 轮，累计 76,820,480 个真实环境步。世界模型、Actor、Critic 分别更新 75,000、15,000、300,000 次，非有限更新计数为 0。

运行目录是 `logs/supermimic/go2_supermimic/2026-12-07_17-10-01_861014_grounded1207-s0-15k/`。`model_15000.pt` 保存最终权重，`level5_world_model/go2_grounded_level5.mp4` 是 89.2 秒的六章视频，`level5_world_model/evaluation.json` 保存完整评估。

| 场景 | 选中示范结果 | 完整穿越 |
| --- | --- | --- |
| 平地 | 到达路线终点 | 是 |
| 随机方格 | 到达路线终点 | 是 |
| 补充正置斜坡 | 达到时间上限 | 否 |
| 补充倒置斜坡 | 到达路线终点 | 否 |
| 25 cm 正置楼梯 | 到达路线终点 | 是 |
| 25 cm 倒置楼梯 | 到达路线终点 | 是 |

示范在固定种子下从多档速度指令和入场方向中选取。评估 JSON 包含全部尝试、穿越标志和与真实未来时刻对齐的预测误差。补充倒置斜坡的路线终点设在坡底。当前只有单种子训练和演示，缺少同协议基线数据，无法量化相对旧策略的增益。
