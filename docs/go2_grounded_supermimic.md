# Go2 Grounded SuperMimic

## 方法

训练仍在原项目的 MjLab/MuJoCo Go2 环境采集真实转移。Blind Actor 使用原有的 5 帧、每帧 47 维历史输入，12 维动作仍进入原关节位置控制器。训练保留既有速度命令、奖励、课程和回放协议。足端与障碍物的几何进入 World Model 和 Critic。

- **足端扫描。** 在原有 11×7 Base Height Scan 之外，从 Go2 MJCF 与当前广义状态做正运动学，恢复四足球心。每只脚围绕其世界 XY 投影，沿机身航向系查询间隔 4 cm 的 3×3 网格。周边八个值是相对中心地面高度，第九个值是足球底到中心地面的竖直离地量。
- **三维场。** 用原 2 cm 高度栅格建立约 4 cm 间隔的列式几何，并在查询点近邻内选择最近列。离散选择及世界系法向停止梯度，选中列的间隙对查询坐标可微。足球与腿/机身碰撞代表球使用同一场，表面间隙等于球心场距离减球半径。各组保留间隙最小的球。提供 13 组距离和航向系法向，其中包括四足、四小腿、四髋/大腿和机身/头部。距离场是局部列近似，能在竖直侧壁外返回水平法向。球心深度穿入高柱时，内侧间隙沿柱顶计算，法向可能切换至竖直方向。胶囊按轴采样，盒体用代表球近似，力臂采用最近代表球的切点。
- **接触力。** 每组预测五个参数，分别控制载荷概率、正向力幅值和航向系三维切向候选。间隙 `φ` 将载荷概率乘以 `sigmoid((0.04 - φ) / 0.01)`。正向力沿地形外法向，切向候选投影到切平面，其范数上界为 `μ F_n`。本轮使用固定有效摩擦系数 `μ=0.8`，MuJoCo 的真实足部滑动摩擦仍按原配置随机化。MuJoCo net-force 标签转换为地形对机器人的世界系反作用力，并按组汇总。力监督使用 100 N 标度，以免稀有非足端接触的近零方差放大误差。
- **状态积分。** 根部合力、关于根部原点的合矩先进入旧机体系。每个接触点对祖先关节的力矩为 `a_j · ((x - o_j) × F)`，其中 `a_j` 与 `o_j` 为世界系关节轴及原点。将 `JᵀF` 的 18 维广义力按 500 N、100 N·m、50 N·m 标度归一化，乘以学习的 36×18 有效映射，与自由运动残差相加。原残差积分器继续更新根部、姿态和关节，并以 FK 重算身体特征。有效映射作用在归一化状态残差中，覆盖控制周期内的位置及速度影响。
- **事件门控。** 取足迹高度不一致比例与平滑支撑场不足度的较大值，乘以软落足概率 `c[t+1] × (1-c[t])`。最大脚分数超过 0.3 时，Actor 回报该步用 `r[t] + γ (1-d[t]) V(s[t+1])`，保留本步奖励及接续状态价值导数，舍弃后续想象奖励的模型梯度。Critic 仍使用完整想象的停止梯度 λ-return 训练。训练日志中记录 `imagination/gradient_cut_share`。
- **自回归监督。** 每个窗口从真实状态起步，逐步回喂模型预测的物理状态，沿用回放的动作、命令、任务记忆和环境随机化上下文。每步均从预测物理状态重查 Base Height Scan、足端扫描及接触几何，与 Actor imagination 使用同一查询方式。

依据为 SuperMimic 论文第 3.2–3.3 节，以及 TGI ANYmal 的 `mdp/{kinematics,heightmap,field,terrain}.py`、`world_model/networks.py` 中的 `ImpulseWorldModel` 和 `training/trainer.py` 的策略回报递推。Go2 的宽度、传感器语义、残差坐标及训练任务均以本仓库实现为准。 [SuperMimic 论文](https://arxiv.org/abs/2610.28480) · [TGI ANYmal 实现](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/main/tgi_anymal)

## 训练和消融

从项目根目录运行。实验环境使用同级 `quadruped_lab-main/.venv/bin/python`，也可以使用本项目按安装说明创建的 Python 环境。检查点旁须有完整的 `task_config.json`。跨世界模型布局时，使用热启动 `--resume`，新 Critic 与 World Model 先预热再更新 Actor。

```bash
baseline="../quadruped_lab-main/logs/supermimic/go2_supermimic/2026-11-24_18-06-48_528201_rough-baseline-s0-20k/model_20000.pt"
python scripts/train.py Unitree-Go2-SuperMimic-Rough \
  --device cuda:0 --num-envs 2048 --max-iterations 3200 --save-interval 800 \
  --log-interval 100 --imag-microbatch 512 --grounded-world-model True \
  --task-config docs/work/grounded_warmstart_config.json --resume "$baseline" \
  --run-name grounded-corrected-s0
```

| 要检验的组件 | `experiment` 配置 |
| --- | --- |
| 原始 baseline | `grounded_world_model=false`（默认） |
| 足端局部扫描输入 | `grounded_foot_scan=false`，将扫描输入置零，保留事件检测 |
| 3D 距离、法向输入通道 | `grounded_geometry_features=false`，将输入通道置零，力头仍使用几何 |
| 显式接触力进入动力学 | `grounded_contact_forces=false`，使用直接残差网络拟合同一增广状态 |
| 自回归状态查询 | `grounded_dynamic_query=false`，监督时网络输入按记录位姿查询，结构化力头仍使用预测状态的力臂与法向 |
| Event-Gated Return | `unsupported_event_threshold=1.0` |

## 评估协议

`scripts/evaluate_rough_families.py` 在同一 MuJoCo 地图、同一随机种子和同一地形族下运行各 checkpoint 的盲 Actor。以 0.5 m/s 前进命令、8 秒、难度 5、每族 16 环境执行。地形族使用独立种子初始化，评估输入不启用训练专用传感器。台阶进展指首次回合无跌倒、沿初始航向前进至少 2 m，且经过的机身下方地面相对起点有至少 4 cm 的高度变化。

```bash
python scripts/evaluate_rough_families.py "$baseline" \
  --device cuda:0 --terrain-level 5 --num-envs-per-family 16 --seconds 8 \
  --seed 0 --output-json logs/evaluations/baseline_seed0.json
```

## 训练与结果

第一轮有效实验用 RTX 4080 SUPER、2,048 环境、环境种子 0 和训练地图种子 123。Actor 从用户提供的 20k 策略热启动，世界模型预热 320 轮，Critic 先训练 120 轮再放开 Actor。3,200 轮共采集 16,384,000 条训练转移，另有 20,480 条预填转移。训练循环的墙钟耗时 15 分 14 秒，包含首次编译和 CUDA Graph 捕获。

| 评估地图种子 0 | 全地形速度 RMSE（m/s） | 楼梯速度 RMSE（m/s） | 楼梯台阶进展率 | 跌倒事件 |
| --- | ---: | ---: | ---: | ---: |
| 用户提供的 20k 基线 | 0.243 | 0.256 | 73.4% | 0 |
| Grounded 第 800 轮 | 0.276 | 0.290 | 60.2% | 0 |
| Grounded 第 1,600 轮 | 0.280 | 0.297 | 57.8% | 0 |
| Grounded 第 2,400 轮 | 0.269 | 0.288 | 59.4% | 0 |
| Grounded 第 3,200 轮 | 0.256 | 0.274 | 57.8% | 0 |

RMSE 是各地形族 RMSE 的宏平均。楼梯只汇总四种上楼和四种下楼地形，全地形还包括随机方块。每一行共 144 个仿真环境，楼梯组占 128 个。第一轮得到可导出的策略及世界模型，台阶进展退步集中在下楼梯。较早的一次 20k 试跑因发现力标签符号相反而中断，其数据从本表剔除。

第二轮从基线重新装入 Actor 权重与输入统计，同时继承第 3,200 轮的 World Model 与 Critic。使用新的 Actor 优化器并冻结输入归一化。训练关闭表现驱动的升降级，覆盖难度 0–5，并把前进命令采样概率从 5% 提到 30%。前 450 轮重新拟合世界模型，随后放开 Actor 并对其学习率升坡 400 轮。Actor 全幅学习率为约 `6e-6`。实验起点和完整配置保存在 `logs/evaluations/grounded_refit_init/` 与 `docs/work/grounded_refit_config.json`。

第二轮实际完成 4,800 轮，采集 24,576,000 条真实训练转移，另有 20,480 条预填转移。训练循环耗时 19 分 7 秒，包含首次编译和 CUDA Graph 捕获。可以使用同一测试入口从第一轮检查点重现第二轮。

```bash
first_run="logs/supermimic/go2_supermimic/2026-12-01_16-46-38_720577_grounded-corrected-s0"
PYTHONPATH=. python tests/test_grounded_training.py --checkpoint "$baseline" \
  --reuse-world-model "$first_run/model_3200.pt" \
  --task-config docs/work/grounded_refit_config.json \
  --iterations 4800 --save-interval 1200 --run-name grounded-refit-repeat
```

| 评估地图种子 0 | 全地形速度 RMSE（m/s） | 楼梯速度 RMSE（m/s） | 楼梯台阶进展率 | 跌倒事件 |
| --- | ---: | ---: | ---: | ---: |
| Grounded 第二轮第 1,200 轮 | 0.235 | 0.253 | 75.8% | 0 |
| Grounded 第二轮第 2,400 轮 | 0.229 | 0.246 | 75.0% | 0 |
| Grounded 第二轮第 3,600 轮 | 0.229 | 0.247 | 75.0% | 0 |
| Grounded 第二轮第 4,800 轮 | 0.231 | 0.247 | 71.1% | 0 |

按楼梯速度 RMSE 最低、台阶进展与跌倒均较基线无退步的条件，在种子 0 上选择第二轮的第 2,400 轮检查点。

| 评估地图种子 | 全地形 RMSE 基线 → 改进（m/s） | 楼梯 RMSE 基线 → 改进（m/s） | 楼梯台阶进展率基线 → 改进 | 跌倒事件基线 → 改进 |
| --- | ---: | ---: | ---: | ---: |
| 0（用于选检查点） | 0.243 → 0.229 | 0.256 → 0.246 | 73.4% → 75.0% | 0 → 0 |
| 1（留出） | 0.247 → 0.235 | 0.259 → 0.252 | 72.7% → 72.7% | 0 → 0 |
| 2（留出） | 0.248 → 0.239 | 0.257 → 0.248 | 66.4% → 70.3% | 0 → 0 |
| 留出种子宏平均 | 0.248 → 0.237 | 0.258 → 0.250 | 69.5% → 71.5% | 0 → 0 |

留出地图上，上楼梯速度 RMSE 从 0.158 降至 0.141 m/s。下楼梯速度 RMSE 从 0.358 变为 0.359 m/s，台阶进展率从 39.1% 升至 43.0%。每个策略在两张留出地图共跑了 288 个环境，覆盖 256 个楼梯环境。台阶进展率是位移、地面高差及存活的组合指标，完整通过整段楼梯需要单独定义终点测量。本结果来自单个训练种子，包含第二轮的热启动与采样调整，单项几何模块的独立效应需要同预算消融。验证范围是仿真。

- 推荐检查点位于 `logs/supermimic/go2_supermimic/2026-12-01_17-10-52_903173_grounded-refit-s0/model_2400.pt`。同目录下的 `export_2400/` 记录该检查点单独导出的 TorchScript、ONNX 和部署元数据。
- `logs/evaluations/` 中的 `baseline_seed{0,1,2}.json` 与 `refit2400_seed{0,1,2}.json` 包含逐地形族结果，评估地图的几何哈希在相同种子下逐一匹配。训练控制台和时间摘要也保存在各实验路径。
- 五项 CPU 单测覆盖侧壁距离及导数、足端 Jacobian 的有限差分、门控与摩擦锥、回报切断后的梯度以及 MuJoCo 接触力方向。独立审查对拍了关闭 grounded 时的原始任务指纹。推荐检查点通过原播放入口载入验证，历史输入为 `[B,5,47]`。ONNX 模型检查通过，输入为 `[B,235]`，输出为 `[B,12]`。

## 修改索引

| 范围 | 文件及修改 |
| --- | --- |
| 训练器 | `agents/supermimic/{config,runner,imagine,learner,cuda_graph}.py` 修改训练配置、Actor 统计冻结、事件回报和指标 |
| Go2 配置 | `src/config/go2/go2_reference_supermimic_config.py` 与任务的 `config/{loading,train_cfg}.py`、`go_supermimic_env_cfg.py`、`rl/training.py` 增加开关、已有 checkpoint 读取和 MuJoCo 力监督 |
| Go2 模型 | 任务的 `mdp/{reference_kinematics,reference_state,reference_task,terrains}.py` 与 `rl/world_model.py` 修改 FK、物理状态、监督和残差转移 |
| 新增几何模块 | 任务的 `mdp/grounded_geometry.py`、`mdp/LICENSE_tgi` |
| 评测与文档 | 新增 `scripts/evaluate_rough_families.py` 与本说明 |
| 本地实验 | 新增 `tests/test_grounded_geometry.py`、`tests/test_grounded_training.py`、`docs/work/design/tgi-grounded-go2.md`、两份 `docs/work/grounded_*_config.json` 及忽略的训练、评估产物 |

本地 Git 基线为 `6eb75a1`，当前工作分支为 `go2-grounded-supermimic`。实现与报告在工作区，差异可用 `git diff` 与 `git status --short` 审阅。独立子代理只读审查，代码和文档由主会话修改。
