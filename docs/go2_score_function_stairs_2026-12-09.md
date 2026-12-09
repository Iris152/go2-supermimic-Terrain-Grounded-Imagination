# Go2 高楼梯 World Model 策略梯度实验

日期为 2026-12-09。实验基于 `wm-score-gradient-1209` 分支的 1207 Grounded SuperMimic 源码，唯一训练起点为种子 0 的原始 15k checkpoint。

## 结论

本轮在原有 World Model 路径梯度上，加入了仅用于想象 rollout 的高斯动作采样和条件 Gaussian likelihood-ratio 策略梯度。开发种子 33、41 上，score-function 组相对仅加动作噪声组进一步提高了 Level 5 普通楼梯及倒置楼梯的后足登台与完整穿越指标。事先锁定后，在独立种子 127、139、151 上，score 候选普通楼梯登顶 24/24、完整穿越 17/24，原始 15k 分别为 15/24、11/24，等预算原算法续训分别为 4/24、2/24。倒置楼梯 score 候选登顶 19/24、完整穿越 17/24，原始策略为 7/24、7/24。

这些结果支持“本次 score-function 配方改善了所测 Level 5 楼梯行为”的判断。训练只使用一个训练种子，每个持出种子含 8 个速度和朝向试次，泛化范围有限。22 cm 级高的上楼仍然困难，0.50 m/s 完整穿越率偏低。梯度审计只证明给定锚点上的一部分 World Model 统计关系，不能证明真实接触梯度正确，也不能单独解释全部行为改善。

## 保留的策略与仿真接口

- 部署 Actor 仍接收 5 帧、每帧 47 维的既有本体历史。新增地形扫描、距离场、接触力与法向均只用于训练侧 World Model、Critic 和回报计算。
- Actor 网络、MuJoCo/MjLab 任务、真实动作映射、PD 控制和电机限制未改。本体策略仍输出 12 维未缩放关节目标，髋和大腿力矩上限为 23.7 Nm，小腿为 45.43 Nm。
- 所有训练均从原始 1207 checkpoint 续训，没有成功示范、行为克隆、动作标签重标注或示范数据。Level 5 轨迹只用于独立评估与可视化。

## 方法

想象时采样

\[
a_t=\mu_\theta(h_t)+\sigma\epsilon_t,\qquad
\epsilon_t\sim\mathcal N(0,I),\qquad \sigma=0.2.
\]

原来的可微 World Model 路径项和 Event-Gated Return 保留。对同一批想象轨迹，另用冻结的 Critic 计算未截断 \(\lambda\)-return 与起点价值

\[
A_t=\hat R_t^{\lambda}-V_\phi(x_t).
\]

在一个想象微批及时间轴上标准化优势，分数项为

\[
L_{\mathrm{score}}=-c\,\mathbb E\left[s_t\,\log\pi_\theta(a_t\mid h_t)\,\widetilde A_t\right],
\quad
\log\pi_\theta=-\tfrac12\left\|\frac{\operatorname{stopgrad}(a_t)-\mu_\theta(\operatorname{stopgrad}(h_t))}{\sigma}\right\|^2,
\quad c=0.1.
\]

总 Actor 目标是在原路径回报损失与速度辅助监督之外加上该分数项。分数分支对历史和采样动作停止梯度，使似然梯度只经过当前 \(\mu_\theta\) 的策略参数。原来的重参数化路径仍可穿过 World Model 反传。这个实现借鉴 TGI，但分数分支的条件历史 stop-gradient 是为避免它绕过本项目已有的事件截断，属于有意的项目适配。

TGI 论文和作者实现采用随机想象动作及 likelihood-ratio 项，并指出 Event-Gated Return 是平滑梯度代理。TGI 机器人、观测、物理模型与本项目 Go2 速度跟踪不同，因此论文的 ANYmal 结果不构成本项目效果证据。[TGI 论文](https://arxiv.org/html/2611.41771) [TGI 作者实现](https://github.com/leggedrobotics/terrain-grounded-imagination)

可微模拟器遇到离散接触时，反向梯度可能与有限扰动响应出现偏差，且对扰动尺度敏感。因此本轮同时测量 World Model 梯度、真实 MuJoCo 配对扰动和策略行为，避免用仿真器内部梯度一致性替代真实效果。[Suh、Simchowitz、Zhang 与 Tedrake，Do Differentiable Simulators Give Better Policy Gradients?](https://arxiv.org/html/2202.00817)

## 训练对照和预算

三组均从
`logs/supermimic/go2_supermimic/2026-12-07_17-10-01_861014_grounded1207-s0-15k/model_15000.pt`
续训 6,000 轮至 21,000 轮，固定原训练环境种子 0、环境数、优化器状态、训练课程、模型结构和所有其他超参数。原算法组不加想象动作噪声和分数项。噪声组只启用 \(\sigma=0.2\)。score 组启用 \(\sigma=0.2,c=0.1\)。这样分别检查继续训练影响、随机化重参数路径影响，以及附加 score 项的增量影响。

| 组别 | 配方 | 6k 轮后续训练 | 结束状态 |
| --- | --- | ---: | --- |
| 原算法对照 | \(\sigma=0,c=0\) | 30,720,000 个训练环境步 | Actor 21,000、WM 105,000、Critic 420,000 次更新，非有限更新 0 |
| 噪声消融 | \(\sigma=0.2,c=0\) | 30,720,000 个训练环境步 | Actor 21,000、WM 105,000、Critic 420,000 次更新，非有限更新 0 |
| score 候选 | \(\sigma=0.2,c=0.1\) | 30,720,000 个训练环境步 | Actor 21,000、WM 105,000、Critic 420,000 次更新，非有限更新 0 |

三组对应的正式 checkpoint 分别位于

- 原算法对照 [model_21000.pt](/home/a/文档/supermimic-go2/quadruped_supermimic1207/quadruped_supermimic-main/logs/stair-climb-1209/2026-12-09_12-34-39_832148_baseline-1207/model_21000.pt)
- 噪声消融 [model_21000.pt](/home/a/文档/supermimic-go2/quadruped_supermimic1207/quadruped_supermimic-main/logs/stair-climb-1209/2026-12-09_12-54-30_772059_pathwise-noise-only/model_21000.pt)
- score 候选 [model_21000.pt](/home/a/文档/supermimic-go2/quadruped_supermimic1207/quadruped_supermimic-main/logs/stair-climb-1209/2026-12-09_13-11-02_619970_score-function/model_21000.pt)

对应有效训练时间为 744.7、773.8 和 809.7 秒，均超过 600 秒预算。三组所有后续训练步数和优化器更新数相同。实际训练运行及结束 checkpoint 校验由 `tests/run_go2_score_function_training.py` 完成。

## 开发集选型

开发集在种子 33、41 使用 Level 5、0.18 m 级高、0.25 m 踏深、0.50、0.65、0.80、0.95 m/s 四档速度及 0°、90°两个朝向。每种楼梯方向有 16 个试次。候选只按此开发集固定选择，随后锁定 21k score checkpoint。

| 检查点 | 普通楼梯登顶 | 普通楼梯穿越 | 倒置楼梯登顶 | 倒置楼梯穿越 |
| --- | ---: | ---: | ---: | ---: |
| 原始 15k | 6/16 | 5/16 | 7/16 | 7/16 |
| 原算法 21k | 0/16 | 0/16 | 0/16 | 0/16 |
| 噪声消融 21k | 11/16 | 9/16 | 7/16 | 7/16 |
| score 21k | 15/16 | 11/16 | 15/16 | 13/16 |

score 组相对噪声消融在两个方向都提高登顶和穿越。仅噪声相对原始策略也改善普通楼梯，但倒置楼梯指标没有提升。这说明需分别报告随机动作路径和 likelihood-ratio 附加项。

## 独立持出评估

种子 127、139、151 只在模型选择锁定后评估。每个种子同时指定 reset、startup randomization 和地形生成器种子。评估路线为中心线两朝向，使用四档速度，每种方向和种子共 8 个试次。后足登台要求左右后足越过 riser 2 cm，达到上踏面高度，并在同控制间隔内有近垂直承载接触。完整穿越还要求到达路线终点且按顺序完成所有台阶。该指标不要求终点维持站立。

| 检查点 | 普通楼梯登顶 | 普通楼梯完整穿越 | 倒置楼梯登顶 | 倒置楼梯完整穿越 |
| --- | ---: | ---: | ---: | ---: |
| 原始 15k | 15/24 | 11/24 | 7/24 | 7/24 |
| 原算法 21k | 4/24 | 2/24 | 1/24 | 0/24 |
| score 21k | 24/24 | 17/24 | 19/24 | 17/24 |

普通楼梯三种持出种子各自的登顶/穿越结果如下。

| 种子 | 原始 15k | score 21k |
| ---: | ---: | ---: |
| 127 | 4/8，2/8 | 8/8，5/8 |
| 139 | 5/8，4/8 | 8/8，6/8 |
| 151 | 6/8，5/8 | 8/8，6/8 |

score 对照原始策略在每个独立种子上均有提升。按速度拆分后，普通楼梯的完整穿越分别为 0.50 m/s 的 0/6、0.65 m/s 的 5/6、0.80 m/s 的 6/6、0.95 m/s 的 6/6。倒置楼梯分别为 0/6、5/6、6/6、6/6。因此极低速度仍是主要遗留行为边界。

等预算原算法续训对照的楼梯能力严重退化，训练回报或 21k 总奖励不能替代专门楼梯指标。其持出结果作为继续训练影响的对照单独保留。

## 物理接触、力矩与状态预测

下表汇总三个持出种子和各路线的平均值。侧壁率是出现大于 1 N 法向接触且接触面竖直法向分量绝对值不超过 0.5 的 MuJoCo 原生物理子步比例。力矩饱和按电机方向上限 0.01 Nm 内计算。多步误差从真实状态开始，以实际策略动作连续输入 World Model，地形在每个预测状态重新查询；跨 fall、地形边界或 reset 的窗口排除。

| 楼梯路线与模型 | 近 riser 足端侧壁率 | 全局足端侧壁率 | 全局其他肢体侧壁率 | 力矩饱和率 | 12 步 base 位置 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通楼梯原始 15k | 18.41% | 15.32% | 6.58% | 0.0087% | 12.88 mm |
| 普通楼梯原算法 21k | 20.87% | 19.08% | 20.73% | 0.0006% | 10.91 mm |
| 普通楼梯 score 21k | 11.74% | 7.20% | 7.55% | 0.0081% | 12.21 mm |
| 倒置楼梯原始 15k | 19.29% | 12.18% | 6.00% | 0.0038% | 12.88 mm |
| 倒置楼梯原算法 21k | 21.71% | 13.49% | 14.12% | 0.0005% | 10.66 mm |
| 倒置楼梯 score 21k | 10.50% | 5.66% | 7.43% | 0.0130% | 12.61 mm |

score 候选承载侧壁碰撞大幅减少，和真实接触状态更协调。力矩饱和仍低于 0.02%，本次登阶增益不能解释为明显放宽或触碰电机限值。WM 的 12 步位置误差比噪声组略高，但小于原始 15k。相同起点的局部模型误差和策略评估误差量级不同，当前结果不支持只按 WM 状态 RMSE 预测任务表现。

多步状态误差随预测长度上升。score 组普通楼梯持出平均 base 位置 RMSE 为 0.53 mm、3.02 mm、7.11 mm、12.04 mm，对应 1、4、8、12 步。倒置楼梯为 0.53 mm、3.17 mm、7.42 mm、12.49 mm。对应普通/倒置楼梯 12 步 base 方向 RMSE 为 2.18°/2.24°，关节位置 RMSE 为 0.0344/0.0347 rad，接触 Brier 为 0.0418/0.0405，足端力分量 RMSE 为 17.08/16.24 N。RMSE 按有效预测窗口和时间步加权，力误差对三个世界坐标分量求分量均方根。逐试次完整数据在评估 JSON 中。

接触是原生 5 ms 物理子步的离散现象，最后一个子步未必仍为接触状态。三个持出种子在近上行立缘的控制间隔中，普通楼梯约 45,024 个间隔包含任一物理子步足端载荷，其中 11.8% 在控制间隔最后快照没有接触标记。倒置楼梯约 38,424 个间隔中，11.2% 有同类快照差异。score 想象 rollout 的事件截断率约为普通 0.53%、倒置 0.64%。这些较低比例表明事件 bootstrap 可能只对小部分预测步起作用，不能把登阶差异单独归因到事件截断补偿。

## 平地、粗糙地形、下楼和几何泛化

开发种子 33、41 的保留能力检查显示，score 与原始 15k 在平地均为 16/16 完成，随机方格 score 为 16/16、原始为 14/16。Level 5 倒置斜坡通往坡底，score 为 15/16、原始为 14/16，双方各有一次 fall。指定的陡峭上坡两个 checkpoint 均为 0/16 完成且无 fall，表现为时间到或离开地形。这项独立评估没有显示 score 改善上坡。

在固定路线下楼专项测试，score 与原始策略都在两种楼梯各 16/16 次完成路线，两向的 96/96 个向下台阶均通过。开发集和持出集里的倒置楼梯上行、下行台阶按同一个完整路线计分。

跨几何测试在持出种子使用 0.14、0.18、0.22 m 级高和 0.20、0.25、0.30 m 踏深。0.14 m/0.25 m 条件下两策略均在普通和倒置路线全数穿越，说明较低级高存在明显天花板。0.22 m/0.25 m 条件下 score 普通与倒置各 3/12 次登顶，完整穿越各 2/12 与 3/12 次，原始策略两方向均为 0/12 登顶与穿越，仍不能视为稳健高台阶解法。18 cm 级高、20 cm 踏深下，score 普通楼梯登顶 9/12、穿越 3/12，倒置楼梯登顶 4/12、穿越 4/12，原始 15k 两方向登顶分别为 3/12、1/12，穿越均为 0/12。30 cm 踏深下，score 普通登顶 12/12、穿越 11/12，倒置登顶 12/12、穿越 12/12，原始 15k 普通楼梯为 10/12 登顶、4/12 穿越，倒置楼梯为 7/12 登顶、6/12 穿越。该对照显示踏面加深能恢复穿越成功，但 score 在更宽踏面上的增益较小，其他几何和低速条件仍限制泛化。

## 梯度审计与解释边界

独立工具在开发种子 33、41 的真实第三级 riser 前缀上，复现真实 MuJoCo 状态和 RNG，再对 Actor 的三个 12 维动作偏置方向作配对扰动。跨 checkpoint 比较共享 Actor、Critic、真实锚点和方向。额外在 World Model 中用共同高斯噪声执行 256 条 rollout，比较 raw trajectory score 与 common-random-number 中心差分，并用候选 WM 自身的零噪声 trajectory 作为固定 baseline。

在临界 riser 上，score 组的 WM bootstrap return score/有限差分方向余弦为 seed 33 的 0.986/0.985，95% 区间下界 0.892/0.890。seed 41 分别为 0.998/0.993，下界 0.340/0.219。噪声组对应 seed 33 为 0.986/0.974、seed 41 为 0.922/0.912，幅度区间均包含 1。有限差分的纯折扣任务回报区间很宽。这只说明两个候选在所测 World Model、固定 Critic 和所选低维投影中的局部统计关系。该 raw trajectory score 与训练用标准化 \(\lambda\)-advantage、survival 加权的估计器不同，也没有证明真实 MuJoCo 梯度正确。审计的临界锚点没有触发 event cut，随机想象的 cut 比例也低于 1%，因此不能用这些方向余弦证明 score 正好修复了 touchdown 截断处的梯度。

这些边界与可微模拟器策略梯度研究对接触不连续性的分析一致。近期 Capped World-Model Policy Gradient 研究也报告少量高幅度想象轨迹可能产生与真实 FD 不一致的梯度，本轮只将其作为审计设计参考，没有直接迁移其 clipping 算法。[Trust What Repeats: Capped World-Model Policy Gradients for Humanoid Motion Tracking](https://arxiv.org/html/2611.27648)

## 在线预测演示

完整六章节视频使用锁定的 score 21k checkpoint、固定 0.80 m/s 和 0°中心线朝向。正置及倒置楼梯踏深固定 25 cm。蓝色虚影和轨迹由每一真实时刻的 MuJoCo 状态与当时 Actor 历史初始化，之后 12 步均由 World Model 状态递归更新 terrain、Actor 命令、动作和历史，时间跨度为 0.24 秒。未来真实轨迹只用于评估预测误差和展示镜头。

楼梯行为评估使用既有速度命令通道，由评测器按机身在地图上的实际偏差生成中心线和航向反馈命令。该外部反馈只作为速度指令传给原有 Blind Actor 接口，策略仍看不到地形特权量。完整穿越要求抵达路线端点并依序越过每级，未要求结束后稳定站立。

![Go2 在线世界模型预测演示](/home/a/文档/supermimic-go2/quadruped_supermimic1207/quadruped_supermimic-main/logs/stair-climb-1209/score21k-level5-forecast/stairs_preview.png)

合并视频 [go2_grounded_level5.mp4](/home/a/文档/supermimic-go2/quadruped_supermimic1207/quadruped_supermimic-main/logs/stair-climb-1209/score21k-level5-forecast/go2_grounded_level5.mp4)，预测对齐误差和每段结果在同目录 `evaluation.json`。六段包括普通楼梯、倒置楼梯、平地、随机方格、陡上坡和倒置坡道。陡上坡没有登上去，视频记录的是锁定路线上的失败表现。

## 复现实验和文件

```bash
cd /home/a/文档/supermimic-go2/quadruped_supermimic1207/quadruped_supermimic-main
PYTHONPATH=. /home/a/文档/supermimic-go2/quadruped_lab-main/.venv/bin/python \
  tests/run_go2_score_function_training.py \
  --checkpoint logs/supermimic/go2_supermimic/2026-12-07_17-10-01_861014_grounded1207-s0-15k/model_15000.pt \
  --target-iteration 21000 --run-name score-function \
  --likelihood-ratio-coef 0.1 --imagination-action-noise 0.2
```

主要实现涉及 `agents/supermimic/{config,imagine,learner,runner}.py`、`src/tasks/locomotion/go2_supermimic/{config/train_cfg.py,rl/training.py}`。可重复 smoke 入口是 `tests/run_go2_grounded_smoke.py`，新算法单测是 `tests/test_likelihood_ratio.py`。楼梯评估及梯度诊断工具为 `tools/record_grounded_level5.py`、`tools/stair_climb_metrics.py` 和 `tools/audit_grounded_gradients.py`。

固定预算训练控制更新、梯度分支和策略 score 的逐项代码差异可用当前 Git 分支比较。测试、checkpoint、训练日志和评估 JSON 放在本地被忽略的 `logs/` 目录，不会进入源码提交。
