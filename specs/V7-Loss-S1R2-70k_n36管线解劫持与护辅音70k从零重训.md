---
title: "V7-Loss-S1R2-70k：n36管线解劫持与护辅音70k从零重训"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-11-26
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7-Loss-S1R2-70k：n36管线解劫持与护辅音70k从零重训
> [!abstract] 任务卡
> - **一句话任务**：新建独立分支推远端并在内网GPU拉取跑满S1R2解劫持70k从零重训
> - **执行方**：内网 Agent
> - **基线**：训练仓当前 V7 分支（含 S1R2 已同步的 `losses.py`）与 n36 数据管线（`9a0c908`）
> - **允许改**：独立分支的 70k 训练配置、启动脚本、评估脚本与对照报告
> - **禁止改**：`model.py` 网络结构、`erb.py`、n36 数据管线、`losses.py` 算法逻辑、`discriminators.py` 与旧权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7-Loss-S1R2_零点梯度解劫持与高频辅音恢复探针]]。
本单与 [[V7-Loss-S1B_n36管线极简基线损失70k控制变量对照]] 构成并行镜像对照。
此前 S1R2 仅从 v3 60k 权重短续训 `12k` 步。
v3 60k 权重在训练前期承受了最高 `3,800` 倍的纯噪零点梯度劫持，短续训无法排除历史权重残留偏置。

本轮保留 S1R2 完整解劫持与高频护辅音损失配置。
执行方先整理独立分支并推送远端，再在空闲内网 GPU（图形处理器）服务器拉取同一 commit 从零跑满 `70k` 步。

## 1. 目标与终止条件
**目标**：以独立可追溯分支交付 S1R2 从零 `70k` 重训结果。
本轮与并行运行的 S1B 保持同种子、同日程与同 n36 管线。
本轮检验解劫持后的压噪与护辅音组合在满程训练下的真实收益。

**终止条件**（同时满足）：
1. 独立分支已提交干净 commit 并推送远端。内网训练服务器已拉取同一 commit SHA（安全哈希算法校验值）。
2. 在空闲内网 GPU 上跑满 `70k` 步且不中途截断，见 §5 预先固定的判据 中的 G0–G5 全部输出实测值与判定。
3. 交付多方指标表、分频欠压表、点状残留计数与四场景试听包，按 §7 交付与停点 停下等待验收。

## 2. 执行边界
- **允许改**：在独立分支新增 S1R2 `70k` 训练配置与启动脚本，在独立运行目录产出日志、权重、语谱图、试听包与验收报告。
- **禁止改**：`model.py` 网络结构、`erb.py`、n36 数据集内容与划分、`losses.py` 核心公式、`high_complex_weight`（恒为 `0.0`），以及修改或覆盖 S1B 运行目录、原 V7 主分支和历史归档权重。
- **数据等级**：PRIVATE local verification。内网数据、权重与试听音频不出内网，本 vault 只保存规格与结论形式，不回写实测数字。
- 开工先记录仓库路径、源分支、新建分支名、起止 commit SHA、工作树状态、配置 SHA256、随机种子（`42`）、GPU 型号与混合精度设置。
- 如果开发工作树存在未提交改动，先核对归属并只暂存本轮必需文件，不执行破坏性 `git reset` 或 `git push --force`。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 模型主干 | `SharedTFEnhancerV7HybridMap`（291,011 训练参数） | `model.py` |
| 训练数据 | n36 重烘管线（`30000` 行，纯噪 `10.1%`，活跃复谱 RMS P50 = `0.1112`） | `9a0c908` |
| 损失实现 | `HarmonicHybridLoss`（v3 解劫持与护辅音版） | `losses.py` |
| 远端同步分支 | `exp/v7-loss-s1r2-70k`（新建独立分支并推远端） | 本单 §4.1 切出独立分支、提交配置并推送远端 |
| 并行镜像锚点 | S1B 极简基线 `70k`（同种子 `42`、同日程、同 n36 管线） | `V7-Loss-S1B` |
| 历史对照锚点 | 旧阶段 1 基线（`ddb2808`）、v3 60k（`run_20261125-115735_v3`）、S1R2 12k 探针（`s1r2_probe_12k`） | 已有同口径报告 |

上表固定本轮唯一代码与数据来源。如果内网服务器上的 n36 清单哈希与 `9a0c908` 不符，就停下回报，不开训。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的推送、训练与测量无效。

### 4.1 切出独立分支、提交配置并推送远端
1. 在当前包含 S1R2 `losses.py` 的本地或开发仓核查 `git status` 与当前 HEAD，不改动正在跑 S1B 的工作树与分支。
2. 从当前干净基线新建独立分支 `exp/v7-loss-s1r2-70k`。如果工作树存在 S1R2 已验证但未提交的 `losses.py` 与 `test_losses.py`，先核对 diff 后只纳入这两份源码。不把 12k 探针临时日志、音频或权重加入暂存区。
3. 新增本轮 `70k` 配置文件与启动脚本，显式写入 §4.3 固定 S1R2 解劫持与高频护辅音损失配置。同时固定种子 `42` 与独立目录 `runs/v7_loss_s1r2_70k`。
4. 运行 34 项单测：`python -m unittest shared_tf_enhancer_v7_hybridmap.test_model shared_tf_enhancer_v7_hybridmap.test_mapping shared_tf_enhancer_v7_hybridmap.test_losses -v`。如果任一项失败，就停下回报，不提交。
5. 运行 `git diff --check` 与 `git status`，确认无大文件、无受限数据、无凭据泄露。提交聚焦 commit 并执行 `git push -u origin exp/v7-loss-s1r2-70k`。记录推送后的精确 commit SHA 与配置文件 SHA256。

### 4.2 在内网 GPU 服务器拉取同一 Commit 并核验环境
1. 在空闲内网 GPU 服务器使用独立目录或 `git worktree`，执行 `git fetch origin` 并检出 `exp/v7-loss-s1r2-70k`。
2. 核对 `git rev-parse HEAD` 与 §4.1 切出独立分支、提交配置并推送远端 的 SHA 逐字一致。同步核对配置 SHA256 一致。
3. 核对 n36 数据管线路径、清单哈希与可用磁盘空间，确认输出目录不与 S1B 冲突。
4. 在该训练服务器上复跑 34 项单测，记录 Python、PyTorch、CUDA 版本、GPU 型号与混合精度模式。如果单测失败或 commit 不一致，就停下回报，不开训。

### 4.3 固定 S1R2 解劫持与高频护辅音损失配置
在训练配置中显式固定以下 `HarmonicHybridLossConfig`，启动前打印实例化配置并写入运行目录快照：

```python
cfg = HarmonicHybridLossConfig(
    center=False,
    scale_floor=0.0092,
    pure_noise_scale=0.1112,
    power_epsilon=1e-3,
    charbonnier_eps=2e-3,
    low_complex_weight=0.35,
    mid_complex_weight=0.08,
    high_complex_weight=0.0,
    magnitude_weight=0.7,
    harmonic_band_weight=1.5,
    high_band_weight=1.3,
    under_est_weight=1.0,
    high_under_est_weight=1.35,
    high_under_est_start_bin=64,
    phase_deriv_weight=0.15,
    mr_mag_weight=0.6,
    mr_complex_weight=0.0,
    silent_frame_rel_db=-45.0,
    silent_frame_over_est_weight=1.4,
    valley_over_est_weight=1.0,
    lin_mag_weight=0.1,
    mr_sc_weight=0.15,
    delta_mag_weight=0.15,
    leak_topk_weight=0.12,
    leak_topk_ratio=0.03,
    leak_cap=1.0,
)
```

上述配置沿用 S1R2 探针的零点解劫持、有界压噪与 `>= 2 kHz` 护辅音权重。
本配置与 S1B 仅在损失项上存在单组差异。

### 4.4 从零训练满程 70k 步
1. 随机初始化 `SharedTFEnhancerV7HybridMap`（随机种子 `42`），禁止加载 `s1r_step60000.pt` 或任何旧权重。
2. 沿用 n36 等长 `2–4 s` 训练批次，禁止向训练模式 BN（批归一化）传入补零帧。
3. 参数更新器使用 `AdamW`（`weight_decay=1e-4`，`max_grad_norm=5.0`），与 S1B 完全一致。
4. 学习率日程与 S1B 完全一致：前 `1000` 步由 `0` 线性预热至 `3e-4`，随后 `69000` 步余弦退火至 `3e-5`，跑满 `70k` 步。
5. 每 `5k` 步保存 checkpoint 并执行同口径评估（`5k` 至 `70k` 共 14 点），记录以下五组指标：
   - 裁剪前梯度范数（窗口均值、P50、P95、跨卡最大均值）与重裁剪触发率。
   - `snr_m5/0/p5` 与 `subway_mix` 的 SI-SDR（尺度不变信噪比失真比）和 STOI（短时客观可懂度）。
   - `subway_mix` 的 `2–4 kHz`、`4–6 kHz`、`6–8 kHz` 与 `4–8 kHz` 活跃语音欠压（dB），检查是否出现高频频带回摆。
   - `subway_pure` 的 `ratio_2k`、`ratio_1k`、输出 RMS（均方根）、P1 点状计数（`< 2 kHz` 与 `> 2 kHz`）、峰值因子与热帧占比。
   - `pure` 组输出功率与条纹度。
6. 过程护栏：如果出现 NaN 或 Inf，或连续 2 个评估点发生 `snr_0` SI-SDR 突降超过 `1.5 dB`，立即停训排查并保留现场。

### 4.5 多方对照、试听交付与条件 ONNX 核验
1. 选出 `70k` 训练中综合最佳 checkpoint，与旧阶段 1 基线、v3 60k、S1R2 12k 探针并排输出指标。如果 S1B `70k` 已完成，就追加 S1B 并排对照。
2. 导出地铁、餐厅、办公室、马路四场景（同 S1B 样本集）对照音频与 `0–8 kHz` 语谱图。
3. 如果 §5 预先固定的判据 中的 G0–G4 全部通过，就执行 `eval()`、`fold_bn()` 与单帧 ONNX（开放神经网络交换格式）导出复核。如果未全过，就不导出交付图。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 独立分支与远端拉取一致 | 新分支已 push，训练机 HEAD 与配置 SHA256 与推送记录逐字一致，34 项单测双端全过 | 停下核对分支与环境，不开训 |
| G1 | 解劫持与满程稳定 | `70k` 全程无 NaN/Inf 且无塌缩，稳态裁剪前梯度范数均值 `< 60`（较 v3 的 `677` 降超 10 倍） | 停下排查数值安全垫接入 |
| G2 | 高频恢复且无频带回摆 | `subway_mix` 的 `2–4 kHz` 与 `4–8 kHz` 欠压均优于 v3 60k 至少 `2.0 dB`，`6–8 kHz` 无明显塌陷，且 `subway_mix STOI >= 0.8356` | 保留分频曲线与 S1B 对照，停下复盘权重 |
| G3 | 常规信噪比守线 | `snr_m5/0/p5` STOI 相对旧基线降幅均 `<= 0.005`，SI-SDR 全部高于旧基线 | 停下复盘高低频权重配平 |
| G4 | 地铁压噪保持优势 | `subway_pure ratio_2k <= -92.1 dB`（相对旧基线降至少 `8.0 dB`），`pure` 输出功率 `<= 1.07e-9` | 停下复盘压噪项与 `pure_noise_scale` |
| G5 | 试听与条件 ONNX 核验 | 产出四场景试听与 `0–8 kHz` 语谱图，无新增明显爆音或金属声。若 G0–G4 全过，导出 ONNX 为 `186` 节点、`286,403` 折叠参数、31 帧流式误差 `< 1e-5` | 停下补齐试听或排查导出脚本 |

上述判据在观测前冻结，不得因训练曲线走势改写阈值。

## 6. 明确禁止
- 禁止在原 V7 主分支或正在执行 S1B 的工作树上直接修改、覆盖或 force push。
- 禁止把权重、受限音频、数据清单内容或任何 token 与凭据提交到远端仓库。
- 禁止把 `high_complex_weight` 调大于 `0.0`。
- 禁止在本轮接入 `discriminators.py`、`HarmonicGANLoss` 或任何 GAN（生成对抗网络）判别器。
- 禁止加载 `s1r_step60000.pt` 或旧 checkpoint 续训，禁止修改 `model.py` 网络结构或 n36 数据管线。

## 7. 交付与停点
- 独立分支名、推送 commit SHA、训练机 `git rev-parse HEAD`、配置 SHA256 与准确净 diff（`git diff --name-status <base>..HEAD`）。
- 准备端与训练端双端 34 项单测原始计数，以及 `70k` 全程每 `5k` 步指标与梯度范数曲线摘要。
- 旧阶段 1 基线、v3 60k、S1R2 12k 探针、本轮 `70k` 最佳点（及已完成的 S1B）的并排指标表、分频欠压表、P1 点状计数表与 G0–G5 逐项判定。
- 地铁、餐厅、办公室、马路四场景试听清单与 `0–8 kHz` 语谱图对照，以及条件 ONNX 核验记录。
- 列出全部妥协、风险与未验证边界。
- 完成后停下等待验收，不自行启动阶段 2 GAN 或修改 n36 管线。

## 8. 变更记录
- 2026-11-26：创建 V7-Loss-S1R2-70k 规格。固定独立分支提交、远端推送与内网空闲 GPU 拉取流程，作为 S1B `70k` 的解劫持与护辅音并行镜像对照。
