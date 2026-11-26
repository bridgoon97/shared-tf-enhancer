---
title: "V7-Loss-S1B：n36管线极简基线损失70k控制变量对照"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-11-26
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7-Loss-S1B：n36管线极简基线损失70k控制变量对照
> [!abstract] 任务卡
> - **一句话任务**：在n36新管线上用极简基线损失从零训练70k步以剥离管线与损失影响
> - **执行方**：内网 Agent
> - **基线**：训练仓当前 V7 分支（含 S1R2 已同步的 `losses.py`）与 n36 数据管线（`9a0c908`）
> - **允许改**：新训练配置、启动脚本、评估与四场景对照报告
> - **禁止改**：`model.py` 网络结构、`erb.py`、n36 数据管线、`losses.py` 源码、`discriminators.py` 与旧归档权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7-Loss-S1R2_零点梯度解劫持与高频辅音恢复探针]] 的 12k 短续训结果。
此前全部实验仅覆盖「旧管线加旧基线损失」与「n36 管线加 20 余项复杂损失」，缺少「n36 管线加极简基线损失」对照。
S1R2 实测同时确认两项事实：
1. `pure_noise_scale=0.1112`、`power_epsilon=1e-3` 与 `charbonnier_eps=2e-3` 彻底消除纯噪零点梯度劫持（梯度降 14–25 倍）。
2. 复杂压噪项与高频护辅音项在 12k 内出现频带回摆（4k–6k 回暖后 8k–10k 回落），难以配平。

本轮关闭全部后加的压噪与不对称项，100% 回归阶段 1 原始 5 项损失权重，仅保留上述 3 个纯数值安全垫，在 n36 上从零跑满 `70k` 步。

## 1. 目标与终止条件
**目标**：补齐「n36 新管线加极简基线损失」的控制变量主对照。彻底分清高噪 `> 2 kHz` 过压与 `> 4 kHz` 辅音损伤是源于复杂损失权重互搏，还是源于 n36 数据管线本身的分布变化。

**终止条件**（同时满足）：
1. 跑满 `70k` 步（不中途截断），§5 预先固定的判据 G0–G4 全部给出实测数值与归因结论，写入独立报告。
2. 输出旧基线、v3 60k 与本轮 `70k` 的三方指标表、分频欠压表、点状计数及四场景试听包。
3. 改动按 §7 交付与停点 提交成独立 commit，完成后停下等待验收。

## 2. 执行边界
- **允许改**：新增本轮 `70k` 训练配置与运行脚本，生成评估数据、语谱图、试听包与验收报告。
- **禁止改**：`model.py` 网络结构、`erb.py`、`losses.py` 算法逻辑、n36 数据集内容与划分、`high_complex_weight`（须恒为 `0.0`），以及覆盖旧基线、v3 60k 或 S1R2 权重。
- **数据等级**：PRIVATE local verification。内网数据与音频不出内网，本 vault 只收规格与结论形式，不回写数字。
- 开工先记录仓库路径、分支名、起始 HEAD、工作树状态、关键配置 SHA256、随机种子（`42`）、GPU 型号与混合精度设置。
- 如果工作树存在 S1R2 未提交改动，先整理或单立干净分支并如实记录，不执行破坏性 `git reset`。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 模型主干 | `SharedTFEnhancerV7HybridMap`（291,011 训练参数） | `model.py` |
| 训练数据 | n36 重烘管线（`30000` 行，纯噪 `10.1%`，活跃复谱 RMS P50 = `0.1112`） | `9a0c908` |
| 损失实现 | `HarmonicHybridLoss`（已含 `pure_noise_scale` 与 Python 3.9 垫片） | `losses.py` |
| 对照锚点 1 | 阶段 1 基线（旧管线加旧 10 项基线损失） | `ddb2808` |
| 对照锚点 2 | v3 60k（n36 管线加复杂压噪损失）与 S1R2 step6000 | `run_20261125-115735_v3` / `s1r2_probe_12k` |

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 核验代码基线与单测
1. 确认 `losses.py` 已包含 S1R2 的 `pure_noise_scale` 逻辑，无需再次改动源码。
2. 运行全套单测：`python -m unittest shared_tf_enhancer_v7_hybridmap.test_model shared_tf_enhancer_v7_hybridmap.test_mapping shared_tf_enhancer_v7_hybridmap.test_losses -v`。
3. 确认 34 项单测全过。若有任一项失败，停下回报。

### 4.2 固定极简基线损失配置（零新增损失项 + 仅留 3 个数值安全垫）
在训练配置中显式固定以下 `HarmonicHybridLossConfig`，启动前打印实例化配置并写入快照：

```python
cfg = HarmonicHybridLossConfig(
    center=False,
    scale_floor=0.0092,
    # 仅保留防 n36 10.1% 纯噪零点梯度劫持的 3 个纯数值安全垫
    pure_noise_scale=0.1112,
    power_epsilon=1e-3,
    charbonnier_eps=2e-3,
    # 100% 还原阶段 1 基线的 5 项原始权重
    low_complex_weight=0.35,
    mid_complex_weight=0.08,
    high_complex_weight=0.0,
    magnitude_weight=0.7,
    harmonic_band_weight=1.5,
    phase_deriv_weight=0.15,
    mr_mag_weight=0.6,
    mr_complex_weight=0.0,
    # 关闭全部后加压噪与不对称护辅音项
    high_band_weight=1.0,
    under_est_weight=1.0,
    high_under_est_weight=1.0,
    silent_frame_over_est_weight=1.0,
    valley_over_est_weight=1.0,
    lin_mag_weight=0.0,
    mr_sc_weight=0.0,
    delta_mag_weight=0.0,
    leak_topk_weight=0.0,
)
```

上述配置完全复原阶段 1 基线目标函数结构，只截断纯噪零点奇点梯度放大。

### 4.3 从零训练满程 70k 步
1. 随机初始化 `SharedTFEnhancerV7HybridMap`（随机种子 `42`），禁止加载任何旧权重。
2. 沿用 n36 等长 `2–4 s` 训练批次，禁止把补零帧送入训练模式 BN。
3. 优化器使用 `AdamW`（`weight_decay=1e-4`，`max_grad_norm=5.0`）。
4. 学习率调度：前 `1000` 步由 `0` 线性预热至 `3e-4`，随后 `69000` 步余弦退火至 `3e-5`，完整走完余弦尾段。
5. 每 `5k` 步保存 checkpoint 并执行全口径评估（`5k` 至 `70k` 共 14 点），记录：
   - 裁剪前梯度范数（窗口均值、P50、P95、跨卡最大均值）；
   - `snr_m5/0/p5` 与 `subway_mix` 的 SI-SDR 和 STOI；
   - `subway_mix` 的 `2–4 kHz` 与 `4–8 kHz` 活跃语音欠压（dB）；
   - `subway_pure` 的 `ratio_2k`、`ratio_1k`、输出 RMS、点状计数（`<2k` / `>2k`）、峰值因子与热帧占比；
   - `pure` 组输出功率与条纹度。
6. 过程护栏：若出现 NaN/Inf，或连续 2 个评估点发生 `snr_0` SI-SDR 突降超过 `1.5 dB` 的塌缩，立即停训排查。

### 4.4 三方对照、归因结论与条件导出
1. 选出 `70k` 训练中综合最佳 checkpoint，与旧阶段 1 基线、v3 60k（及 S1R2 step6000）并排输出全部客观指标。
2. 导出地铁、餐厅、办公室、马路四类场景（同 S1R2 样本集）的三方对照音频与 0–8 kHz 语谱图。
3. 给出明确的二选一归因结论：
   - **归因 A（损失过度复杂）**：若本轮 `2–4 kHz` / `4–8 kHz` 欠压与 `subway_mix STOI` 全面恢复并追平或超过旧基线，说明此前新增的压噪项是过压主因。
   - **归因 B（n36 数据管线导致）**：若极简基线损失在 n36 上跑满 70k 仍明显比旧基线欠压中高频，说明过压主因在 n36 数据分布（纯噪占比、VPU 噪声域或响度桶）。
4. 如果 G0–G3 全部通过，对最佳 checkpoint 执行 `eval()`、`fold_bn()` 与单帧 ONNX 导出复核。如果未全过，不导出交付图。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测与训练稳定 | 34 项单测全过，`70k` 全程无 NaN/Inf 且无塌缩，稳态裁剪前梯度均值 `< 60` | 停下排查数值保护接入 |
| G1 | 中高频恢复与归因分界 | `subway_mix` 两带欠压均优于 v3 60k 至少 `2.0 dB`，且 `subway_mix STOI >= 0.8356`（追平或超旧基线） | 不判失败；写入「归因 B：问题在 n36 数据管线」，停下转查数据 |
| G2 | 常规信噪比收益 | `snr_m5/0/p5` STOI 相对旧基线降幅均 `<= 0.005`，SI-SDR 全面高于旧基线 | 保留完整曲线并停下复盘 |
| G3 | 纯噪与地铁不劣于旧基线 | `pure` 输出功率 `<= 1.07e-9`，`subway_pure ratio_2k <= -84.10 dB`（不劣于旧基线） | 记录反弹幅度并停下复盘 |
| G4 | 试听包与条件 ONNX 核验 | 产出四场景三方试听与 0–8 kHz 语谱图；若 G0–G3 全过，导出 ONNX 为 `186` 节点、`286,403` 折叠参数、31 帧流式误差 `< 1e-5` | 停下排查导出或补齐试听材料 |

## 6. 明确禁止
- 禁止在本轮开启 `lin_mag_weight`、`mr_sc_weight`、`delta_mag_weight`、`leak_topk_weight` 或任何非对称过估/欠估项。
- 禁止把 `high_complex_weight` 调大于 `0.0`。
- 禁止在本轮接入 `discriminators.py`、`HarmonicGANLoss` 或任何对抗训练项。
- 禁止修改 `model.py` 网络结构或 n36 数据管线。
- 禁止复用旧 checkpoint 做续训，禁止覆盖旧阶段 1、v3 60k 或 S1R2 归档权重。

## 7. 交付与停点
- 准确净 diff（`git diff --name-status <base>..HEAD`）与训练配置快照。
- 34 项单测计数与 `70k` 全程每 `5k` 步曲线摘要（含裁剪前梯度范数）。
- 旧阶段 1 基线、v3 60k、S1R2 step6000 与本轮最佳点的四方并排指标表、分频欠压表、点状计数表与 G0–G4 逐项判定。
- 地铁、餐厅、办公室、马路四场景试听清单与 0–8 kHz 语谱图对照。
- 明确二选一归因结论（归因 A 损失复杂 vs 归因 B n36 数据管线）及条件 ONNX 核验记录。
- 列出全部妥协、风险与未验证边界。
- 完成后停下等待验收，不自行修改 n36 管线或启动阶段 2 GAN。

## 8. 变更记录
- 2026-11-26：创建 V7-Loss-S1B 规格。针对 S1R2 12k 探针频带回摆与缺失控制变量问题，固定 n36 管线加极简基线损失（仅留 3 个解劫持数值安全垫）70k 从零重训，用于剥离损失复杂化与数据管线变化的影响。
