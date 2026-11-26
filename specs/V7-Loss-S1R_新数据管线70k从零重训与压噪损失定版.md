---
title: "V7-Loss-S1R：新数据管线70k从零重训与压噪损失定版"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-11-24
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7-Loss-S1R：新数据管线70k从零重训与压噪损失定版
> [!abstract] 任务卡
> - **一句话任务**：在新数据管线下接入定版压噪损失从零完成V7模型70k步训练并验收
> - **执行方**：内网 Agent
> - **基线**：训练仓 V7 分支（开工记录 HEAD）与 `shared_tf_enhancer_v7_hybridmap_2026-11-24.zip`
> - **允许改**：新数据管线配置、训练入口损失参数、评估脚本与实验报告
> - **禁止改**：`model.py` 网络结构、`erb.py`、STFT 参数、`discriminators.py` 与旧阶段 1 checkpoint
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7-Loss-S1_阶段1谐波混合损失接入与训练]] 与 2026-11-24 校准版实验 A（v2）。
旧数据管线上的微调实测得出三项确定结论：
1. v2 有界封顶（`leak_cap=1.0`）根治了梯度尖峰塌缩，13,536 步零塌缩且 `snr_0` STOI 19/20 守线。
2. v2 中 `under_est_weight=1.1` 在后半程把压噪成果拉回原点，`ratio_2k` 停留在基线 `±0.7 dB`。
3. 地铁测试集 VPU 通道相对干净，双通道具备可分性。旧管线响度与信噪比分布限制了继续微调的上限。

本轮在改造后的新数据管线上从零训练 `70k` 步。
本轮不加纯噪样本独立权重，不启用任何 GAN 判别器。

## 1. 目标与终止条件
**目标**：在新响度分布与新信噪比分布上，用定版对称有界 `HarmonicHybridLoss` 从零训练 V7 模型 `70k` 步。验证模型能否同时压降 0–2 kHz 地铁行驶声与 1 kHz 提示音，并守住常规信噪比 STOI、耳语保真与 1–4 kHz 谐波清晰度。

**终止条件**（同时满足）：
1. §5 预先固定的判据 G0–G4 全部给出实测数值与判定结果，写入独立报告。
2. `70k` 步最佳权重、新数据分布统计与完整配置归档，不覆盖旧阶段 1 权重。
3. 改动按 §7 交付与停点 提交成独立 commit，完成后停下等待验收。

## 2. 执行边界
- **允许改**：数据加载器的响度分布与信噪比分布配置、训练入口中的 `HarmonicHybridLossConfig` 参数、学习率预热调度与验证报告。
- **禁止改**：`SharedTFEnhancerV7HybridMap` 结构、`erb.py`、`losses.py` 中的有界封顶公式、纯噪独立分支与 ONNX 导出算子。
- **数据等级**：PRIVATE local verification。内网数据与音频不出内网，本 vault 只收规格与结论形式，不回写数字。
- 开工先记录仓库路径、分支名、起始 HEAD、工作树状态、关键文件行号、配置 SHA256、随机种子、GPU 型号与精度设置。
- 如果起始 HEAD 与本地预期不一致，先说明差异，不执行 `git reset`。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v7_hybridmap_2026-11-24.zip` | 已有 v2 交付包 |
| 模型主干 | `SharedTFEnhancerV7HybridMap`（291,011 训练参数） | `model.py` |
| 对照基线 | 旧数据管线阶段 1 平台期最佳权重 | 已有阶段 1 归档 |
| 训练损失 | `HarmonicHybridLoss`（v2 有界压噪实现） | `losses.py` |
| 训练输入 | 新数据管线双通道复谱 `[B,2,2,256,T]`（参考麦加 VPU） | 新数据加载器 |

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 核对 v2 代码与单元测试
1. 确认训练仓已同步 `shared_tf_enhancer_v7_hybridmap_2026-11-24.zip` 的 `losses.py` 与 `test_losses.py`。
2. 核对 [losses.py](../shared_tf_enhancer_v7_hybridmap/losses.py) 保留以下四项 v2 机制且未被回退：
   - `leak_topk` 采用渐近线性封顶 `x^2 / (1 + x / leak_cap)`，仅作用于 `silent_frame`。
   - `center=False` 时，MR-STFT 重合成波形裁去首尾各 `win_length` 点。
   - 复谱距离采用相位旋转不变的复模长 Charbonnier。
   - 相位导数按有效语音样本数归一化。
3. 运行全套单测：`python -m unittest shared_tf_enhancer_v7_hybridmap.test_model shared_tf_enhancer_v7_hybridmap.test_mapping shared_tf_enhancer_v7_hybridmap.test_losses -v`。
4. 确认 32 项单测（含 16 项 `test_losses`）全过。如果有任一项失败，停下回报。

### 4.2 新数据管线开训前体检（必做）
1. 在新数据管线中抽样至少 `500` 条活跃语音，统计目标波形 RMS（dBFS）与目标复谱 RMS 的 P5、P50、P95。
2. 同步统计耳语子集目标复谱 RMS 的 P50。
3. 将 `scale_floor` 设为新活跃复谱 RMS P50 的 `0.05` 至 `0.10` 倍，确保耳语子集不长期触底。
4. 抽样 `64` 条新管线有声训练句，统计 `silent_frame_rel_db=-45.0` 下的 `silent_frame` 帧占比。
5. 如果有声句停顿段因干净语料自带底噪导致 `silent_frame` 占比 `< 1%`，就把 `silent_frame_rel_db` 调至 `-38.0` 并记录新占比。如果占比正常，保持 `-45.0`。
6. 核对新管线 STFT 的 `center` 参数与 `losses.py` 完全一致，核对 VPU 通道未引入额外气导泄露。

### 4.3 固定 70k 从零重训损失配置（相对 v2 的两处微调）
本轮不新增代码分支，直接在训练配置中显式固定以下 `HarmonicHybridLossConfig`：

```python
cfg = HarmonicHybridLossConfig(
    center=False,                      # 按 4.2 实测对齐数据管线
    scale_floor=0.02,                  # 按 4.2 新分布复谱 RMS P50 重算填入
    silent_frame_rel_db=-45.0,         # 按 4.2 停顿命中率体检确定（-45.0 或 -38.0）
    # 主干谐波与相位锚点（沿用阶段 1）
    low_complex_weight=0.35,
    mid_complex_weight=0.08,
    high_complex_weight=0.0,
    magnitude_weight=0.7,
    phase_deriv_weight=0.15,
    mr_mag_weight=0.6,
    mr_complex_weight=0.0,
    # 相对 v2 的两处定版调整：取消反向抬幅偏置，微调有界 Top-K 压噪力度
    under_est_weight=1.0,              # 由 v2 的 1.1 改回 1.0，避免后半程把压噪拉回原点
    leak_topk_weight=0.12,             # 由 v2 的 0.08 微调至 0.12，受 leak_cap=1.0 封顶不塌缩
    leak_topk_ratio=0.03,
    leak_cap=1.0,
    # 其余 v2 温和压噪项保持不变，不加纯噪样本独立权重
    silent_frame_over_est_weight=1.4,
    valley_over_est_weight=1.0,
    lin_mag_weight=0.1,
    mr_sc_weight=0.15,
    delta_mag_weight=0.1,
)
```

上述配置保持有声帧完全对称重建，仅在真静音停顿帧叠加温和有界压噪。

### 4.4 70k 步从零训练与中途早停护栏
1. 随机初始化 `SharedTFEnhancerV7HybridMap`，不加载旧阶段 1 checkpoint。
2. 训练片段裁成 `2–4 s` 等长批次，禁止向训练模式 BN 传入补零帧。
3. 优化器使用 `AdamW`（`weight_decay=1e-4`，`max_grad_norm=5.0`）。
4. 学习率采用两段调度：前 `1000` 步由 `0` 线性预热至 `3e-4`，随后 `69000` 步余弦退火至 `3e-5`。
5. 每 `5k` 步在固定验证集与地铁测试集评估一次，记录 `snr_0` STOI/SI-SDR、`subway_mix` STOI/SI-SDR、`subway ratio_2k`、耳语集指标及 `漏噪TopK` 梯度上界。
6. 过程护栏：如果训练中出现单评估点 `snr_0` SI-SDR 突降超过 `1.5 dB` 的塌缩，或出现 NaN/Inf，立即停训排查。

### 4.5 70k 验收评估与后续分流判定
1. 选出验证集综合最佳 checkpoint，与旧阶段 1 最佳模型在同一测试集上并排对照。
2. 输出四类场景结果：地铁实测/混合（含 1 kHz 行驶声与提示音）、常规 `-5/0/5 dB`、纯噪与静音、耳语弱语音。
3. 导出最佳权重的单帧 ONNX，核对节点数等于 `186`、折叠参数等于 `286,403`、31 帧流式误差 `< 1e-5`。
4. 在报告末尾给出后续分流结论：高噪 1.5–4 kHz 谐波是否已达标，以及是否需要再开阶段 2（纯 FM 或帧级门控 GAN）。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测与新管线体检通过 | 32 项单测全过，`scale_floor` 与 `silent_frame` 占比完成核定，70k 全程无 NaN/Inf 且无塌缩（相邻点 SI-SDR 波动 `< 1.0 dB`） | 停下排查配置或数据管线 |
| G1 | 地铁 0–2 kHz 压噪有效 | `subway ratio_2k` 相对旧阶段 1 下降至少 `5.0 dB`，且 `subway_mix` STOI 与 SI-SDR 均不劣于旧阶段 1 | 保留完整曲线与语谱图，停下复盘数据占比 |
| G2 | 常规语音与耳语守线 | `snr_0` 及常规信噪比组 STOI 相对旧阶段 1 降幅不超过 `0.01`，耳语无明显截断 | 停下复盘 `leak_topk_weight` 与 `silent_frame_rel_db` |
| G3 | 1–4 kHz 谐波与 4 kHz 衔接正常 | `-5` 至 `5 dB` 组 1–4 kHz 谐波清晰度不劣于旧阶段 1，4 kHz 交界无能量断层 | 停下核对 STFT 与 `center` |
| G4 | 部署图零新增开销 | 导出 ONNX 为 `186` 节点、`286,403` 折叠参数、31 帧流式误差 `< 1e-5` | 停下排查导出脚本 |

## 6. 明确禁止
- 禁止在本轮接入 `discriminators.py`、`HarmonicGANLoss` 或任何对抗训练项。
- 禁止加回无界平方惩罚（`x^2`）或把 `valley_bin` 重新划入 `leak_topk`。
- 禁止在未重算 `scale_floor` 的情况下直接沿用旧响度分布的 `scale_floor` 开训。
- 禁止修改 `model.py` 网络结构或把补零帧送入训练模式 BN。
- 禁止覆盖旧阶段 1 checkpoint，禁止在观测后改写 §5 预先固定的判据。

## 7. 交付与停点
- 准确净 diff（`git diff --name-status <base>..HEAD`）与最终训练配置快照。
- 单测计数、新数据管线体检统计（波形 dBFS 分位、复谱 RMS 分位、`scale_floor` 与 `silent_frame` 占比）。
- `70k` 训练全周期曲线摘要（每 `5k` 步各项分损失与验证指标）及 G0–G4 逐项判定表。
- 旧阶段 1 与新 `70k` 最佳权重的四类场景对照表、地铁 0–4 kHz 语谱图及试听清单。
- 单帧 ONNX 核验记录与最佳 checkpoint 路径。
- 列出全部妥协、风险与未验证边界。
- 完成后停下等待验收，不自行启动阶段 2 判别器微调。

## 8. 变更记录
- 2026-11-24：创建 V7-Loss-S1R 规格。承接 v2 实验 A 复盘（`capped_sq` 零塌缩但 `under_est_weight=1.1` 拉回压噪、旧管线限制可分性），定版新数据管线 `70k` 从零重训损失配置。
