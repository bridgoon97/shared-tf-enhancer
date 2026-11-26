---
title: "V7-Loss-S1：阶段1谐波混合损失接入与训练"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-11-19
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7-Loss-S1：阶段1谐波混合损失接入与训练
> [!abstract] 任务卡
> - **一句话任务**：接入阶段1谐波混合损失训练V7并验收高噪谐波与静音边界
> - **执行方**：内网 Agent
> - **基线**：训练仓当前 V7 分支（开工记录 HEAD）与 `shared_tf_enhancer_v7_hybridmap_2026-11-19.zip`
> - **允许改**：训练入口的损失接入、配置文件、评估脚本与诊断报告
> - **禁止改**：`model.py` 网络结构、输入通道约定、STFT（短时傅里叶变换）参数、target 构造与 `discriminators.py`
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
首版 `MappingSpectralLoss` 使用单窗 L2 复谱与幅度损失，未经过逆变换重合成。
高噪场景下 1.5–4 kHz 谐波相位不确定，L2 复谱项会压低谐波幅度。
4–8 kHz 走 32 带实掩码，无法旋转相位，对其算复谱误差会引发高频过抑制。
本轮替换为 `HarmonicHybridLoss`，先完成纯确定性阶段 1 训练与验收。
本轮不启用任何 GAN（生成对抗网络）判别器，阶段 2 待本轮验收通过后再单发规格。

## 1. 目标与终止条件
**目标**：验证 V7 混合头（0–4 kHz mapping 与 4–8 kHz mask）在 `HarmonicHybridLoss` 下能否抬升高噪 1–4 kHz 谐波清晰度，同时守住纯噪抑制、耳语保真与 4 kHz 频段衔接。

**终止条件**（同时满足）：
1. §5 预先固定的判据 G0–G4 全部通过，数值与语谱图证据写入独立报告。
2. 阶段 1 最佳权重与配置完整归档，供后续阶段 2 直接续训。
3. 改动按 §7 交付与停点提交，完成后停下等待验收，不自行启动阶段 2。

## 2. 执行边界
- **允许改**：引入 `shared_tf_enhancer_v7_hybridmap/losses.py` 与 `training.py`，更新训练与验证脚本中的损失配置。
- **禁止改**：`SharedTFEnhancerV7HybridMap` 模型定义、ERB（等效矩形带宽）矩阵、数据划分、输入标定与 target 生成。
- **数据等级**：PRIVATE local verification（内网训练与真机评估数据不出内网，只回传汇总指标与授权脱敏样段）。
- 开工先记录：仓库路径、分支名、起始 HEAD、工作树状态、关键文件行号、配置文件 SHA256、随机种子、GPU 型号与混合精度设置。
- 如果起始 HEAD 与本地预期不一致，先说明差异，不执行 `git reset`。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v7_hybridmap_2026-11-19.zip` | 交付压缩包 |
| 模型主干 | `SharedTFEnhancerV7HybridMap`（291,011 参数） | `model.py` |
| 对照基线 | 同数据、同训练步数的 `MappingSpectralLoss` 基线 | 现有 V7 基线 |
| 损失实现 | `HarmonicHybridLoss` 与 `HarmonicHybridLossConfig` | `losses.py` |
| 训练输入 | 参考麦加 VPU（语音拾取单元）双通道复谱 `[B,2,2,256,T]` | 现有数据加载器 |

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 同步代码包与单测校验
1. 解压 `shared_tf_enhancer_v7_hybridmap_2026-11-19.zip`，同步 `losses.py`、`training.py` 与 `test_losses.py`。
2. 运行单元测试：`python -m unittest shared_tf_enhancer_v7_hybridmap.test_model shared_tf_enhancer_v7_hybridmap.test_mapping shared_tf_enhancer_v7_hybridmap.test_losses -v`。
3. 记录通过项数。如果有任一项失败，停下回报。

### 4.2 开训前参数核对与数据体检
1. 核对数据管线的 STFT 参数。如果使用因果分帧，设 `center=False`。如果使用居中分帧，设 `center=True`。
2. 抽样统计训练集至少 500 条活跃语音的目标复谱 RMS（均方根），输出 P5、P50、P95 三个分位数。
3. 同步统计耳语子集目标复谱 RMS 的 P50。如果耳语 P50 低于默认值 `0.1`，就把 `scale_floor` 调至活跃 P50 的 `0.05` 至 `0.10` 倍并记录新值。
4. 核对 target 是否保留 0–4 kHz 完整谐波。如果前端已经抹除 target 谐波，停下回报。

### 4.3 固定阶段 1 损失与训练配方
接入 `HarmonicHybridLoss`，固定以下起步配置（除 `center` 与 `scale_floor` 外不私自改动权重）：

```python
cfg = HarmonicHybridLossConfig(
    center=False,              # 按 4.2 实测结果对齐数据管线
    scale_floor=0.1,           # 按 4.2 统计结果对齐耳语尺度
    low_complex_weight=0.35,   # 0-1.5 kHz 强复谱锚定
    mid_complex_weight=0.08,   # 1.5-4 kHz 弱复谱锚定
    high_complex_weight=0.0,   # 4-8 kHz 实掩码段关闭复谱项
    magnitude_weight=0.7,      # 300-3500 Hz 加权 1.5 倍平滑 L1
    under_est_weight=1.0,      # 首轮保持对称，不提前加重欠估
    phase_deriv_weight=0.15,   # 0-4 kHz 活跃区 GD 与 IF
    mr_mag_weight=0.6,         # iSTFT 后四组窗长多分辨率幅度
    mr_complex_weight=0.0,
)
```
以上配置以平滑 L1 与多分辨率重合成幅度为主导，兼顾低频相位锚定与 4–8 kHz 实掩码物理边界。

1. 训练批次裁成 `2–4 s` 等长片段，不传补零帧给训练期 BN（批归一化）。
2. 优化器使用 `AdamW`，起始学习率 `3e-4`、余弦退火至 `3e-5`、`weight_decay=1e-4`、`max_grad_norm=5.0`。
3. 保持数据划分、输入标定、总更新步数与 `MappingSpectralLoss` 基线一致。
4. 记录训练与验证曲线的各项分损失：`低频复谱`、`中频复谱`、`压缩幅度`、`相位导数`、`多分辨率幅度`。

### 4.4 阶段 1 评估与阶段 2 入口诊断
在验证集和分场景测试集上对比基线与阶段 1 最佳权重，分场景输出指标与语谱图：

1. **低信噪比场景**（`-5 dB`、`0 dB`、`5 dB`）：报告 PESQ、STOI、DNSMOS 与 1–4 kHz 语谱图谐波连续性。
2. **纯噪声与静音场景**：报告输出残留功率抑制深度，检查有无间歇漏噪或异常尖峰。
3. **耳语与弱语音场景**：检查弱语音是否出现截断或过度衰减。
4. **4 kHz 交界检查**：对比 bin 128 与 bin 129 两侧谱幅连续性，确认无断层。
5. **收敛平台判定**：列出最后 5 个验证周期的 `压缩幅度` 与 `多分辨率幅度` 数值及相邻相对降幅，判断模型是否达到阶段 2 切入条件。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测与开训体检通过 | `test_model`、`test_mapping`、`test_losses` 全过，且无 NaN/Inf | 停下排查，不开训 |
| G1 | 训练收敛稳定 | 连续 3 个验证周期 `压缩幅度` 与 `多分辨率幅度` 降幅均 `< 1%` | 延长步数或排查学习率后回报 |
| G2 | 纯噪与静音边界守住 | 纯噪声残留能量不劣于基线超过 `1.0 dB`，无异常尖峰 | 停下排查 `scale_floor` 与静音样本占比 |
| G3 | 4 kHz 交界与 OLA（重叠相加）正常 | 语谱图在 4 kHz 无明显能量断层，无帧率周期性嗡声 | 停下核对 `center` 与窗口定义 |
| G4 | 高噪谐波方向正向 | `-5` 至 `5 dB` 组 STOI 不降，且 PESQ 或 1–4 kHz 谐波清晰度优于基线 | 保留完整证据与试听样段，停下复盘，不进阶段 2 |

## 6. 明确禁止
- 禁止在本轮接入 `discriminators.py`、`HarmonicGANLoss` 或 `train_step_gan`。
- 禁止私自修改 `model.py` 主干宽度、块数、归一化类型或输出头定义。
- 禁止把含 padding 的变长批次送入训练模式 BN。
- 禁止为了凑指标在观测后改写 §5 预先固定的判据，或把 `under_est_weight` 偷偷调大于 `1.0`。
- 禁止跨随机样本传递 GRU（门控循环单元）隐状态。

## 7. 交付与停点
- 准确净 diff（`git diff --name-status <base>..HEAD`）与训练配置快照。
- 单测计数、开训体检统计（目标 RMS 分位、`center` 与 `scale_floor` 最终值）。
- 阶段 1 各项分损失曲线摘要与 G0–G4 逐项判定表。
- 分场景客观指标表、低信噪比语谱图对照及最佳 checkpoint 路径。
- 明确标注「是否满足进入阶段 2 微调的三条前提」（损失进平台、纯噪压稳、高噪仍发闷）。
- 列出全部妥协、风险与未验证边界。
- 完成后停下等验收，不领取或启动阶段 2 任务。

## 8. 变更记录
- 2026-11-19：创建 V7-Loss-S1 规格，固定阶段 1 确定性谐波损失接入、数据体检与验收判据。
