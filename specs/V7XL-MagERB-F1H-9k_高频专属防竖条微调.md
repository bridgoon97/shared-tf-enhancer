---
title: "V7XL-MagERB-F1H-9k：clean MagERB@60k 高频专属防竖条微调"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-14
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7XL-MagERB-F1H-9k：clean MagERB@60k 高频专属防竖条微调
> [!abstract] 任务卡
> - **一句话任务**：在clean MagERB@60k上微调9k步，仅对4-8 kHz加防竖条约束，守住0-4 kHz全线优势
> - **执行方**：内网 Agent
> - **基线**：内网归档 `clean MagERB@60k` 权重与公开仓 `shared_tf_enhancer_v7_magerb`（`9e937d4`）
> - **允许改**：在独立目录 `runs/v7xl_magerb_f1h_9k` 新增高频专属损失、微调、诊断与报告脚本
> - **禁止改**：`shared_tf_enhancer_v7_magerb/` 源码、`V7 XL` 主干结构、训练数据管线与起点权重原件
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 `V7XL-MagERB-F1-15k` 实测结果与 `clean MagERB@60k` 分频拆账。
实测证实两项关键结论：
1. `clean MagERB@60k` 在 `0–4 kHz` 四个测试组全线超越 `n37@50k`（`snr_m5 +0.35 dB`、`subway_mix +0.34 dB`），且 `subway_mix` 短时客观可懂度（STOI）领先 `+0.0107`（`0.8498 vs 0.8391`）。
2. 上一轮 `F1-15k` 验证防竖条损失可在 `9k` 步把 `4–8 kHz` 停顿竖条压降 `7.98–12.31 dB` 且不伤活跃清辅音，但因惩罚全带生效导致 `0–4 kHz` STOI 回落 `0.0066–0.0070`。

本单把 `0–4 kHz` 损失完全锁回纯 S1B 对称配置，仅在 `4–8 kHz` 启用防竖条四件套，从 `clean MagERB@60k` 微调 `9k` 步。

## 1. 目标与终止条件
**目标**：保持 `clean MagERB@60k` 结构与无风噪数据管线不变，通过高频专属防竖条损失，在守住 `0–4 kHz` 全部尺度不变信噪比失真比（SI-SDR）与 STOI 领先优势的前提下，压净 `4–8 kHz` 非语音竖条并观察全带 SI-SDR 回升幅度。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 前置核验，完成起点复现、`0–4 kHz` 零泄漏断言与高频竖条单测。
2. 从 `clean MagERB@60k` 跑满 `9k` 步，每 `3k` 步输出全口径、分频 `0–4 kHz` 与高频竖条专项指标。
3. 交付三方并排表、`8` 条实录试听包与 `3–8 kHz` 放大语谱图，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v7xl_magerb_f1h_9k` 新增高频专属损失封装、微调、诊断、试听与报告产物。
- **禁止改**：公开仓 `shared_tf_enhancer_v7_magerb/` 源码、网络结构、数据管线、`clean MagERB@60k`、`n37@50k` 与 `F1-15k` 归档。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：仓库路径、公开仓 commit SHA（安全哈希算法校验值）、`clean MagERB@60k` 权重路径与 SHA256、种子（`42`）、图形处理器（GPU）型号、精度（`fp32`）与有效 batch 口径。
- 通道序固定为 2 通道 `[FB, VPU]`（耳内反馈麦与骨导语音拾取单元），严禁向训练模式批归一化（BN）传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 模型与起点权重 | 内网归档 `clean MagERB@60k`（`V7 XL + MagERB 4k mask`，主干零改动） | 内网 `clean MagERB` 归档 |
| 训练管线与目标 | 沿用 `clean MagERB` 无风噪 2 通道 `normal` 训练集与目标 `S_FB` | 内网 2 通道训练管线 |
| `0–4 kHz` 损失 | 100% 锁回原 S1B 对称损失（护估与过估均为 `1.0`，零新增项） | 原 S1B 极简损失 |
| `4–8 kHz` 损失 | 仅作用于 `bin 128–255` 的静音过估、局部谷底、尖峰 Top-K、轻度线性幅度与时间差分 | 本单 `loss_f1h.py` |
| 对照锚点 | 同批料 `clean MagERB@60k`（`0k` 复现）与 `n37@50k` | 内网冻结评测批料 |

上表固定单变量边界。本单不接入风噪数据，不改网络结构，不切 `5 kHz` 或 `mag_map`，不导出单帧开放神经网络交换格式（ONNX）。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的微调与测量无效。

### 4.1 复现起点权重并封装高频专属损失（G0）
1. 加载 `clean MagERB@60k` 权重，在冻结评测批料上复测 `0k` 全带与 `0–4 kHz` 指标，写入 `g0_baseline_repro.json`。
2. 在 `runs/v7xl_magerb_f1h_9k/loss_f1h.py` 封装 `MagERBHighOnlyAntiStripeLoss`，固定全部基础锚点与安全垫：
   - 安全垫：`center=False`、`scale_floor=0.0092`、`pure_noise_scale=0.1112`、`power_epsilon=1e-3`、`charbonnier_eps=2e-3`。
   - 原生锚点：`low_complex_weight=0.35`、`mid_complex_weight=0.08`、`high_complex_weight=0.0`、`magnitude_weight=0.7`、`harmonic_band_weight=1.5`、`high_band_weight=1.0`、`phase_deriv_weight=0.15`、`mr_mag_weight=0.6`。
   - 护估锁死：`under_est_weight=1.0`、`high_under_est_weight=1.0`。
3. 严格按频段隔离新增项，确保 `0–4 kHz`（`bin 0..127`）无任何额外惩罚：

```python
# 0-4 kHz（bin 0..127）：严格保持纯 S1B 对称权重
#   silent_over_est_low = 1.0, valley_over_est_low = 1.0
#   lin_mag、leak_topk、delta_t 均不作用于 bin 0..127；delta_f 全带为 0.0

# 4-8 kHz（bin 128..255）：独占防竖条四件套
# 1) 静音帧高频过估（silent_frame_rel_db = -45.0）：
#    在 silent_frame & (pm > tm) 的 bin 128..255 上，asym 设为 2.2
# 2) 高频逐帧局部谷底过估：
#    仅在 bin 128..255 联合全句 -40 dB 与当前帧 4-8 kHz 峰值 -22 dB 划出 high_local_valley，
#    在 high_local_valley & (pm > tm) 上，asym 设为 2.5
# 3) 高频静音稀疏尖峰 Top-K（逐字复用 losses.py 有界线性幅度公式，仅切片 bin 128..255）：
#    leak_topk_high_weight = 0.12, leak_topk_ratio = 0.03, leak_cap = 1.0
# 4) 仅 4-8 kHz 轻度线性幅度 + 时间轴一阶压缩幅度差分：
#    lin_mag_high_weight = 0.05（对 bin 128..255 乘 asym[:, 128:, :] 后取均值）
#    delta_t_high_weight = 0.10（仅对 pm[:, 128:, 1:] - pm[:, 128:, :-1] 与目标差分算距离）
```

上述公式把全部防竖条梯度隔离在 `4–8 kHz` 切片内，避免时间差分与谷底过估拖累 `0–4 kHz` 语音清晰度与 STOI。

4. 运行三项前置单测并写入 `g0_loss_test.log`：
   - **低频零泄漏断言**：构造仅在 `0–4 kHz` 存在预测误差、`4–8 kHz` 预测精确等于目标的批次，断言本单损失值与预测梯度和原纯 S1B 损失的最大绝对差均 `< 1e-6`。
   - **高频竖条梯度增益断言**：构造在静音帧 `4–8 kHz` 含 `1%` 面积竖条的合成样本，断言本单损失在竖条位置的预测梯度范数为原 S1B 损失的 `>= 3.0` 倍且零 NaN。
   - **全批数值安全断言**：在含纯噪与语音的 1 批样本上跑前向与反向，断言零 NaN 且裁剪前梯度范数 `< 100`。

### 4.2 从 clean MagERB@60k 微调 9k 步与第 3k 步早期护栏
1. 加载 `clean MagERB@60k` 权重，重置 `AdamW` 状态（`weight_decay=1e-4`、`max_grad_norm=5.0`）。
2. 固定学习率日程：前 `500` 步由 `1e-5` 线性预热至 `1e-4`，后 `8500` 步余弦退火至 `1e-5`，跑满 `9k` 步。
3. 固定种子 `42`、`fp32` 与同口径有效 batch（全局 `128`），每 `3k` 步存档（`3k / 6k / 9k` 共 3 点）。
4. **第 `3k` 步早期护栏**：核查 `subway_mix STOI` 与 `0–4 kHz SI-SDR`。
   - 如果 `subway_mix STOI` 相对 `0k` 下降超过 `0.008`，或 `0–4 kHz SI-SDR` 下降超过 `0.25 dB`，或出现 NaN 与 Inf，就立即暂停并回报。

### 4.3 全口径拆账、高频竖条专项与实录试听
1. 在 `0k / 3k / 6k / 9k` 全部 `4` 个节点计算常规全带指标、`0–4 kHz` 带内 SI-SDR 与四项高频专项指标：
   - **纯噪高频竖条**：`pure` 与 `subway_pure` 的 `4–8 kHz` P99 功率（dB）、`pure` 输出功率与 `subway_pure ratio_2k`。
   - **句间停顿高频竖条**：`subway_mix` 与 `snr_m5` 的 `silent_frame` 停顿帧 `4–8 kHz` P99 功率（dB）。
   - **高频语音帧局部谷底**：`subway_mix` 与 `snr_m5` 的 `4–8 kHz` `valley_leak_db`（同步记录 `0–4 kHz` 供观测）。
   - **真清辅音守底线**：`subway_mix` 与 `snr_m5` 的 `4–8 kHz` 活跃清辅音欠压（dB）。
2. 从 `3k / 6k / 9k` 选出综合最佳 checkpoint（记录 SHA256），输出 `n37@50k`、`clean MagERB@60k` 与 `F1H` 最佳权重三方并排表（含全带与 `0–4 kHz` 两套 SI-SDR）。
3. 复用同 `8` 条实录低信噪比（SNR）与含非语音高频突发噪声样本，导出三方试听 wav。
4. 导出 `3–8 kHz` 放大与 `0–8 kHz` 全带两组语谱图，重点核查非语音竖条消除情况与真清辅音保真度。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 起点复现、低频零泄漏与单测 | `0k` 复测差 `< 1e-3`，`0–4 kHz` 与纯 S1B 损失及梯度差 `< 1e-6`，高频竖条梯度增益 `>= 3.0` 倍且零 NaN | 停下排查损失切片公式，不开训 |
| G1 | `4–8 kHz` 非语音竖条压制 | 最佳点 `pure` 与 `subway_pure` 的 `4–8 kHz` P99 相对 `0k` 下降 `>= 3.0 dB`，停顿帧 P99 下降 `>= 2.5 dB`，`ratio_2k <= -87.0 dB` 且不劣于 `0k` | 保留轨迹并复盘高频权重或 `leak_topk_high` |
| G2 | `4–8 kHz` 语音帧局部谷底干净度 | `subway_mix` 与 `snr_m5` 的 `4–8 kHz` `valley_leak_db` 相对 `0k` 下降 `>= 2.0 dB` | 记录差值并停下复盘高频谷底权重 |
| G3 | 守住 `0–4 kHz` 领先与真清辅音 | `subway_mix` 与 `snr_m5` STOI 相对 `0k` 降幅 `<= 0.003` 且 `subway_mix STOI >= 0.846`。`0–4 kHz` SI-SDR 相对 `0k` 降幅 `<= 0.15 dB` 且高于 `n37@50k`。`4–8 kHz` 活跃欠压增幅 `<= 2.0 dB` | 标记最佳折中点并回报，排查 MR-STFT 跨带回传影响 |
| G4 | 全带 SI-SDR 观测与交付完整 | 产出 `0k–9k` 轨迹、三方并排表（含全带与 `0–4 kHz` SI-SDR）、`8` 条试听与 `3–8 kHz` 语谱图，给出固化本损失或试验 `mag_map` 的结论 | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据微调曲线事后修改阈值。

## 6. 明确禁止
- 禁止修改 `shared_tf_enhancer_v7_magerb/` 源码、`V7 XL` 主干结构、分频点（保持 `4 kHz`）或新增任何模型参数。
- 禁止向 `0–4 kHz` 施加静音过估、谷底过估、线性幅度、尖峰 Top-K 或时间差分。
- 禁止开启频率轴差分（`delta_f`）、判别器（GAN）或把 `under_est_weight`、`high_under_est_weight` 调大于 `1.0`。
- 禁止混入风噪数据、修改训练管线、覆盖 `clean MagERB@60k` 原件或擅自延长训练超过 `9k` 步。

## 7. 交付与停点
- 公开仓 commit SHA、`clean MagERB@60k` 与最佳权重 SHA256、`g0_baseline_repro.json` 及 `g0_loss_test.log`。
- `0k–9k` 全部 `4` 个节点的常规指标、`0–4 kHz` 带内 SI-SDR 与四项高频专项指标表，以及 `n37@50k`、`clean MagERB@60k`、`F1H` 三方并排表。
- 同 `8` 条实录样本的三方试听 wav 清单，以及 `3–8 kHz` 放大与 `0–8 kHz` 全带语谱图。
- §5 预先固定的判据 G0–G4 逐条判定，以及固化本损失作为 `MagERB` 默认损失的建议。完成后停下等验收。

## 8. 变更记录
- 2026-12-14：创建 V7XL-MagERB-F1H-9k 规格。基于 `clean MagERB@60k` 在 `0–4 kHz` 全线超越 `n37@50k`（`+0.34–0.35 dB`）且 STOI 领先 `+0.0107` 的实测结果，将 `F1` 防竖条约束严格隔离至 `4–8 kHz`，在 `clean MagERB@60k` 上微调 `9k` 步验证零伤低频与压净高频竖条。
