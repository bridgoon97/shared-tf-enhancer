---
title: "V7MagERB-2ch-4kMap-A3v2-50k：全频段Mapping与去噪感损失从零主训"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-12
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7MagERB-2ch-4kMap-A3v2-50k：全频段Mapping与去噪感损失从零主训
> [!abstract] 任务卡
> - **一句话任务**：用V7MagERB按n37规格配A3-v2损失从零训50k步，验全带Mapping
> - **执行方**：内网 Agent
> - **基线**：公开仓 `shared_tf_enhancer_v7_magerb`（`config_v7xl_4k_map.yaml`）、`n37` 2ch 管线与已修 `battery.py`
> - **允许改**：在独立目录 `runs/v7_magerb_2ch_4kmap_a3v2_50k` 新增损失封装、训练、评测与报告脚本
> - **禁止改**：`shared_tf_enhancer_v7_magerb/` 与 `shared_tf_enhancer_v7_hybridmap/` 源码、已修 `battery.py` 与历史归档
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7XL-2ch-A3-12k_高分辨窄带非对称过估与谐波去抖微调]] 实听验证与 `shared_tf_enhancer_v7_magerb` 架构演进。
人工实听确认 `A3@6k` 在实录序列上显著优于 `A2@6k`，是当前抑制谐波噪感最明显的一版，且未在无语音频点乱生谐波能量。
`A3@6k` 客观尚留三项劣化：`0–4 kHz` SI-SDR 降 `0.37/0.55 dB`、`snr_m5` STOI 降 `0.0062`、`subway_pure 3–8k P99` 反跳 `3.89 dB`。
本单跳过旧主干微调，直接切入修复 `-27 dB` 高频相消的 `V7MagERB` 全带 Mapping（`config_v7xl_4k_map.yaml`）。
叠加三处外科修正后的 `A3-v2` 损失，按 `n37` 主干规格从零跑满 `50k` 步。

## 1. 目标与终止条件
**目标**：以 `n37` 同规格 `V7 XL` 主干（2 通道 `[FB, VPU]`、单目标 `S_FB`）切换 `V7MagERB` 全频段 Mapping，并启用修正后的 `A3-v2` 损失从零训满 `50k` 步。
验证能否保留 `A3@6k` 的干净听感，并同步回收低频 SI-SDR、可懂度、高频纯噪 P99 与高频无相消收益。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 核验，完成仓内单测、与 `n37` 主干维度对齐、流式核验及 `A3-v2` 占比入窗。
2. 从零跑满 `50k` 步，每 `10k` 步存档评测，第 `10k` 步导出 `4` 条代表实录快听 wav。
3. 交付四方表、`8` 条实录试听、双语谱图与条件 ONNX（开放神经网络交换格式），按 §7 交付与停点 停下。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v7_magerb_2ch_4kmap_a3v2_50k` 新增 `A3-v2` 损失封装、训练、评测、试听与导出脚本及产物。
- **禁止改**：公开仓 `shared_tf_enhancer_v7_magerb/` 与 `shared_tf_enhancer_v7_hybridmap/` 源码、已修 `battery.py`、历史归档与训练数据管线。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录公开仓 commit SHA（安全哈希算法校验值）、`config_v7xl_4k_map.yaml` 与 `n37@50k` 维度比对结果。同步记录种子 `42`、GPU（图形处理器）型号、`fp32` 与有效 batch 口径。
- 通道序固定为 2 通道 `[FB, VPU]`（骨导语音拾取单元），参考麦 `reference_mic=0`（`FB`），严禁向训练模式 BN（批归一化）传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 模型架构 | `SharedTFEnhancerV7MagERB` + `config_v7xl_4k_map.yaml`（`4k` 全带 Mapping，`648,739` 折叠参数） | 公开仓 `shared_tf_enhancer_v7_magerb` |
| 主干对齐 | `dim=48, hidden_dim=32, freq_rank=352, channel_hidden=288, pattern=ABCD`（开工核对 `n37@50k` 快照） | `config_v7xl_4k_map.yaml` |
| 训练管线与目标 | 沿用 `n37` 2 通道 `[FB, VPU]` 训练集与原单目标 `S_FB`（暂不切 `S_SBM`），幅值模式 `mag_mode="exact"` | 内网 2 通道训练管线 |
| 损失配方 | `A3-v2`（`n37` 原生 5 项 + `1–8 kHz` 高分辨单边过估 + 分频单边时间粗糙度 + 预加重 SC + 加码静音防伪嘶声） | 本单 `loss_a3v2.py` |
| 评测与锚点 | `Pre1` 修复后的 `battery.py`，锚点为 `n37@50k`、`A2@6k`（`e5da38da`）与 `A3@6k` | 内网冻结评测批料 |

上表固定本单模型与训练边界。本单从零随机初始化，不加载旧权重，不切换 `S_SBM` 目标。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 核验 V7MagERB 基线、对齐 n37 维度并封装 A3-v2 损失（G0）
1. 在公开仓运行 `shared_tf_enhancer_v7_magerb` 全套 `28` 项单测，确认全过并记录日志至 `g0_pkg_tests.log`。
2. 核对 `config_v7xl_4k_map.yaml` 与内网归档 `n37@50k` 主干超参（`dim`、`hidden_dim`、`freq_rank`、`channel_hidden`、`pattern`、`residual_scale`），写入 `g0_arch_align.json`。如果 `n37@50k` 实际主干超参与该 YAML 不一致，就停下回报，不开训。
3. 实例化 `SharedTFEnhancerV7MagERB`，执行 `15` 帧逐帧流式等价核验（`mag_mode="exact"`），断言输出与状态最大绝对误差均 `< 1e-5`。
4. 在 `runs/v7_magerb_2ch_4kmap_a3v2_50k/loss_a3v2.py` 封装 `A3v2FullMapLoss`，相对 `A3` 仅做三处外科修正，并加前 `2000` 步线性预热：

```python
# 保留 n37 安全垫与原生 5 项：low_complex=0.35, mid_complex=0.08, high_complex=0.0,
# magnitude=0.7, phase_deriv=0.15 (0-4 kHz), mr_mag=0.6；harmonic_band_weight=1.0, valley_over_est=1.0

# 修正 1（护低频 0-1 kHz SI-SDR）：
# hr_over (n_fft=1024/2048 单边过估) 分频权重 w_band：0-1 kHz 归 0.0，1-4 kHz 设 1.5，4-8 kHz 设 1.2
# l_rough (0-4 kHz 单边二阶时间粗糙度) 分频权重：0-1 kHz 设 0.25，1-4 kHz 设 1.0
# mid_over_topk 保持 1.5-4 kHz 活跃区 Top-K(1%)，mid_over_topk_weight=0.05

# 修正 2（保 snr_m5 STOI）：
# hr_over_weight=0.45，roughness_weight=0.35（由 0.50 回调），pre_mr_sc_weight=0.25（pre_emp=0.97）

# 修正 3（拉回 3-8 kHz 纯噪 P99，仅作用在 silent_frame）：
# silent_frame_over_est_weight=1.6（由 1.4 提至 1.6），leak_topk_weight=0.10（由 0.06 提至 0.10）

# 从零训练稳定预热：新增三类（hr_over+mid_topk、l_rough、pre_mr_sc）在前 2000 步乘 ramp = min(1.0, step / 2000)
```

把 `0–1 kHz` 高分辨过估权重归零可消除单边削峰对低频主能量与 SI-SDR（尺度不变信噪比失真比）的损伤。
下调粗糙度权重并加码静音防伪嘶声，可在保留 `A3` 去噪感优势的同时修复 STOI（短时客观可懂度）与纯噪 P99。
前 `2000` 步线性预热与学习率同步，防止随机初始化初期过压尚未成形的语音谐波。

5. 运行四项前置单测并写入 `g0_loss_test.log`：
   - **低频零梯度断言**：仅扰动预测复谱 `0–1 kHz` 过估，断言 `l_hr_over` 及其对 `0–1 kHz` 的梯度精确为 `0.0`。
   - **单边过估与去抖断言**：`|Y| <= |S|` 时 `l_hr_over == 0.0`，干净快速起音 `S` 时 `l_rough == 0.0`，`2 kHz` 峰肩加噪与帧间抖动时两项均大于 `0`。
   - **随机首步稳定断言**：在 `SharedTFEnhancerV7MagERB` 随机初始化首步（`ramp=0.0` 与 `ramp=1.0` 两档）跑混合 batch 前反向，断言零 NaN 且裁剪前梯度范数 `< 100`。
   - **满权占比入窗核查**：在 `n37@50k` 预测谱与 `1` 批 `subway_mix` 上以 `ramp=1.0` 核查加权占比：过估总项在 `8%–25%`，`l_rough` 在 `5%–15%`，`pre_mr_sc` 在 `6%–20%`，三类合计在 `20%–45%`。如果越窗，就停下回报复标定权重，不开训。

### 4.2 从零运行 50k 步主训与第 10k 步快检
1. 从 `seed=42` 随机初始化 `SharedTFEnhancerV7MagERB`，严禁加载任何旧权重。
2. 参数更新器固定 `AdamW`（`weight_decay=1e-4`、`max_grad_norm=5.0`）。学习率前 `2000` 步由 `1e-5` 线性预热至 `3e-4`，后 `48000` 步余弦退火至 `1e-5`，跑满 `50k` 步。
3. 沿用 `n37` 2 通道训练管线、`fp32` 与同口径有效 batch，每 `10k` 步存档（`10k/20k/30k/40k/50k` 共 5 点），存档严格包含 `V7MagERB` 三字段契约（`architecture="V7MagERB"`、`config`、`model`）。
4. **第 `10k` 步护栏与快听**：核查 `subway_mix` 与 `pure` 指标。如果出现 NaN、Inf 或 `subway_pure ratio_2k > -60.0 dB` 真实发散，就立即暂停并回报。护栏通过时不停训，同步用 `step_10000` 导出 `4` 条代表实录快听 wav 至 `audio_10k_preview/`。

### 4.3 四方拆账、实录试听与条件 ONNX 核验
1. 在 `5` 个存档点用修复后的 `battery.py` 计算常规指标与专项症状指标：`hr2048_over_db`、`harmonic_rough_excess`、`1.5–4 kHz over_ref_ratio`、`4–8 kHz` 对 `S_FB` 压缩幅度误差与电平比、80 维 Log-Mel L1、`subway_pure ratio_2k` 与 `3–8 kHz P99`。
2. 从 `30k/40k/50k` 选综合最佳 checkpoint（记录 SHA256），输出 `n37@50k`、`A2@6k`、`A3@6k` 与 `V7MagERB-4kMap` 四方并排表。
3. 复用同 `8` 条实录样本，导出 `n37@50k`、`A3@6k` 与 `V7MagERB-4kMap` 三方响度对齐试听 wav，并导出 `2048` 点 `0–4 kHz` 高分辨窄带语谱图与 `0–8 kHz` 全带语谱图。
4. 如果 §5 预先固定的判据 G0–G3 全过，就执行 `eval()`、`fold_bn()` 与单帧 ONNX 导出。核对 `648,739` 折叠参数及 `31` 帧 ORT（开放神经网络运行时）误差 `< 1e-5`。如果未全过，就不导出交付图。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、对齐、流式与占比入窗 | 仓内 `28` 项单测过，维度对齐 `n37`，`15` 帧流式误差 `< 1e-5`，四项损失单测过且占比四窗全入窗 | 停下排查对齐或回报复标定，不开训 |
| G1 | 保留 A3 去噪感核心收益 | 最佳点在 `subway_mix` 与 `snr_m5` 的 `hr2048_over_db` 较 `n37@50k` 降 `>= 4.0 dB`，`harmonic_rough_excess` 降 `>= 25%`，`1.5–4 kHz over_ref_ratio` 降 `>= 45%` | 保留曲线并停下复盘 `hr_over` 与 `l_rough` 权重 |
| G2 | 修复低频损伤并兑现高频无相消 | `0–4 kHz` SI-SDR 相对 `n37@50k` 降幅 `<= 0.25 dB`，`4–8 kHz` 对 `S_FB` 压缩幅度误差优于 `n37@50k` | 拆账 `0–1.5 / 1.5–4 / 4–8 kHz` 定位失分频段 |
| G3 | 修复可懂度与纯噪 P99 双守线 | `subway_mix` 与 `snr_m5` STOI 相对 `n37@50k` 降幅 `<= 0.004`，`subway_pure ratio_2k <= -88.0 dB` 且 `3–8 kHz P99 <= -38.0 dB` | 标记最佳折中存档点并停下复盘静音压噪剂量 |
| G4 | 交付完整与条件 ONNX 核验 | 产出 `10k–50k` 曲线、四方表、`10k` 与终点试听包及双语谱图。若 G0–G3 全过，ONNX 为 `648,739` 折叠参数且 `31` 帧 ORT 误差 `< 1e-5` | 补齐缺失产物或排查导出脚本后停下等验收 |

上述判据在观测前冻结，不得根据训练曲线事后修改阈值。

## 6. 明确禁止
- 禁止修改公开仓 `shared_tf_enhancer_v7_magerb/` 或 `shared_tf_enhancer_v7_hybridmap/` 源码。
- 禁止加载 `n37@50k` 或任何旧 checkpoint 初始化，必须从零随机初始化。
- 禁止切换 `S_SBM` 目标、接入 `FF` 通道、开启 `abs_log_mel` 或开启判别器（GAN）。
- 禁止对 `hr_over` 在 `0–1 kHz` 设置大于 `0.0` 的权重，禁止跳过前 `2000` 步新增项预热。
- 禁止覆盖历史归档或在未达 G0–G3 时产出最终交付 ONNX。

## 7. 交付与停点
- 公开仓 commit SHA、`g0_pkg_tests.log`、`g0_arch_align.json`、`g0_loss_test.log` 及最佳权重 SHA256。
- `10k–50k` 全量曲线与 `n37@50k`、`A2@6k`、`A3@6k`、`V7MagERB-4kMap` 四方并排总表（含分频拆账）。
- `audio_10k_preview/` 与终点 `8` 条实录三方试听 wav 清单，以及 `2048` 点窄带与 `0–8 kHz` 全带语谱图路径。
- §5 预先固定的判据 G0–G4 逐条判定与条件 ONNX 导出核验记录。
- 完成后停下等人工盲听与验收，不自行改参重训或启动下一任务。

## 8. 变更记录
- 2026-12-12：创建 V7MagERB-2ch-4kMap-A3v2-50k 规格。承接 `A3@6k` 实听验证突破，跳过旧主干微调，直接切入 `V7MagERB` 全频段 Mapping 并叠加三处外科修正后的 `A3-v2` 损失从零训满 `50k` 步。
