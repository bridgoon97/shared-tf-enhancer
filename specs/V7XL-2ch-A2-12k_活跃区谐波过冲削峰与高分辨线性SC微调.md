---
title: "V7XL-2ch-A2-12k：活跃区谐波过冲削峰与高分辨线性SC微调"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-10
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7XL-2ch-A2-12k：活跃区谐波过冲削峰与高分辨线性SC微调
> [!abstract] 任务卡
> - **一句话任务**：从n37微调12k步，加活跃区单边过冲削峰与预加重线性SC，压制金属谐波
> - **执行方**：内网 Agent
> - **基线**：内网归档 2 通道 `n37@50k`（`V7 XL` 主干）与公开仓 `shared_tf_enhancer_v7_hybridmap`
> - **允许改**：在独立目录 `runs/v7xl_2ch_a2_12k` 新增损失封装、微调、诊断与报告脚本
> - **禁止改**：`shared_tf_enhancer_v7_hybridmap/`、`shared_tf_enhancer_v7_magerb/` 与 `n37@50k`、`F1@9k`、`A1@3k` 原件
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7XL-2ch-A1-15k_谱包络对齐与去相位收缩微调]] 的 `3k` 步实听止损结论。
`A1@3k` 用绝对 Log-Mel 强抬 `1.5–4 kHz` 能量，虽把 Log-Mel L1 压低 `4.04`，但实听长出噪声状谐波，且 `1.5 kHz` 以上底噪变强。
人工复听确认金属声主因：Mapping 生成的部分谐波能量高于原始输入与真实语音。
本轮放弃 Log-Mel 强抬能量，回到 `n37@50k` 锚点。
在锚点上叠加「活跃区单边线性过冲削峰」与「预加重高分辨率线性 SC（谱收敛）」两项约束。
结果同步用于 `V7MagERB` 全带 Mapping 防过冲验证。

## 1. 目标与终止条件
**目标**：保持 `n37@50k` 主干与原生复谱锚点不变，专按 `0–4 kHz` 活跃谐波过冲尖刺。
验证该组合能否压低金属声，且不抬高 `1.5 kHz` 以上底噪与噪声状谐波。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 核验，完成起点复现、单边过冲断言、输入上界断言与子项占比入窗检查。
2. 从 `n37@50k` 跑满 `12k` 步，每 `3k` 步存档与评测，且第 `3k` 步同步导出 `4` 条代表实录快听 wav。
3. 交付四方并排表、同 `8` 条实录试听与单帧元音过冲切片图，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v7xl_2ch_a2_12k` 新增损失封装、训练、诊断、试听与报告产物。
- **禁止改**：公开仓 `shared_tf_enhancer_v7_hybridmap/`、`shared_tf_enhancer_v7_magerb/` 源码、`n37@50k`、`F1@9k`、`A1@3k` 归档与数据管线。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录仓库路径、commit SHA（安全哈希算法校验值）与 `n37@50k` 权重 SHA256。同步记录种子 `42`、GPU（图形处理器）型号、`fp32` 与有效 batch 口径。
- 通道序固定为 2 通道 `[FB, VPU]`（骨导语音拾取单元），严禁向训练模式 BN（批归一化）传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 模型与起点权重 | `n37@50k`（2 通道 `V7 XL` 原生主干，不从 `F1` 或 `A1` 续训） | 内网 `n37@50k` 归档 |
| 训练管线与目标 | 沿用 `n37` 2 通道训练集、单目标 `S_FB` 与输入参考麦 `noisy_FB` | 内网 2 通道训练管线 |
| A2 损失封装 | `n37` 原生 5 项锚点 + 活跃区单边过冲削峰 + 预加重高分辨线性 SC | 本单 `loss_a2.py` |
| 对照锚点 | 同批料 `n37@50k`、`F1@9k`（`4ed10238`）、`A1@3k`（`8d272eae`）与 `S_FB` | 内网冻结评测批料 |

上表固定单变量边界。本单不改网络结构，不加 Log-Mel 损失，不导出单帧 ONNX（开放神经网络交换格式）。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的微调与测量无效。

### 4.1 复现起点并封装 A2 防过冲损失模块（G0）
1. 加载 `n37@50k` 权重，复测冻结批料 `0k` 起点并写入 `g0_baseline_repro.json`。
2. 在 `runs/v7xl_2ch_a2_12k/loss_a2.py` 封装 `A2OvershootCleanLoss`，完整保留 `n37` 数值安全垫与原生 5 项复谱锚点：
   - 安全垫：`center=False`、`scale_floor=0.0092`、`pure_noise_scale=0.1112`、`power_epsilon=1e-3`、`charbonnier_eps=2e-3`。
   - 原生 5 项：`low_complex_weight=0.35`、`mid_complex_weight=0.08`、`high_complex_weight=0.0`、`magnitude_weight=0.7`、`phase_deriv_weight=0.15`（`0–4 kHz`）、`mr_mag_weight=0.6`。
   - 取消人为拉尖：`harmonic_band_weight=1.0`、`high_band_weight=1.0`、`valley_over_est_weight=1.0`、`under_est_weight=1.0`、`high_under_est_weight=1.0`。
   - 静音防伪嘶声（仅作用于 `silent_frame`）：`silent_frame_over_est_weight=1.4`、`leak_topk_weight=0.06`（`ratio=0.03, cap=1.0`）。
3. 显式加入 1+2 组合（`noisy_fb_n = noisy_fb / scale`，与 `pred_n`、`ref_n` 同无量纲尺度）：

```python
# 组合 1：0-4 kHz 活跃区单边线性过冲削峰 + Top-K(3%) + 物理输入上界 max(|S|, |X_FB|)
act_low = active[:, :128, :].to(dtype)
over_ref = F.relu(pm_lin[:, :128, :] - tm_lin[:, :128, :]) * act_low
l_over_mean = self._distance(over_ref).mean()

flat_over = over_ref.flatten(1)
k = max(1, int(math.ceil(flat_over.shape[1] * 0.03)))
topk_over = torch.topk(flat_over, k=k, dim=1, sorted=False).values
l_over_topk = (self._distance(topk_over) + 0.5 * topk_over.square() / (1.0 + topk_over)).mean()

upper_lin = torch.maximum(tm_lin[:, :128, :], xm_lin[:, :128, :])
over_in = F.relu(pm_lin[:, :128, :] - upper_lin) * act_low
l_over_bound = (self._distance(over_in) + 0.5 * over_in.square() / (1.0 + over_in)).mean()
# 权重：active_over_mean_weight=0.25，active_over_topk_weight=0.12，active_over_bound_weight=0.30

# 组合 2：预加重高分辨率窄带线性 SC（n_fft=1024/2048，纯噪分母 clamp_min(1.0)）
pw_pre = pred_wav[:, 1:] - 0.97 * pred_wav[:, :-1]
rw_pre = ref_wav[:, 1:] - 0.97 * ref_wav[:, :-1]
# 仅在 (1024, 256, 960) 与 (2048, 512, 1920) 计算线性幅度 SC，按 G0 实测复标定权重 pre_mr_sc_weight=0.35（占 10.48%）
```

上述两项只在活跃谐波超标过冲或高分辨窄带线性偏离时施压。
单边过冲项在预测低于目标时梯度为零，不会强抬弱区噪声。
上界取目标与原始输入的较大值，合法补偿佩戴衰减零受罚。

4. 运行三项前置单测并写入 `g0_loss_test.log`：
   - **单边过冲断言**：输入 `|Y| <= |S|` 时断言 `l_over_mean == 0.0` 与 `l_over_topk == 0.0`。单根谐波过冲 `+6 dB` 时断言值大于 `0` 且梯度指向压低该频点。
   - **输入上界断言**：构造 `|X_FB| < |Y| <= |S|` 时断言 `l_over_bound == 0.0`。构造 `|Y| > max(|S|, |X_FB|)` 时断言 `l_over_bound > 0`。
   - **纯噪与占比核查**：混合 batch 前反向零 NaN，裁剪前梯度范数 `< 100`。在 `1` 批 `subway_mix` 上核查加权占比：`active_over` 三项合计在 `8%–35%`，`pre_mr_sc` 在 `8%–35%`，两类合计在 `20%–55%`。如果越窗，就停下回报重标定权重，不开训。

### 4.2 从 n37@50k 微调 12k 步与第 3k 步早期快检
1. 加载 `n37@50k` 权重，重置 `AdamW` 参数更新器（`weight_decay=1e-4`、`max_grad_norm=5.0`）。
2. 固定学习率日程：前 `500` 步由 `1e-5` 线性预热至 `1e-4`，后 `11500` 步余弦退火至 `1e-5`，跑满 `12k` 步。
3. 固定种子 `42`、`fp32` 与 `n37` 同口径有效 batch，每 `3k` 步存档（`3k/6k/9k/12k` 共 4 点）。
4. **第 `3k` 步护栏与快听导出**：核查 `subway_mix` 的 STOI（短时客观可懂度）、SI-SDR（尺度不变信噪比失真比）与 `subway_pure ratio_2k`。
   - 如果出现 NaN、Inf，`subway_mix STOI` 相对 `0k` 降超 `0.008`，或 `ratio_2k > -84.0 dB`，就立即暂停并回报。
   - 护栏通过时不停训，同步用 `step_3000` 导出 `4` 条代表实录快听 wav 写入 `audio_3k_preview/`。

### 4.3 过冲专项量化、四方对比与切片交付
1. 在 `0k` 与 `4` 个存档点计算常规全口径指标，并新增三项谐波过冲量化指标（`subway_mix` 与 `snr_m5` 的 `0–4 kHz` 活跃区）：
   - **`over_ref_ratio`**：`|Y| > 1.41 * |S|`（超 `+3 dB`）的活跃频点占比（%）。
   - **`active_over_ref_p95_db`**：正过冲频点 `20 * log10(|Y| / |S|)` 的 P95 分位值（dB）。
   - **`over_input_ratio`**：`|Y| > 1.25 * max(|S|, |X_FB|)`（超物理上界 `+2 dB`）的活跃频点占比（%）。
2. 同步统计 `0–1.5 kHz` 与 `1.5–4 kHz` 峰谷比相对 `S_FB` 偏移、80 维 Log-Mel L1、以及 `pure` / `subway_pure` 的 `ratio_2k` 与 `3–8 kHz` P99。
3. 从 `6k/9k/12k` 选最佳权重（记录 SHA256），输出 `n37@50k`、`F1@9k`、`A1@3k` 与 `A2` 四方并排表。
4. 导出同 `8` 条实录的响度对齐试听 wav（`n37@50k` vs `A2`）。复用 `4` 帧强元音切片叠加 `S_FB`、`X_FB`、`n37@50k` 与 `A2` 曲线，标出削峰位置。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 起点复现、断言与占比入窗 | `0k` 复现差 `< 1e-3`，单边与上界断言全过，`active_over` 与 `pre_mr_sc` 各占 `8%–35%` 且合计 `20%–55%` | 停下排查实现或回报重标定，不开训 |
| G1 | 活跃谐波过冲压降 | 最佳点在 `subway_mix` 与 `snr_m5` 的 `over_ref_ratio` 与 `over_input_ratio` 较 `n37@50k` 降 `>= 30%`，`active_over_ref_p95_db` 降 `>= 1.0 dB` | 保留曲线并停下复盘削峰与上界权重 |
| G2 | 峰谷自然且不抬噪 | `0–1.5 kHz` 与 `1.5–4 kHz` 峰谷正偏移小于 `F1@9k` 且不劣于 `n37@50k`，Log-Mel L1 不劣于 `n37@50k` | 核对元音切片图定位残余过冲频段 |
| G3 | 可懂度与纯噪双守线 | `subway_mix` 与 `snr_m5` STOI 相对 `n37@50k` 降幅 `<= 0.005`，`0–4 kHz` SI-SDR 降幅 `<= 0.20 dB`，`subway_pure ratio_2k <= -86.0 dB` 且 `3–8 kHz` P99 不劣于 `n37@50k` | 标记最佳折中点并停下复盘权重配平 |
| G4 | 交付完整与全带 Mapping 结论 | 产出 `0k–12k` 曲线、四方表、`8` 条实录试听与含 `X_FB` 的元音切片图，给出是否迁入 `V7MagERB` 全带 Mapping 的结论 | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据训练曲线事后修改阈值。

## 6. 明确禁止
- 禁止改动 `V7 XL` 主干结构或修改公开仓源码。
- 禁止启用 `abs_log_mel`、`valley_over_est_weight > 1.0`、把 `mid_complex_weight` 归零或把 `under_est_weight` 调大于 `1.0`。
- 禁止用无保护的 `|X_FB|` 替代 `max(|S_FB|, |X_FB|)` 作为物理上界。
- 禁止从 `F1@9k` 或 `A1@3k` 续训，禁止开启判别器（GAN）。
- 禁止覆盖历史归档，禁止擅自启动 `V7MagERB` 从零主训。

## 7. 交付与停点
- 公开仓 commit SHA、`n37@50k` 与 `A2` 最佳权重 SHA256、`g0_baseline_repro.json` 及 `g0_loss_test.log`。
- `0k–12k` 全量曲线（含三项过冲量化指标）与 `n37@50k`、`F1@9k`、`A1@3k`、`A2` 四方并排表。
- `audio_3k_preview/` 与终点 `8` 条实录试听 wav 清单，以及含 `X_FB` 的 `4` 帧元音过冲切片图与 `0–8 kHz` 语谱图。
- §5 预先固定的判据 G0–G4 逐条判定，以及向 `V7MagERB` 全频段 Mapping 迁移的建议。
- 完成后停下等人工试听与验收，不自行改参重训或启动下一任务。

## 8. 变更记录
- 2026-12-10：创建 V7XL-2ch-A2-12k 规格。承接 `A1@3k` 止损复听，改用活跃区单边过冲削峰加预加重高分辨线性 SC 微调 `n37@50k`。
- 2026-12-10（开训前 G0 复标定）：实测 `pre_mr_sc_weight=0.20` 仅占 `6.27%` 低于 `8%` 下限。复标定为 `0.35`（占比 `10.48%`，`active_over` 降至 `31.28%`，合计 `41.76%`），其余权重不变。
