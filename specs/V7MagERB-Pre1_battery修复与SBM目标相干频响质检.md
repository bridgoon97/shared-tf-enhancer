---
title: "V7MagERB-Pre1：battery修复与SBM目标相干频响质检"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-11
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7MagERB-Pre1：battery修复与SBM目标相干频响质检
> [!abstract] 任务卡
> - **一句话任务**：修复battery参考解包错位，完成SBM目标时延、相干与频响质检
> - **执行方**：内网 Agent
> - **基线**：内网 `battery.py`、新生成 `S_SBM` 目标集、`n37@50k` 与 `A2@6k`
> - **允许改**：修复内网 `battery.py` 解包索引，在 `runs/v7_magerb_pre1` 新增质检与试听脚本
> - **禁止改**：`shared_tf_enhancer_v7_magerb/` 与 `shared_tf_enhancer_v7_hybridmap/` 源码、训练原始音频与历史权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7XL-Diag-FR1_FB中频耳廓反射频响与SNR核查]] 审计与实测结论。
`Diag-FR1` 查明两项高危事实：冻结 `battery.py` 误把 `S_FF` 解包为 `S_FB`，且现役 GTCRN `S_FB` 目标自带 `2.34 kHz / +10.79 dB` 耳廓共振峰与粘连残噪。
团队已完成生成式模型 SBM（分数基生成模型）处理的 `FB` 新目标 `S_SBM`，准备启动 `V7MagERB` 全频段 Mapping 主训。
开训前必须先修 `battery.py` 参考错位。
同时核查 `S_SBM` 的时延、相位相干边界与中频染色量，避免全带 Mapping 踩坑。

## 1. 目标与终止条件
**目标**：修复 `battery.py` 的 `S_FF / S_FB` 解包索引并加防反断言。
同步完成 `S_SBM` 的清单对齐、样本时延、逐频相位相干度、频响染色与纯净度质检，锁定下一单 `V7MagERB` 全频段 Mapping 的四项训练前配置。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 核验，`battery.py` 修复完成且复测差账落盘，`S_SBM` 清单零错位、零 NaN。
2. 产出 `lag_samples` 分布、`0–8 kHz` `unit_cos(f)` 曲线、频响分位表与异常样本清单。
3. 交付 `24` 条响度对齐试听 wav 与 `3` 组对比图，给出四项冻结配置建议，按 §7 交付与停点 停下。

## 2. 执行边界
- **允许改**：仅修复内网 `battery.py`（及同源错误解包点）的 `S_FF / S_FB` 解包索引，并在 `runs/v7_magerb_pre1` 新增只读质检、试听与绘图产物。
- **禁止改**：公开仓 `shared_tf_enhancer_v7_magerb/` 与 `shared_tf_enhancer_v7_hybridmap/` 源码、任何模型权重及 `S_SBM` 原始音频。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测明细不出内网，不回写公开仓与本 vault。
- 开工先记录仓库路径、commit SHA（安全哈希算法校验值）与 `battery.py` 备份路径。同步记录 Python 与 PyTorch 版本。
- 全部频谱统计固定项目因果 STFT（短时傅里叶变换）口径：`sr=16000`、`n_fft=512`、`win_length=480`、`hop_length=160`、`center=False`。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 待修评测脚本 | 内网 `battery.py` 及冻结批料 `(mixed, S_FF, S_FB)` | 内网评测管线 |
| 新目标数据集 | 已生成的 `S_SBM`（SBM 处理后的 `FB` 目标）全量清单与音频 | 内网新目标目录 |
| 同步对照数据 | 同条原始带噪/静室 `FB`、`FF` 与原 GTCRN `S_FB`（记为 `S_GTCRN_FB`） | 内网原训练管线 |
| 复测模型权重 | `n37@50k` 与 `A2@6k`（`e5da38da`），仅用于核查 `battery.py` 修复前后差账 | 内网归档权重 |

上表固定本单零训练边界。本单不启动任何模型训练，不改写原始 `S_SBM` 波形，不导出 ONNX（开放神经网络交换格式）。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的统计无效。

### 4.1 修复 battery.py 解包索引并核查 SBM 清单（G0）
1. 备份原 `battery.py` 至 `runs/v7_magerb_pre1/battery.py.bak`，定位解包 `(mixed, S_FF, S_FB)` 的精确行号并修正索引，使 `s_ff` 与 `s_fb` 各归其位。
2. 在 `battery.py` 加载批料处新增物理防反断言：计算批料活跃语音 `1–4 kHz` 能量比，断言 `10 * log10(E_sfb / E_sff) > +2.0 dB`。
3. 分别用 `n37@50k` 与 `A2@6k` 跑一次修复后的 `battery.py`，与修复前归档表并排写入 `g0_battery_fix_diff.json`，确认参考列不再错位。
4. 扫描 `S_SBM` 全量清单，核对条数、采样率（`16 kHz`）、与对应 `FB / VPU / FF` 的逐条长度差、零 NaN/Inf、全静音崩坏条数及削波条数，写入 `g0_sbm_manifest_audit.json`。

### 4.2 核查 SBM 目标时延与逐频相位相干边界（G1）
1. 从 `S_SBM` 清单抽样 `500` 条高 SNR（信噪比）或安静段成对样本（覆盖多位说话人），同步加载 `(X_FB, S_GTCRN_FB, S_SBM)`。
2. 用时域交叉峰值对齐（cross-correlation）计算 `S_SBM` 相对 `X_FB` 与 `S_GTCRN_FB` 的偏移 `lag_samples`（采样点）。统计中位数、P5、P95 与最大绝对偏移。
3. 消除整句常数延迟后，按因果 STFT 口径在活跃语音点（相对帧峰 `> -40 dB`）逐 bin 评估 `S_SBM` 与 `X_FB`。记录相位相干度、IF（瞬时频率）误差与 GD（群延迟）误差：

```python
# p_sbm, p_fb 为去 DC 复谱 [B, 2, 256, T]，eps = 1e-8
u_sbm = p_sbm / torch.sqrt(p_sbm.square().sum(1, keepdim=True) + eps)
u_fb  = p_fb  / torch.sqrt(p_fb.square().sum(1, keepdim=True) + eps)
unit_cos_f = (u_sbm[:, 0] * u_fb[:, 0] + u_sbm[:, 1] * u_fb[:, 1])  # [B, 256, T]
# 在活跃语音点求逐 bin 均值，并检索首次跌破 0.85 与 0.70 的截止频率 f_coh85 / f_coh70
```

`unit_cos_f` 越接近 `1.0` 表示 `S_SBM` 与输入 `FB` 的相位越一致。
跌破 `0.70` 的频段继续施加复谱损失会引发幅度收缩。
据此可将下轮 `low_complex_bins` 与 `phase_bins` 安全上限锁定为 `min(bin(f_coh70), 48)`。

4. 输出 `0–0.5 / 0.5–1.0 / 1.0–1.5 / 1.5–4.0 / 4.0–8.0 kHz` 五频段 `unit_cos`、IF 与 GD 误差均值，以及精确 `f_coh85` 与 `f_coh70`（Hz 与 bin 号），写入 `pre1_metrics.json`。

### 4.3 核查 SBM 频响染色、纯净度并导出试听包与三组图（G2–G3）
1. 在同 `500` 条同步样本上计算 `S_SBM / S_FF` 与 `S_SBM / S_GTCRN_FB` 的逐 bin 功率比（dB）与四频段（`0–1 / 1–2.5 / 2.5–4 / 4–8 kHz`）中位数、P25、P75。
2. 检索 `S_SBM / S_FF` 在 `1–4 kHz` 的最大抬升峰（中心频率、超 `+3 dB` 带宽、峰值 dB）。核查 `2.34 kHz` 共振峰是否留存，并量化 `4–8 kHz` 高频拉亮量（dB）。
3. 对比 `S_SBM` 与 `S_GTCRN_FB` 的静音间隙功率（dB）与谐波峰谷比（`0–1.5 kHz` 与 `1.5–4 kHz`）。按异常能量差筛出 Top-5 最差样本路径。
4. 选 `6` 条覆盖安静、低 SNR 地铁与常规强噪的代表样本，每条导出 `4` 路 RMS（均方根）响度对齐 wav（共 `24` 条）：
   - `01_noisy_fb.wav`：原始输入 `FB`
   - `02_s_gtcrn_fb.wav`：原 GTCRN 处理目标
   - `03_s_sbm_orig.wav`：新 SBM 原输出目标
   - `04_s_sbm_eq50.wav`：`03` 按 `S_SBM / S_FF` 在 `1–4 kHz` 正抬升段做 50% 零相移反均衡后的版本（若峰值 `< +2.0 dB` 则注明免去峰）
5. 导出三组对照图写入 `runs/v7_magerb_pre1/figs/`：
   - **图 1（时延与相位相干图）**：`lag_samples` 直方图，以及 `0–8 kHz` `unit_cos(f)` 曲线（标出 `f_coh85` 与 `f_coh70`）。
   - **图 2（SBM 频响对照图）**：`0–8 kHz` 的 `S_SBM / S_FF` 与 `S_SBM / S_GTCRN_FB` 中位曲线及 P25–P75 阴影带。
   - **图 3（纯净度与谐波切片图）**：`S_GTCRN_FB` 与 `S_SBM` 的 `0–8 kHz` 并排语谱图及强元音单帧 `0–4 kHz` 切片叠加图。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | battery 修复与 SBM 清单核验 | `battery.py` 通过 `1–4 kHz S_FB > S_FF + 2.0 dB` 断言，复测差账落盘，`S_SBM` 对齐率 `100%` 且零 NaN | 停下修正解包或排查缺失/崩坏样本，不进入质检 |
| G1 | 时延与相位相干边界锁定 | 产出 `lag_samples` 分位、五频段 `unit_cos` / IF / GD 与精确 `f_coh85 / f_coh70`，给出下轮 `low_complex_bins` 建议值 | 排查延时窗口或 STFT 对齐后重跑 |
| G2 | 频响与纯净度量化完整 | 产出 `S_SBM / S_FF` 与 `S_SBM / S_GTCRN_FB` 四频段分位表、`1–4 kHz` 峰值参数、静音间隙底噪、峰谷比与异常 Top-5 | 补齐缺失统计项后复核 |
| G3 | 试听包、三图与主训冻结建议 | 交付 `24` 条响度对齐试听 wav 与图 1–图 3，给出下轮 `V7MagERB` 全带 Mapping 四项建议（时延对齐、是否 `eq50`、复谱截止点、`4k/5k_map` 选型） | 补齐试听或建议段后停下等验收 |

上述判据在观测前冻结，不得根据质检结果跳过任何核查项。

## 6. 明确禁止
- 禁止启动任何 `V7MagERB` 训练、微调或权重更新。
- 禁止修改公开仓 `shared_tf_enhancer_v7_magerb/` 与 `shared_tf_enhancer_v7_hybridmap/` 源码。
- 禁止直接覆盖或原地改写 `S_SBM` 原始音频文件与未备份的 `battery.py`。
- 禁止对 `24` 条试听 wav 跳过统一 RMS 响度对齐。
- 禁止向公开仓或本 vault 回传内网音频、实测明细表或权重文件。

## 7. 交付与停点
- 公开仓 commit SHA、`battery.py` 修复 diff、`g0_battery_fix_diff.json`、`g0_sbm_manifest_audit.json` 与 `pre1_metrics.json`。
- `lag_samples` 统计、`f_coh85 / f_coh70`、五频段相位相干表、四频段频响分位表、纯净度对比表与异常 Top-5 列表。
- `24` 条试听 wav 清单与图 1–图 3 路径清单。
- §5 预先固定的判据 G0–G3 逐条判定，以及下轮 `V7MagERB` 全带 Mapping 主训的四项配置建议。
- 完成后停下等人工盲听与验收，不自行开训。

## 8. 变更记录
- 2026-12-11：创建 V7MagERB-Pre1 规格。在 `V7MagERB` 全频段 Mapping 主训前，先修 `battery.py` 解包错位，并对已生成的 `S_SBM` 目标完成时延、相位相干、频响染色与纯净度质检。
