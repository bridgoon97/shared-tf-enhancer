---
title: "V7XL-Diag-ERB1：输入端ERB高频复谱相消与入口利用核查"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-09
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7XL-Diag-ERB1：输入端ERB高频复谱相消与入口利用核查
> [!abstract] 任务卡
> - **一句话任务**：核查内网STFT口径与ERB高频复谱相消幅度，实测现役模型高频入口实际利用度
> - **执行方**：内网 Agent
> - **基线**：内网训练推理管线、`n37@50k` 归档权重与公开仓 `shared_tf_enhancer_v7_hybridmap/erb.py`
> - **允许改**：在独立目录 `runs/diag_erb_cancellation` 新增只读诊断脚本与报告产物
> - **禁止改**：公开仓与内网源码、`erb.py`、STFT 配置、数据管线及任何归档权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
对公开仓 `shared_tf_enhancer_v7_hybridmap/erb.py` 做静态数值核算后发现潜在相消隐患。
标准短时傅里叶变换（STFT）窗中心在帧中央，相邻快速傅里叶变换（FFT）频点存在 `180°` 交替反相。
全正三角等效矩形带宽（ERB）矩阵直接作用于复谱实虚部时，白噪声理论衰减达 `-27.2 dB`（Hann 窗）或 `-20.8 dB`（Sqrt-Hann 窗）。
本单零改动代码、不启动训练，先在内网真实 STFT 管线与现役权重上核实该现象是否存在。

## 1. 目标与终止条件
**目标**：核实内网真实 STFT 管线是否未执行零相位 `fftshift`，量化 `ERBTransform.encode` 在 `4–8 kHz` 的实测能量相消（dB），并测量现役模型对高频入口特征的实际依赖度。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0–G3 全部核查，输出完整诊断 JSON 与摘要报告。
2. 零修改任何生产源码、配置文件与归档权重，不启动任何训练或微调。
3. 按 §7 交付与停点 落盘全部证据并停下等验收。

## 2. 执行边界
- **允许改**：仅在独立目录 `runs/diag_erb_cancellation` 新增只读核查脚本、日志与汇总表。
- **禁止改**：`shared_tf_enhancer_v7_hybridmap/`、`shared_tf_enhancer_v10_trimic_max/`、内网训练推理源码、`erb.py` 与全部归档权重。
- **数据等级**：PRIVATE local verification。内网音频、权重与原始特征不出内网，不回写公开仓与本 vault。
- 开工先记录：仓库路径、分支、起始 commit SHA（安全哈希算法校验值）、工作树是否干净、关键文件路径与行号、`n37@50k` 权重 SHA256、种子（`42`）及推理精度（`fp32`）。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 待核查源码 | 内网训练、推理与数据预处理 STFT 代码及实际调用的 `ERBTransform` | 内网代码仓 |
| 待测权重 | `n37@50k`（必测）。如果 `Map@60k` 或 `X2@50k` 在位，就同口径补测 | 内网归档目录 |
| 合成测试信号 | `3.0 s` 单位方差白噪声（种子 `42`）与 `3.0 s` `6 kHz` 纯音（`16 kHz`） | 诊断脚本现场生成 |
| 真实语音样本 | 冻结评测批料中 `20` 条干净语音与同 `20` 条低信噪比（SNR）带噪语音 | 内网冻结评测批料 |
| 反事实评测批 | 冻结评测批料中的 `subway_mix`、`snr_m5` 与 `pure` | 内网冻结评测批料 |

上表固定纯只读诊断输入边界。本单不改数据管线，不导出模型，不启动训练。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的测量无效。

### 4.1 核查内网真实 STFT 与 ERB 代码口径（G0）
1. 检索内网训练、推理、数据加载与特征提取代码中的 `stft`、`rfft`、`window`、`fftshift` 与 `ERBTransform` 调用。
2. 记录精确文件路径、行号与以下字段，写入 `g0_stft_erb_audit.json`：
   - `n_fft`、`win_length`、`hop_length`、`center`、`normalized` 与窗函数类型（`Hann`、`Sqrt-Hann` 或其他）。
   - STFT 输入前是否调用 `fftshift` 或做零相位对齐。
   - `ERBTransform.encode` 是否逐字沿用公开仓的全正 `analysis_matrix` 复谱线性乘法。
3. 断言训练路径与推理路径的 STFT 及 ERB 口径一致。如果发现两套口径不同，就明确记录差异并继续后两步。

### 4.2 量化 4–8 kHz 复谱 ERB 能量相消与分界落差（G1）
1. 复用内网真实 STFT 与 `ERBTransform.encode`，依次输入 `4` 类测试信号：白噪声、`6 kHz` 纯音、`20` 条干净语音（`FB` 与 `FF`）及同 `20` 条低 SNR 带噪语音（`FB`）。
2. 对 `4–8 kHz` 的 `32` 个高频 ERB 带分别计算以下 `3` 种口径的均方功率（`E_cur`、`E_alt`、`E_pow`）：

```python
# X_high: [B, 2, 128, T]（实部、虚部），A: [32, 128]（现役 analysis_matrix）
# A：现役复谱 ERB 功率
Z_cur = einsum("ef,bcft->bcet", A, X_high)       # 等价 erb.encode 高频输出
E_cur = (Z_cur[:, 0] ** 2 + Z_cur[:, 1] ** 2).mean(dim=(0, 2))

# B：列乘 (-1)^j 消除窗中心反相后的复谱 ERB 功率
alt = (-1.0) ** arange(128)
A_alt = A * alt[None, :]
Z_alt = einsum("ef,bcft->bcet", A_alt, X_high)
E_alt = (Z_alt[:, 0] ** 2 + Z_alt[:, 1] ** 2).mean(dim=(0, 2))

# C：功率 ERB 基准（先算每频点功率再加权平均，零相位相消）
P_bin = X_high[:, 0] ** 2 + X_high[:, 1] ** 2
E_pow = einsum("ef,bft->bet", A, P_bin).mean(dim=(0, 2))

# 衰减量（dB）：ratio_cur_db = 10 * log10(E_cur / E_pow)，ratio_alt_db = 10 * log10(E_alt / E_pow)
```

上面两项比值越负，代表复谱线性 ERB 编码抵消掉的高频能量越多。`ratio_cur_db` 接近 `0 dB` 代表无相消，低于 `-10 dB` 代表存在严重相消。

3. 输出 `4` 类信号在 `32` 个频带上的衰减均值、中位数、最差带与 `band 0 / 1 / 15 / 30 / 31` 明细，写入 `g1_erb_attenuation.json`。
4. 在 `20` 条干净语音的清擦音活跃帧上，统计送入 `encoder` 前的 `3.5–4.0 kHz`（直通段末 `16` 点）与 `4.0–4.5 kHz`（ERB 前 `4` 带）均方根（RMS）幅度比（dB），核查 `4 kHz` 边界是否存在异常断崖。

### 4.3 现役模型高频入口置零反事实探针（G2）
1. 在 `eval` 模式下加载 `n37@50k` 权重（如果 `Map@60k` 或 `X2@50k` 可用，就一并加载并分列报告）。
2. 在冻结评测批料（`subway_mix`、`snr_m5`、`pure`）上对比两种前向路径：
   - **完整路径（Full）**：正常执行完整模型前向，记录 `high_gain` 与最终输出复谱。
   - **高频入口置零路径（Zero-High-In）**：仅在 `erb.encode` 之后、`encoder` 之前将后 `32` 个高频 ERB 带的特征置 `0.0`，保留 `0–4 kHz` 输入不变，并保留输出头乘法支路的原始全分辨率参考谱 `ref[:, :, 128:]` 不变。
3. 统计 `Full` 与 `Zero-High-In` 的以下差异，写入 `g2_high_input_probe.json`：
   - `high_gain` 的逐时频点皮尔逊相关系数与平均绝对差（MAE）。
   - `4–8 kHz` 输出压缩幅度误差差值、输出电平差（dB）以及 `pure` 批料 `4–8 kHz` 净压噪差（dB）。
   - `0–4 kHz` 对 `S_FB` 的尺度不变信噪比失真比（SI-SDR）变化（dB），核查高频特征是否反哺低中频。
4. 打印 `encoder` 权重（或分频入口 `high_encoder`）范数与 `4–8 kHz` 激活幅值分布，辅助判断是否处于极低信噪比输入状态。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | STFT 与 ERB 口径核实 | 已落盘 `g0_stft_erb_audit.json`，明确给出精确文件路径、行号、窗型及是否 `fftshift` | 补查遗漏入口，不进入实测 |
| G1 | 相消存在性判定 | 白噪声与真实语音在 `32` 带的 `ratio_cur_db`、`ratio_alt_db` 及 `4 kHz` 边界落差完整落盘，且 `E_pow > 0` 零 NaN | 排查脚本公式或数据切片，重跑 |
| G2 | 现役模型高频入口探针 | `n37@50k` 的 `Full` 与 `Zero-High-In` 双路径结果完整落盘，确认乘法支路 `ref[:, :, 128:]` 未误置零 | 修正 hook 位置后重跑 |
| G3 | 明确结论分流 | 依据实测输出明确三选一判定：存在严重相消（`ratio_cur_db <= -10 dB`）、仅存在轻度随机相消（`-10 dB < ratio_cur_db <= -2 dB`）或无相消（`> -2 dB`），并附高频入口利用度结论 | 补齐结论段后停下等验收 |

上述判据仅用于冻结诊断口径与分流标准，不作为修改源码或自动启动重训的授权。

## 6. 明确禁止
- 禁止修改 `erb.py`、`model.py`、`losses.py`、内网训练推理脚本或任何 STFT 配置。
- 禁止启动任何训练、微调、重新生成数据集或覆盖任何历史权重与报告。
- 禁止在 G2 反事实探针中把输出乘法支路的原始参考谱 `ref[:, :, 128:]` 置零。
- 禁止将内网音频、权重或原始特征提交到公开仓或本 vault。

## 7. 交付与停点
- 仓库路径、commit SHA、工作树状态、`n37@50k` 权重 SHA256 与运行环境信息。
- `g0_stft_erb_audit.json`：训练与推理 STFT/ERB 精确代码定位与参数表。
- `g1_erb_attenuation.json`：`4` 类信号的 `ratio_cur_db`、`ratio_alt_db` 汇总表、`5` 个代表频带明细及 `4 kHz` 边界 RMS 落差。
- `g2_high_input_probe.json`：`n37@50k`（及可选 `Map@60k`/`X2@50k`）在 `Full` 与 `Zero-High-In` 下的 `high_gain` 相关性、MAE、`4–8 kHz` 电平差与压噪差。
- §5 预先固定的判据 G0–G3 逐条判定，以及是否建议立项「功率 ERB 单变量对照」的结论。完成后停下等验收。

## 8. 变更记录
- 2026-12-09：创建 V7XL-Diag-ERB1 只读诊断规格。基于 `erb.py` 静态数值核算（Hann 窗理论相消 `-27.2 dB`），派发内网 Agent 核实真实 STFT 口径、量化实测衰减并测现役模型高频入口利用度。
