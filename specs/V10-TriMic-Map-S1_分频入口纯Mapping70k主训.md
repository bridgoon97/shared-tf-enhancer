---
title: "V10-TriMic-Map-S1：分频入口与0–4k纯Mapping 70k从零主训"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-05
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-TriMic-Map-S1：分频入口与0–4k纯Mapping 70k从零主训
> [!abstract] 任务卡
> - **一句话任务**：将DF3的0–4k头改回纯Mapping，训满70k消除VPU重影并拉齐谐波恢复
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v10_trimic_max` 最新 commit（`config_s4_split_map.yaml`）
> - **允许改**：在独立目录新增 70k 训练配置、启动脚本、评估脚本、试听导出与报告
> - **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、`V10-DF3@70k` 归档与历史 V7/V9 权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 `V10-TriMic-DF3-S1`（`70k`）实测听感反馈。上游见 [[V10-TriMic-DF3-S1_70k从零主训]]。
`V10-DF3@70k` 全量实测暴露两项明确缺陷。低中频谐波恢复明显弱于纯 Mapping（对比 V7 XL），且 VPU 频段（`0–1 kHz`）出现重影。

结合 S1d 实测，两项缺陷的物理机理已定位：
1. **谐波恢复弱于纯 Mapping**：DF-3 形成线性捷径，把 `99.9%` 输出交给 `FF/FB` 线性滤波，残差 `R_map` 塌缩至 `0.09%`。遇到气导谐波缺失或强噪淹没时，线性滤波无法从 VPU 凭空重建谐波。
2. **VPU 频段重影**：DF-3 显式线性叠加 `t-2, t-1, t` 共 `20 ms` 的复谱抽头。在低频段与 VPU 或目标存在相位/时延差时，`10–20 ms` 抽头直接形成可听时域重影。

本轮只改一处结构：用 `config_s4_split_map.yaml`（`low_df_order=0`，`8.30 ms / 1.444 MB`）把 `0–4 kHz` 恢复为原版纯复谱 Mapping 头，其余分频入口与高频 `k_t=3` 保持不变。
同时损失回归原版 `tri_mic_split_band_loss_config()`（`high_band_weight=1.0, high_under_est_weight=1.0`），避免 S1d 实测中 `high_band_weight=2.0` 稀释 `0–4 kHz` 谐波权重导致中频掉 `1.30 dB` 的问题。

## 1. 目标与终止条件
**目标**：验证分频入口加 `0–4 kHz` 纯 Mapping 的 `70k` 从零主训效果。核心看能否彻底消除 VPU 重影，并把谐波恢复拉齐 V7 XL。

**终止条件**（同时满足）：
1. 通过 G0 全部前置核验（`27` 项单测、参数量、损失字段与三批门控探针）后再开训。
2. 完成 `70k` 步从零主训，每 `10k` 步产出完整电池指标，并执行第 `10k` 步早期纯噪安全核查。
3. 导出最佳权重单帧 ONNX，交付与 `V10-DF3@70k`、V7 XL、`v9_s1b_fix`、`n37@50k` 的并排实录试听与 `0–8 kHz` 语谱图，输出 §5 预先固定的判据 G0–G5 判定并停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_trimic_map_s1_70k` 新建训练配置、启动脚本、评测脚本、导出 ONNX、试听 wav 与报告。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、`runs/v10_trimic_df3_s1_70k` 与历史 V7/V9 归档。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`config_s4_split_map.yaml` SHA256、种子（`42`）、GPU 拓扑与有效 batch 口径。
- 强制约束：数据集通道序锁定为 `[ffmic, fbmic, vpu]`，严禁向训练模式 BN 传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码与模型 | `shared_tf_enhancer_v10_trimic_max` + `config_s4_split_map.yaml`（`830,134 / 820,182` 参数，`state=112`，`8.30 ms`） | GitHub 公开仓最新 `main` |
| 监督目标与损失 | `target=S_FB`、`target_high=S_FF`、`gate_noisy=inputs[:, 1]`、`tri_mic_split_band_loss_config(0.0092, 0.1112)` | `losses.py` |
| 堵孔开关 | `BlockageAugmentConfig(blockage_prob=0.0)`（与 `V10-DF3@70k` 同口径，先不考虑堵麦） | `augment.py` |
| 训练管线 | 与 `V10-DF3@70k` 逐字一致的全量三麦 `normal` 训练集与非对称加噪（同步物化 `S_FB` 与 `S_FF`） | 内网训练管线 |
| 对照锚点 | 同口径已归档 `V10-DF3@70k`、V7 XL、`v9_s1b_fix` 与 `n37@50k` | 已有同口径评测 |

上表固定本轮对照边界。相对 `V10-DF3@70k`，本轮将 `0–4 kHz` 切回纯 Mapping（`low_df_order=0`）并恢复对称高频权重（`1.0 / 1.0`）以防中频稀释。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 拉取公开仓、单测与 G0 前置闸门（不过不开训）
1. 拉取公开仓最新 `main` 并记录 commit SHA，同步 `shared_tf_enhancer_v10_trimic_max/` 全部源码与 `config_s4_split_map.yaml`。
2. 运行 V10 全部 `27` 项单测：`python -m unittest shared_tf_enhancer_v10_trimic_max.test_model shared_tf_enhancer_v10_trimic_max.test_mapping shared_tf_enhancer_v10_trimic_max.test_losses shared_tf_enhancer_v10_trimic_max.test_augment -v`。
3. 实例化 `config_s4_split_map.yaml` 并断言 `low_df_order=0`、参数量为 `830,134 / 820,182`、`state` 为 `112` 通道（`96+3+0+13`）。
4. 实例化 `tri_mic_split_band_loss_config(0.0092, 0.1112)` 并打印全字段，断言 `high_band_weight=1.0`、`high_under_est_weight=1.0`、`snr_gate_active_only=True`、`stft_consistency_weight=0.0`、`cmvn_mel_weight=0.0`。
5. 在 `clean`、`wind`（`-5 / 0 / +5 dB` 单档）与 `pure` 批次上跑前向门控核验，断言 `gate_noisy` 路由至 `FB(1)` 且满足 G0 门控条款。

### 4.2 从零运行 70k 步全量主训与第 10k 步早期核查
1. 从 `seed=42` 随机初始化，沿用与 `V10-DF3@70k` 相同的多卡有效 batch 与全量三麦非对称加噪管线，保持 `blockage_prob=0.0`。
2. 参数更新器与日程与 `V10-DF3@70k` 逐字一致：`AdamW`（`weight_decay=1e-4`、`max_grad_norm=5.0`）、前 `2000` 步由 `1e-5` 线性预热至 `3e-4`、后 `68000` 步余弦退火至 `1e-5`，跑满 `70k` 步。
3. 每 `10k` 步存档（`10k/20k/30k/40k/50k/60k/70k` 共 7 点），记录完整评测电池（`subway_mix`、`snr_m5`、`pure`）、三带电平比（含 `4–8 kHz`）与风噪双带反事实探针。
4. **第 `10k` 步早期核查**：检查纯噪 `ratio_2k`、`out_power` 及 `4–8 kHz` 电平。如果第 `10k` 步出现 `ratio_2k > -75.0 dB` 或训练发散，立即暂停并回报。

### 4.3 终点优选、五方实录对照与单帧 ONNX 导出闭环
1. 在 `50k/60k/70k` 中选出综合最佳 checkpoint（记录 SHA256），与 `V10-DF3@70k`、V7 XL、`v9_s1b_fix`、`n37@50k` 输出并排全口径对照表。
2. 导出实录地铁低信噪比、强风噪与 VPU 强主导样本的并排试听 wav 及 `0–8 kHz` 语谱图。额外导出 `0–1.5 kHz` 局部放大语谱图，专门核查 VPU 频段重影是否消除及 `1.5–4 kHz` 谐波完整度。
3. 如果内网 ASR 评测链已就绪，同步产出与 `V10-DF3@70k` 和 V7 XL 的字错率对照。
4. 调用仓库 `python -m shared_tf_enhancer_v10_trimic_max.export_onnx --config shared_tf_enhancer_v10_trimic_max/config_s4_split_map.yaml --checkpoint <best_ckpt> --out runs/v10_trimic_map_s1_70k/onnx`，归档 ONNX、`导出验证.json` 与 `资源预算.json`。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、配置与门控前置核验 | `27` 项单测全过，`low_df_order=0`，参数 `830,134 / 820,182`、`state=112`，`clean >= 0.85`、`force -5 dB <= 0.30`、分档单调、`pure` 复谱门控 `== 1.0` | 停下排查配置或管线，不开训 |
| G1 | 纯噪压制不退化 | `ratio_2k <= -82.0 dB`、`out_power <= 1.2e-8`，且纯噪段 `4–8 kHz` 相对输入净压噪 `>= 30 dB` | 第 `10k` 步触发异常则暂停复盘 |
| G2 | 谐波恢复与高噪客观指标 | `subway_mix STOI >= 0.900`，且 `subway_mix` 与 `snr_m5` 的 `1.5–4 kHz` 谐波恢复及全带 SI-SDR 明显优于 `V10-DF3@70k` 并逼近或超越 V7 XL | 保留 `10k–70k` 曲线并停下复盘 |
| G3 | VPU 无重影与高频双麦利用 | `0–1.5 kHz` 放大语谱与实录试听无 VPU 重影。风噪低带 `G4 gap >= +6.0 dB`，`4–8 kHz` 电平无明显塌陷且 `full - zero_ff` 优于 `-2.5 dB` | 若仅高频偏保守，记录差值待决策是否温和补 `high_under_est` |
| G4 | 单帧 ONNX 与芯片预算闭环 | 最佳权重由 `export_onnx.py` 导出，31 帧输出与状态误差均 `< 1e-5`，64 MHz 预测 `<= 8.6 ms`（规格 `8.30 ms`），内存 `<= 1.50 MB`（规格 `1.444 MB`） | 排查权重导出或算子兼容 |
| G5 | 交付完整与最终定型结论 | 交付 `10k–70k` 轨迹、与 `V10-DF3@70k` 及 V7 XL 的并排表、实录试听包与 `0–1.5 kHz` / `0–8 kHz` 语谱图，明确选型结论 | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据训练曲线事后修改阈值。

## 6. 明确禁止
- 禁止在本轮开启 `low_df_order > 0`、堵孔增强（`blockage_prob=0.0`）或加载 `V10-DF3@70k` 权重初始化。
- 禁止使用 `high_band_weight > 1.0`（防止稀释 `0–4 kHz` 谐波梯度），禁止修改 `shared_tf_enhancer_v10_trimic_max/` 源码。
- 禁止在未过 G0 时强行开训，禁止跳过第 `10k` 步早期核查。
- 禁止覆盖 `V10-DF3@70k`、V7 XL 或 V9 归档，禁止向公开仓回传内网音频、权重或实测明细。

## 7. 交付与停点
- 公开仓 commit SHA、`config_s4_split_map.yaml` SHA256、`27` 项单测计数、参数与损失字段核对及 G0 三批门控快照。
- `10k–70k` 全量里程碑曲线、最佳权重 SHA256 及与 `V10-DF3@70k`、V7 XL、`v9_s1b_fix`、`n37@50k` 的并排全口径表。
- 实录地铁、强风与 VPU 强主导样本的并排试听清单、`0–8 kHz` 语谱图与 `0–1.5 kHz` 局部放大语谱图。
- 最佳权重单帧 ONNX 的 `导出验证.json` 与 `资源预算.json` 摘要，以及 G0–G5 逐条判定。完成后停下等验收。

## 8. 变更记录
- 2026-12-05：创建 V10-TriMic-Map-S1 `70k` 主训规格。针对 `V10-DF3@70k` 谐波偏弱与 VPU 重影反馈，将 `0–4 kHz` 改回纯 Mapping（`8.30 ms / 1.444 MB`）并恢复对称高频损失。
