---
title: "V9-TriMic-S1B-Fix：活跃区门控修复与S1B极简损失快探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-03
status: 执行中
priority: P0
spec_format: v1
tags: [任务规格]
---
# V9-TriMic-S1B-Fix：活跃区门控修复与S1B极简损失快探针
> [!abstract] 任务卡
> - **一句话任务**：拉取门控修复版V9损失，基于v9@70k跑15k快探针验证低频底噪与中频谐波恢复
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v9_trimic` 最新 commit 与 S1 权重 `p3t2_step=70000.ckpt`
> - **允许改**：快探针训练配置、启动脚本、FF 标签底噪核查脚本、评估脚本与对比报告
> - **禁止改**：`model.py` 网络结构、`erb.py`、`losses.py` 源码、`augment.py` 与 `p3t2_step=70000.ckpt` 原件
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：执行中

## 0. 本轮依据
本单承接 [[V9-TriMic-S1_三路联合输入与FF门控损失基线训练]] 的实测反馈。
S1 终点 `v9@70k` 带来明显高频与可懂度收益（`subway_mix STOI +0.0466`，风噪 `G4 gap +3.4–3.5 dB`）。
但实录地铁试听出现两项缺陷：低频底噪不如旧基线干净，极低信噪比语音噪感重且中频谐波不够清晰。
客观数据同步印证：纯噪 `ratio_2k` 从 `n37@50k` 的 `-87.76 dB` 退化至 `-61.97 dB`，`out_power` 涨至 `3.0` 倍。

对照 S1B 极简基线损失，已定位两处 V9 独有缺陷：
1. 旧 `ff_gate` 作用于全图，在静音帧、纯噪段与谐波谷底恒为 `0`，把 `0–4 kHz` 复谱压噪项 `lc_low/lc_mid` 误关。
2. 旧预设新增 `stft_consistency=0.15` 与 `cmvn_mel=0.15`，反向纵容自洽残噪并在粗 Mel 带拉糊谐波。

本轮已修复 `losses.py`，新增 `snr_gate_active_only=True` 与 S1B 极简预设 `tri_mic_s1b_loss_config()`。

## 1. 目标与终止条件
**目标**：验证修复门控并回归 S1B 极简损失后，能否在保留高频与 `FB` 利用的前提下，把低频底噪与中频谐波拉清。

**终止条件**（同时满足）：
1. 拉取公开仓并跑通 `26` 项单测，确认 `snr_gate_active_only=True` 与 `snr_gate_center_db=0.0` 生效。
2. 完成 `ffmic`（`auto GTCRN`）标签 `0–500 Hz` 停顿底噪快查，排除标签污染。
3. 基于 `p3t2_step=70000.ckpt` 跑满 `15k` 步快探针，输出每 `3k` 步全口径对照表与实录地铁试听。
4. §5 预先固定的判据 中 G0–G5 全部输出实测值与判定，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：新增 S1B-Fix `15k` 快探针配置、标签底噪核查脚本与评测脚本，产出落独立目录 `runs/v9_trimic_s1b_fix_15k`。
- **禁止改**：`model.py`、`erb.py`、`losses.py`、`augment.py` 源码，以及覆盖 S1 存档目录与 `n37@50k` 锚点。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录公开仓 commit SHA、`p3t2_step=70000.ckpt` 的 SHA256、配置 SHA256、随机种子（`42`）与 GPU 设置。
- 沿用 S1 勘误修复：实例化数据集后强制对齐组合通道序 `[ffmic, fbmic, vpu]`，防止桶快照覆盖。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v9_trimic`（含活跃区门控修复，`26` 项单测） | GitHub 公开仓最新 `main` |
| 起始权重 | S1 终点权重 `p3t2_step=70000.ckpt` | S1 归档目录 |
| 损失配置 | `tri_mic_s1b_loss_config()`（S1B 极简 5 项 + 活跃区门控 + `if=0.15, gd=0.03`） | `losses.py` |
| 堵孔开关 | `BlockageAugmentConfig(blockage_prob=0.0)`（继续关闭，保持单变量） | `augment.py` |
| 对照锚点 | `v9@70k`（旧损失）与 `n37@50k`（V7 S1B 2ch 锚点） | 已有同口径评测 |

上表冻结本轮单变量边界：模型、数据管线与起始权重均不变，只更换修复后的 S1B 极简损失。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 拉取公开仓、复跑单测与核对门控超参
1. 拉取公开仓最新 `main` 并记录 commit SHA，同步 `losses.py`、`__init__.py`、`test_losses.py` 与 `test_mapping.py`。
2. 运行全套 `26` 项单测：`python -m unittest shared_tf_enhancer_v9_trimic.test_model shared_tf_enhancer_v9_trimic.test_mapping shared_tf_enhancer_v9_trimic.test_losses shared_tf_enhancer_v9_trimic.test_augment -v`。
3. 实例化 `tri_mic_s1b_loss_config()` 并打印全部字段，逐项核对以下关键值：
   - `snr_gate_enabled=True`、`snr_gate_active_only=True`。
   - `snr_gate_center_db=0.0`、`snr_gate_scale_db=3.0`（核对上一轮未把中心误配成 `3.0 dB`）。
   - `low_complex_weight=0.35`、`mid_complex_weight=0.08`、`if_weight=0.15`、`gd_weight=0.03`。
   - `stft_consistency_weight=0.0`、`cmvn_mel_weight=0.0`、`lin_mag_weight=0.0`、`mr_sc_weight=0.0`。
4. 在 `clean`、`wind_fixed` 与 `pure` 三批上各跑 1 次前向，核对日志中的 `活跃区FF门控均值` 与 `复谱门控均值`。

### 4.2 核查 FF 干净标签 0–500 Hz 停顿底噪（2 分钟前置检查）
1. 随机抽查 `20` 条训练语音的 `ffmic`（`auto GTCRN`）标签与旧 `fbmic` 标签。
2. 分别统计停顿静音帧在 `0–500 Hz` 与全带的功率均值与 P90，计算两者的 dB 差值。
3. 无论是否偏高均记录数字。如果 `ffmic` 标签停顿底噪高于 `fbmic` 超过 `10 dB`，先回报再开训。

### 4.3 基于 v9@70k 跑 15k 步快探针微调
1. 加载 `p3t2_step=70000.ckpt` 权重，重置参数更新器状态为 `AdamW`（`weight_decay=1e-4`，`max_grad_norm=5.0`）。
2. 学习率日程：前 `500` 步由 `1e-5` 线性预热至 `1e-4`，随后 `14500` 步余弦退火至 `2e-5`，跑满 `15k` 步。
3. 沿用 S1 的 `normal` 训练集与非对称加噪，保持 `blockage_prob=0.0`，禁止向训练模式 BN 传入补零帧。
4. 每 `3k` 步存档（`3k/6k/9k/12k/15k` 共 5 点），同步跑完整电池评测与风噪反事实探针（G4）。

### 4.4 三方对照、地铁实录试听与后续路由判定
1. 选出 `15k` 综合最佳权重，与 `v9@70k` 和 `n37@50k` 并排输出全部客观指标表。
2. 导出实录地铁低信噪比与强风噪样本的三方试听及 `0–8 kHz` 语谱图。重点核对低频底噪、中频谐波与切换帧有无咔嗒声。
3. 如果内网 ASR 评测链已就绪，同步产出三方字错率对比。未就绪则明确标注待补测。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测与门控口径核验 | `26` 项单测全过；`clean` 活跃区门控 `>= 0.85`、强风单档 `force -5 dB <= 0.30`、`-5 < 0 < +5 < +40 dB` 单调、`pure` 复谱门控 `== 1.0` | 停下排查门控配置，不开训 |
| G1 | FF 标签底噪边界核查 | 完成 `20` 条 `ffmic` vs `fbmic` 停顿底噪统计；若 `ffmic` 停顿底噪高出 `> 10 dB` 则暂停 | 先清洗标签底噪，不盲目归因 Loss |
| G2 | 低频纯噪压制恢复 | `ratio_2k <= -80.0 dB` 且 `out_power <= 1.2e-8`（相对 `v9@70k` 的 `-61.97 dB` / `2.48e-8` 显著恢复） | 停下复盘数据或标签底噪 |
| G3 | 高噪与地铁语音收益 | `subway_mix SI-SDR` 相对 `v9@70k` 净升 `>= +0.5 dB`、`snr_m5 SI-SDR` 净升 `>= +0.4 dB`，且 `subway_mix STOI >= 0.880` | 保留完整曲线并停下复盘 |
| G4 | FB 利用与连续性不回退 | 风噪探针 `G4 gap >= 2.5 dB`；地铁与风噪语谱及试听无切换咔嗒声或相位凹坑，中频谐波明显清晰于 `v9@70k` | 停下核查 `if_weight` 或活跃帧自一致性 |
| G5 | 路由决策输出 | 明确给出结论：G0–G4 全过则确定是否直接转入 S2 堵孔微调或补跑 `70k` 从零重训 | 停下汇报待用户拍板 |

上述判据在观测前冻结，不得根据探针曲线事后调整阈值。

## 6. 明确禁止
- 禁止在本轮开启堵孔增强（`blockage_prob` 恒为 `0.0`）或引入 S1R2 额外压噪项。
- 禁止修改 `model.py` 网络结构或 `losses.py` 源码。
- 禁止将 `snr_gate_center_db` 改为非 `0.0`，禁止把 `stft_consistency_weight` 或 `cmvn_mel_weight` 调大于 `0.0`。
- 禁止覆盖 S1 存档权重或 `n37@50k` 锚点，禁止向公开仓回传内网实测数值、音频或凭据。

## 7. 交付与停点
- 公开仓 commit SHA、起始权重 SHA256、`26` 项单测结果与门控三批前向快照。
- `20` 条 `ffmic` vs `fbmic` 标签 `0–500 Hz` 停顿底噪核查表。
- `3k–15k` 探针曲线摘要，以及 `S1B-Fix` 最佳点、`v9@70k`、`n37@50k` 三方并排表与 G0–G5 判定。
- 实录地铁低信噪比与强风噪三方试听清单及 `0–8 kHz` 语谱图对照。
- 列出全部妥协、风险与未验证边界。完成后停下等验收，不自行启动 `70k` 重训或 S2 堵孔微调。

## 8. 变更记录
- 2026-12-03：创建 V9-TriMic-S1B-Fix 规格。针对 S1 地铁低频底噪与中频噪感反馈，验证活跃区门控修复与回归 S1B 极简损失的 `15k` 快探针。
- 2026-12-03：经用户批准采纳方案 A 修订 G0。保留原观测并撤销「`wind_fixed` 整体 `<= 0.30`」，原值误按旧全图口径估算。改为考核 `force -5 dB <= 0.30` 与分档单调性，状态改为执行中。
