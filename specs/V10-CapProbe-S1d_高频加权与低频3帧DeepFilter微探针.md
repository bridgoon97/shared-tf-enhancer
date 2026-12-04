---
title: "V10-CapProbe-S1d：高频加权与低频3帧DeepFilter微探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-04
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-CapProbe-S1d：高频加权与低频3帧DeepFilter微探针
> [!abstract] 任务卡
> - **一句话任务**：复用S1子集跑2组微探针，验证高频加权拉升与0–4k 3帧DeepFilter净收益
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v10_trimic_max` 最新 commit 与 S1 归档 `subset_32.json`
> - **允许改**：在独立目录新增 S1d 配置、训练脚本、日志、试听对照与诊断报告
> - **禁止改**：V10 原目录源码、`losses.py`、S1/S1b/S1c 已归档的 `subset_32.json` 与产物
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 S1c 的实测与人工试听结论。上游见 [[V10-CapProbe-S1c_中频谐波归因与分频入口微探针]]。
S1c 证实分频入口 `C2-split-enc`（`8.30 ms`）在全系列总损失（`0.2062`）与 STOI（`0.851`）均列第一，且低中频完整守住 `C2`（`+6.74 / +1.33 dB`）。
试听确认 `C2-split-enc` 整体表现已可用，仅个别样本的高频离 `C3` 还差一点（`4–8 kHz` 电平 `-3.84` vs `C3 +0.51 dB`，FF 依赖 `-1.07` vs `-6.15 dB`）。

本轮用 `2` 组约 `25` 分钟的微探针依次回答两个单变量问题：
1. **高频梯度拉平（`C2-split-hboost`）**：不改模型，仅拉升 `4–8 kHz` 权重与欠估惩罚。本组验证能否补齐高频与 FF 依赖且不伤低中频。
2. **低频头升级（`C2-split-df3`）**：同损失同入口下，将 `0–4 kHz` 改为双麦 3 帧 DF 加 Mapping 残差（`8.67 ms`）。本组验证相对纯 Mapping（`8.30 ms`）的谐波清晰度与指标净收益。

公开仓已在 V10 `model.py` 新增 `low_df_order` 与 `low_df_mic_indices`，并完成 31 帧流式与 64 MHz 核验。

## 1. 目标与终止条件
**目标**：验证高频加权能否补齐 `C2-split-enc` 高频短板。同时裁决 `0–4 kHz` 纯 Mapping 与双麦 3 帧 DF 加残差谁进入 `70k` 主训。

**终止条件**（同时满足）：
1. 拉取公开仓并跑通 V10 全部 `25` 项单测，核验 `subset_32.json` SHA256 与 S1 逐字一致。
2. 跑完 `C2-split-hboost` 与 `C2-split-df3` 共 `2` 组 `1200` 步过拟合、反事实探针与试听导出。
3. §5 预先固定的判据 中 G0–G4 全部输出实测值与判定，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_cap_probe_s1d` 新建训练与评测脚本、日志、语谱图、试听 wav 与报告。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、`losses.py` 源码及 `runs/v10_cap_probe_s1{,b,c}` 归档。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`subset_32.json` SHA256、两组参数核对、损失配置打印与种子（`42`）。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v10_trimic_max`（含 `low_df_order`，`25` 项单测） | GitHub 公开仓最新 `main` |
| 子集 | S1 已冻结的 `subset_32.json`（`32` 条 `3.0 s` 满帧，零重抽） | `runs/v10_cap_probe_s1` |
| 高频加权损失 | `replace(tri_mic_split_band_loss_config(), high_band_weight=2.0, high_under_est_weight=1.4, high_under_est_start_bin=128)` | `losses.py` 既有字段 |
| 统一评测标尺 | 额外用原版 `tri_mic_split_band_loss_config()` 计算统一 `eval_ref_loss`，用于跨轮直比 | `losses.py` |
| 对照锚点 | S1c 归档 `C2-split-enc` 与 S1 归档 `C2`、`C3` 指标、语谱图与试听 wav（零重跑） | S1 与 S1c 归档目录 |

上表固定两组单变量阶梯。Group 1 相对 S1c 锚点仅变损失，Group 2 相对 Group 1 仅变低频输出头。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的测量无效。

### 4.1 拉取公开仓、复跑单测与核验子集哈希
1. 拉取公开仓最新 `main` 并记录 commit SHA，同步 `shared_tf_enhancer_v10_trimic_max` 的 `model.py` 与 `test_model.py`。
2. 运行 V10 全部 `25` 项单测：`python -m unittest shared_tf_enhancer_v10_trimic_max.test_model shared_tf_enhancer_v10_trimic_max.test_mapping shared_tf_enhancer_v10_trimic_max.test_losses shared_tf_enhancer_v10_trimic_max.test_augment -v`。
3. 校验 `subset_32.json` 的 SHA256 与 S1 报告逐字一致，确认 `blockage_prob=0.0` 与通道序 `[ffmic, fbmic, vpu]`。

### 4.2 构建 2 组微探针候选（seed=42 独立初始化，共用高频加权损失）
开训前打印两组参数量、`state` 通道与损失配置全字段，并与下表逐字核对：

| 编号 | 相对前一组的变化 | 训练 / 折叠参数 | `state` 通道 | 静态内存 | 64 MHz 预测 | 回答什么问题 |
|---|---|---:|---:|---:|---:|---|
| `C2-split-enc`（S1c 锚点） | 原分频段损失 + 纯 Mapping 低频头 | 830,134 / 820,182 | 112 | 1.444 MB | 8.30 ms | 上一轮综合最佳参照点 |
| `C2-split-hboost` | 同结构，仅启 `high_band_weight=2.0` + `high_under_est_weight=1.4`（`>=128` bin） | 830,134 / 820,182 | 112 | 1.444 MB | 8.30 ms | 仅拉高频损失能否补齐高频且不伤低中频 |
| `C2-split-df3` | 同 `hboost` 损失，仅改 `low_df_order=3, low_df_mic_indices=(0, 1)` | 831,298 / 821,346 | 120 | 1.477 MB | 8.67 ms | `0–4 kHz` 换双麦 3 帧 DF 加残差是否更清 |

两组精确实例化代码如下：

```python
from dataclasses import replace

s4_split = dict(
    pattern="ABC", freq_rank=192, channel_hidden=128, use_time_proj=False,
    global_after_blocks=(1,), global_proj_dim=16, global_dim=96, global_hidden=192,
    low_head_freq_rank=192, low_head_kernel=5,
    encoder_time_kernel=1, high_encoder_time_kernel=3,
    channel_time_kernel=1, head_time_kernel=1, high_head_time_kernel=3,
)
cfg_hboost = V10Config(**s4_split)
cfg_df3 = V10Config(**s4_split, low_df_order=3, low_df_mic_indices=(0, 1))
loss_hboost = replace(
    tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112),
    high_band_weight=2.0,
    high_under_est_weight=1.4,
    high_under_est_start_bin=128,
)
```

上面两段配置零改 `losses.py` 源码，两组均稳守 `8.7 ms` 与 `1.5 MB` 预算内。

### 4.3 执行 1200 步同口径过拟合、反事实探针与试听导出
1. 训练日程与 S1/S1b/S1c 逐字一致：`batch_size=8`、单卡 fp32、`AdamW`（`lr=3e-4`、`wd=0.0`、`clip=5.0`）、前 `800` 步恒定、后 `400` 步余弦退火至 `3e-5`，跑满 `1200` 步。
2. 每 `200` 步记录与 S1c 同口径全部指标，并额外记录统一标尺 `eval_ref_loss`（用原版 `tri_mic_split_band_loss_config()` 在全 `32` 条上求值），便于与 S1c 的 `0.2062` 跨轮直比。
3. 第 `1200` 步在同 `8` 条 `wind` 行上跑 `run_counterfactual_probe`，记录低带 `G4 gap`（`full - zero_fb`）与 `4–8 kHz` 高频幅度误差差（`full - zero_ff`）。对 `C2-split-df3` 额外记录 `aux["low_df_residual"]` 与 `aux["low_spectrum"]` 的 RMS 比值，核验残差分支处于活跃状态。
4. 导出与 S1c 相同的 `4` 条代表样本（须包含 `diffuse 2331` 与 `clip 25358`），将 `C2-split-enc`、`C2-split-hboost`、`C2-split-df3`、`C3` 四组试听 wav 与 `0–8 kHz` 语谱图并排归档。
5. 如果出现通过 §5 预先固定的判据 G0–G2 的候选，就导出综合最优者的单帧 ONNX。导出后核验 31 帧流式误差与 64 MHz 预测。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、哈希与数值稳定 | V10 `25` 项单测全过，`subset_32.json` 哈希与 S1 一致，全程零 NaN/Inf 且 $\Delta_{\text{eval}} \le 10\%$ | 停下排查代码或子集，不继续 |
| G1 | 低中频不退化（对照 `C2-split-enc`） | 低带 SI-SDR `>= +6.34 dB`（降幅 `<= 0.4 dB`）、`1.5–4 kHz` 带内 SI-SDR `>= +0.95 dB` 且 STOI `>= 0.840` | 判定高频加权或 DF-3 伤及低中频，停下复盘 |
| G2 | 高频较 `C2-split-enc` 明显拉升 | `4–8 kHz` 电平比 `>= -2.0 dB`（较 `-3.84` 至少涨 `+1.84 dB`）且高频 `full - zero_ff` 差优于 `-2.5 dB` | 判定高频加权不足，回查 `high_band_weight` 或直上 `70k` |
| G3 | 低带 `FB` 利用、残差活性与流式核验 | 两组低带 `G4 gap >= +14.0 dB`，`C2-split-df3` 残差 RMS 占比 `> 1%`。若存在 G0–G2 全过候选，其单帧 ONNX 31 帧误差 `< 1e-5` 且 64 MHz `< 9.0 ms` | 补查门控、残差梯度或导出脚本 |
| G4 | 四方试听与 `70k` 唯一锁版 | 交付 `C2-split-enc / C2-split-hboost / C2-split-df3 / C3` 四方并排表与试听包（含 `2331`、`25358`），明确推荐进入 `70k` 主训的唯一结构与损失组合 | 补齐试听与推荐后停下等验收 |

上述判据在观测前冻结，不得根据曲线事后修改阈值。

## 6. 明确禁止
- 禁止重跑 S1/S1b/S1c 已有锚点、重抽 `subset_32` 或启动 `70k` 长训。
- 禁止修改 `losses.py` 源码或开启堵孔增强（`blockage_prob` 恒为 `0.0`）。
- 禁止把高频 ERB 从 `32` 扩到 `64`，禁止改用 `max(|S_FB|, |S_FF|)` 作为高频目标。
- 禁止覆盖 `runs/v10_cap_probe_s1{,b,c}` 归档，禁止向公开仓回传内网音频或实测明细。

## 7. 交付与停点
- 公开仓 commit SHA、`subset_32.json` SHA256、`25` 项单测计数、参数与损失配置核对表。
- `C2-split-enc`、`C2-split-hboost`、`C2-split-df3`、`C3` 四方 `1200` 步指标并排表（含统一 `eval_ref_loss`）与反事实双带对照表。
- 包含 `diffuse 2331` 与 `clip 25358` 的四方试听清单、`0–8 kHz` 语谱图、`C2-split-df3` 残差占比及条件导出的单帧 ONNX 核验记录。
- G0–G4 逐条判定与 `70k` 主训唯一推荐。完成后停下等验收，不自行启动 `70k` 长训。

## 8. 变更记录
- 2026-12-04：创建 V10-CapProbe-S1d 微探针规格。针对 S1c 试听反馈，单变量验证高频加权（`8.30 ms`）与 `0–4 kHz` 双麦 3 帧 DF 加残差（`8.67 ms`）。
