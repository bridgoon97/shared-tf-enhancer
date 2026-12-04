---
title: "V10-CapProbe-S1c：中频谐波归因与分频入口微探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-04
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-CapProbe-S1c：中频谐波归因与分频入口微探针
> [!abstract] 任务卡
> - **一句话任务**：复用S1子集跑3组微探针，定位C3中频更清主因并验证10ms内兼得解
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v10_trimic_max` 最新 commit 与 S1 归档 `subset_32.json`
> - **允许改**：在独立目录新增 S1c 配置、训练脚本、日志、试听对照与诊断报告
> - **禁止改**：V10 原目录源码、`losses.py`、S1 与 S1b 已归档的 `subset_32.json` 与产物
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 S1 与 S1b 的实测与人工试听结论。上游见 [[V10-CapProbe-S1b_S4高频因果卷积微探针]]。
S1b 证实入口 `encoder_time_kernel=3`（`C2-ek3-hk3`）把 `4–8 kHz` 拉升 `+5.48 dB` 至 `-0.50 dB`，FF 依赖跳至 `-5.53 dB`。
人工试听确认：`C2-ek3-hk3` 高频已接近 `C3`，但中频谐波比 `C3` 略糊。

对照模型结构，`C2-ek3-hk3`（`8.26 ms`）与 `C3`（`10.25 ms`）的中频差异指向三条候选路径：
1. 入口拆频（`C2-split-enc`）：仅对 `4–8 kHz` 入口开 `k_t=3`，保持 `0–4 kHz` 入口为 `k_t=1`，避免低频复谱相位模糊。
2. 头尾配对（`C2-ek3-head3`）：给 `low_head` 补回 `k_f=3, k_t=3`，验证 `C3` 中频更清是否来自低频头跨帧对齐。
3. 末段全局（`C2-ek3-hk3-2G64`）：在 Block 2 后补回第二层 `GlobalConvMixer(64)`，验证是否来自输出前全带谐波对齐。

公开仓已在 V10 `model.py` 新增独立字段 `high_encoder_time_kernel`。三组候选均稳在 `9.1 ms` 内，本轮一次跑齐收口。

## 1. 目标与终止条件
**目标**：回答「`C3` 中频谐波比 `C2-ek3-hk3` 更清的精确来源是什么，以及三组 `< 9.1 ms` 候选中哪一组兼得高频与中频谐波」。

**终止条件**（同时满足）：
1. 拉取公开仓并跑通 V10 全部 `24` 项单测，核验 `subset_32.json` SHA256 与 S1 逐字一致。
2. 跑完 `C2-split-enc`、`C2-ek3-head3`、`C2-ek3-hk3-2G64` 共 `3` 组 `1200` 步过拟合、反事实探针与试听导出。
3. §5 预先固定的判据 中 G0–G4 全部输出实测值与判定，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_cap_probe_s1c` 新建训练与评测脚本、日志、语谱图、试听 wav 与报告。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、S1 的 `subset_32.json` 及 `runs/v10_cap_probe_s1`、`runs/v10_cap_probe_s1b` 归档。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`subset_32.json` SHA256、三组参数核对、种子（`42`）与 GPU 精度设置。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v10_trimic_max`（含 `high_encoder_time_kernel`，`24` 项单测） | GitHub 公开仓最新 `main` |
| 子集 | S1 已冻结的 `subset_32.json`（`32` 条 `3.0 s` 满帧，零重抽） | `runs/v10_cap_probe_s1` |
| 监督目标与损失 | 与 S1/S1b 逐字一致：`target=S_FB`、`target_high=S_FF`、`gate_noisy=inputs[:, 1]`、`tri_mic_split_band_loss_config()` | `losses.py` |
| 对照锚点 | S1/S1b 已归档的 `C2`、`C2-ek3-hk3`、`C3` 指标、语谱图与试听 wav（零重跑） | S1 与 S1b 归档目录 |

上表固定本轮单变量边界。三组新候选仅相对 `C2-ek3-hk3` 改变单一结构因素，其余训练与损失配置零改动。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的测量无效。

### 4.1 拉取公开仓、复跑单测与核验子集哈希
1. 拉取公开仓最新 `main` 并记录 commit SHA，同步 `shared_tf_enhancer_v10_trimic_max` 的 `model.py` 与 `test_model.py`。
2. 运行 V10 全部 `24` 项单测：`python -m unittest shared_tf_enhancer_v10_trimic_max.test_model shared_tf_enhancer_v10_trimic_max.test_mapping shared_tf_enhancer_v10_trimic_max.test_losses shared_tf_enhancer_v10_trimic_max.test_augment -v`。
3. 校验 `subset_32.json` 的 SHA256 与 S1 报告逐字一致，确认 `blockage_prob=0.0` 与通道序 `[ffmic, fbmic, vpu]`。

### 4.2 构建 3 组微探针候选（复用 S4 主干，seed=42 独立初始化）
开训前打印三组可训练/折叠参数量与 `state` 通道数，并与下表逐字核对：

| 编号 | 相对 `C2-ek3-hk3` 的唯一改动 | 训练 / 折叠参数 | `state` 通道 | 静态内存 | 64 MHz 预测 | 回答什么问题 |
|---|---|---:|---:|---:|---:|---|
| `C2-ek3-hk3`（锚点） | S1b 归档（`enc=3, low=(5,1), high=3, 1×G96`） | 829,526 / 819,574 | 121 | 1.440 MB | 8.26 ms | 高频达标、中频略糊的参照点 |
| `C2-split-enc` | 拆频入口：`encoder=1, high_encoder=3` | 830,134 / 820,182 | 112 | 1.444 MB | 8.30 ms | 不碰 `0–4 kHz` 入口能否兼得低中高频 |
| `C2-ek3-head3` | 低频头改 `low_head_kernel=3, head_time_kernel=3` | 833,622 / 823,670 | 172 | 1.462 MB | 9.07 ms | `C3` 中频更清是否来自低频头 `k_t=3` |
| `C2-ek3-hk3-2G64` | 改 `global_after_blocks=(1, 2), dim=64, hidden=128` | 998,502 / 983,078 | 121 | 1.640 MB | 8.92 ms | `C3` 中频更清是否来自末段第二层全局 |

三组精确实例化代码如下：

```python
s4_base = dict(
    pattern="ABC", freq_rank=192, channel_hidden=128, use_time_proj=False,
    global_after_blocks=(1,), global_proj_dim=16, global_dim=96, global_hidden=192,
    low_head_freq_rank=192, channel_time_kernel=1,
)
cfg_split_enc = V10Config(
    **s4_base, low_head_kernel=5,
    encoder_time_kernel=1, high_encoder_time_kernel=3,
    head_time_kernel=1, high_head_time_kernel=3,
)
cfg_ek3_head3 = V10Config(
    **s4_base, low_head_kernel=3,
    encoder_time_kernel=3, head_time_kernel=3,
)
cfg_ek3_hk3_2g64 = V10Config(
    **{**s4_base, "global_after_blocks": (1, 2), "global_dim": 64, "global_hidden": 128},
    low_head_kernel=5, encoder_time_kernel=3,
    head_time_kernel=1, high_head_time_kernel=3,
)
```

上面三段配置对应三条独立物理假说，均无新增损失项，均稳守 `9.1 ms` 与 `1.65 MB` 预算线内。

### 4.3 执行 1200 步同口径过拟合、反事实探针与试听导出
1. 训练日程与 S1/S1b 逐字一致：`batch_size=8`、单卡 fp32、`AdamW`（`lr=3e-4`、`wd=0.0`、`clip=5.0`）、前 `800` 步恒定、后 `400` 步余弦退火至 `3e-5`，跑满 `1200` 步。
2. 每 `200` 步记录与 S1/S1b 同口径全部指标（`eval` 总损失、低带 `0–4 kHz` SI-SDR、`1.5–4 kHz` 带内 SI-SDR、STOI、三带电平比与 $\Delta_{\text{eval}}$）。
3. 第 `1200` 步在同 `8` 条 `wind` 行上跑 `run_counterfactual_probe`，记录低带 `G4 gap`（`full - zero_fb`）与 `4–8 kHz` 高频幅度误差差（`full - zero_ff`）。
4. 导出与 S1/S1b 相同的 `4` 条代表样本（须包含 `diffuse 2331` 与 `clip 25358`），将 `C2`、`C2-ek3-hk3`、`C2-split-enc`、`C2-ek3-head3`、`C2-ek3-hk3-2G64`、`C3` 六组试听 wav 与 `0–8 kHz` 语谱图并排归档。
5. 如果出现通过 §5 预先固定的判据 G0–G2 的候选，就导出综合最优者的单帧 ONNX。导出后核验 31 帧流式误差与 64 MHz 预测。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、哈希与数值稳定 | V10 `24` 项单测全过，`subset_32.json` 哈希与 S1 一致，全程零 NaN/Inf 且 $\Delta_{\text{eval}} \le 10\%$ | 停下排查代码或子集，不继续 |
| G1 | 中低频显著修复（对照 `C2-ek3-hk3`） | 低带 SI-SDR `>= +6.0 dB`、`1.5–4 kHz` 带内 SI-SDR `>= +0.7 dB` 且 STOI `>= 0.840` | 判定纯数值恢复未达线，结合 G4 语谱图与试听排序定因 |
| G2 | 高频保持 `ek3 / C3` 水准 | `4–8 kHz` 电平比 `>= -2.0 dB` 且高频 `full - zero_ff` 差优于 `-4.0 dB` | 判定该改法丢掉了 `FF` 高频通路 |
| G3 | 低带 `FB` 利用与流式核验 | 三组低带 `G4 gap >= +14.0 dB`。若存在 G0–G2 全过候选，导出其单帧 ONNX 的 31 帧流式误差 `< 1e-5` 且 64 MHz 预测 `< 9.5 ms` | 补查门控或导出脚本 |
| G4 | 六方归因、试听包与 `70k` 路由 | 产出六方并排指标表、反事实表、含 `2331` 与 `25358` 的试听包及 `0–8 kHz` 语谱图，给出 `C3` 中频归因与 `70k` 唯一推荐 | 补齐试听与归因后停下等验收 |

上述判据在观测前冻结，不得根据曲线事后修改阈值。

## 6. 明确禁止
- 禁止重跑 S1 的 `C0–C4` 或 S1b 的 `C2-hk3`、`C2-ek3-hk3`，禁止重抽 `subset_32` 或启动 `70k` 长训。
- 禁止修改 `losses.py`、调整损失权重或开启堵孔增强（`blockage_prob` 恒为 `0.0`）。
- 禁止把高频 ERB 从 `32` 扩到 `64`，禁止改用 `max(|S_FB|, |S_FF|)` 作为高频目标。
- 禁止覆盖 `runs/v10_cap_probe_s1` 与 `runs/v10_cap_probe_s1b` 归档，禁止向公开仓回传内网音频或实测明细。

## 7. 交付与停点
- 公开仓 commit SHA、`subset_32.json` SHA256、`24` 项单测计数与三组参数核对表。
- `C2`、`C2-ek3-hk3`、`C2-split-enc`、`C2-ek3-head3`、`C2-ek3-hk3-2G64`、`C3` 六方 `1200` 步指标并排表与反事实双带对照表。
- 包含 `diffuse 2331` 与 `clip 25358` 的六方试听清单、`0–8 kHz` 语谱图及条件导出的单帧 ONNX 核验记录。
- G0–G4 逐条判定、`C3` 中频清晰度主因归因与唯一 `70k` 候选推荐。完成后停下等验收，不自行启动 `70k` 长训。

## 8. 变更记录
- 2026-12-04：创建 V10-CapProbe-S1c 三组微探针规格。针对 S1b 试听反馈（`C2-ek3-hk3` 高频接近 `C3` 但中频谐波略糊于 `C3`），单变量并排验证 `C2-split-enc`（`8.30 ms`）、`C2-ek3-head3`（`9.07 ms`）与 `C2-ek3-hk3-2G64`（`8.92 ms`）。
