---
title: "V10-CapProbe-S1b：S4高频因果卷积微探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-04
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-CapProbe-S1b：S4高频因果卷积微探针
> [!abstract] 任务卡
> - **一句话任务**：复用S1子集跑2组S4高频k_t=3微探针，验证兼得C2中低频与C3高频
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v10_trimic_max` 最新 commit 与 S1 归档 `subset_32.json`
> - **允许改**：在独立目录新增微探针配置、训练脚本、日志、试听对照与诊断报告
> - **禁止改**：V10 原目录源码、`losses.py`、S1 已冻结的 `subset_32.json` 与 `C0–C4` 归档产物
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 S1 的数值与人工试听结论。上游见 [[V10-CapProbe-S1_三麦低复用候选与V10因果卷积容量探针]]。
S1 已定型分频段双目标（`0–4 kHz S_FB + 4–8 kHz S_FF`）与甜点主干 `C2 (S4)`（低带 `+6.69 dB`、中频 `+1.37 dB`、STOI `0.849`、`7.76 ms`）。
但 `diffuse 2331` 与 `clip 25358` 试听显示：`C2` 高频偏保守（`-7.23 dB`，FF 依赖 `-0.73 dB`），而带 `k_t=3` 的 `C3` 高频最好（`+0.51 dB`，FF 依赖 `-6.15 dB`）。
按声学与算力核算，高频 ERB 保持 `32` 带不动（扩至 `64` 带会全网涨 `20%` 耗时），且不改用 `max(S_FB, S_FF)` 以免引入耳道共振峰。

公开仓现已在 V10 `model.py` 新增独立字段 `high_head_time_kernel`。
本轮用约 `25` 分钟单卡微探针，验证在 `C2 (S4)` 上仅开高频（或头尾）`k_t=3` 能否同时保住 `C2` 低中频与 `C3` 高频。

## 1. 目标与终止条件
**目标**：回答「`S4` 仅给 `high_head` 开 `k_t=3`（`8.07 ms`）或同时给 `encoder` 开 `k_t=3`（`8.26 ms`），能否把 `4–8 kHz` 拉近 `C3` 且不掉 `C2` 的 `0–4 kHz` 优势」。

**终止条件**（同时满足）：
1. 拉取公开仓并跑通 V10 全部 `23` 项单测，核验 `subset_32.json` SHA256 与 S1 逐字一致。
2. 跑完 `C2-hk3` 与 `C2-ek3-hk3` 共 `2` 组 `1200` 步过拟合、反事实探针与试听导出。
3. §5 预先固定的判据 中 G0–G4 全部输出实测值与判定，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_cap_probe_s1b` 新建训练与评测脚本、日志、语谱图、试听 wav 与报告。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、S1 的 `subset_32.json` 与 `runs/v10_cap_probe_s1` 任何文件。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`subset_32.json` SHA256、模型参数量核对、种子（`42`）与 GPU 精度设置。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v10_trimic_max`（含 `high_head_time_kernel`，`23` 项单测） | GitHub 公开仓最新 `main` |
| 子集 | S1 已冻结的 `subset_32.json`（`32` 条 `3.0 s` 满帧，零重抽） | `runs/v10_cap_probe_s1` |
| 监督目标与损失 | 与 S1 逐字一致：`target=S_FB`、`target_high=S_FF`、`gate_noisy=inputs[:, 1]`、`tri_mic_split_band_loss_config()` | `losses.py` |
| 对照锚点 | S1 已归档的 `C2 (S4)` 与 `C3 (V10-B)` 指标、语谱图与试听 wav（无需重跑） | S1 报告与目录 |

上表固定本轮单变量边界。两新组与 S1 归档的 `C2`/`C3` 仅差 `encoder_time_kernel` 与 `high_head_time_kernel`。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的测量无效。

### 4.1 拉取公开仓、复跑单测与核验子集哈希
1. 拉取公开仓最新 `main` 并记录 commit SHA，同步 `shared_tf_enhancer_v10_trimic_max` 的 `model.py` 与 `test_model.py`。
2. 运行 V10 全部 `23` 项单测：`python -m unittest shared_tf_enhancer_v10_trimic_max.test_model shared_tf_enhancer_v10_trimic_max.test_mapping shared_tf_enhancer_v10_trimic_max.test_losses shared_tf_enhancer_v10_trimic_max.test_augment -v`。
3. 校验 `subset_32.json` 的 SHA256 与 S1 报告逐字一致，确认 `blockage_prob=0.0` 与通道序 `[ffmic, fbmic, vpu]`。

### 4.2 构建 2 组微探针候选（复用 S4 主干，low_head 恒为 k_t=1）
两组均从 `seed=42` 独立随机初始化，开训前打印参数量并与下表逐字核对：

| 编号 | 相对 `C2 (S4)` 的唯一改动 | 训练 / 折叠参数 | `state` 通道 | 静态内存 | 64 MHz 预测 | 回答什么问题 |
|---|---|---:|---:|---:|---:|---|
| `C2`（锚点） | S1 归档（`enc=1, low=1, high=1`） | 827,606 / 817,654 | 96 | 1.417 MB | 7.76 ms | 低中频基准与高频下界 |
| `C2-hk3` | 仅 `high_head_time_kernel=3` | 828,374 / 818,422 | 109 | 1.428 MB | 8.07 ms | 仅高频头 `k_t=3` 能否拉起 `4–8 kHz` |
| `C2-ek3-hk3` | `encoder_time_kernel=3` 且 `high_head_time_kernel=3` | 829,526 / 819,574 | 121 | 1.440 MB | 8.26 ms | 入口 `k_t=3` 是否进一步拉高频且不伤中低频 |

两组精确实例化代码如下：

```python
s4_base = dict(
    pattern="ABC", freq_rank=192, channel_hidden=128, use_time_proj=False,
    global_after_blocks=(1,), global_proj_dim=16, global_dim=96, global_hidden=192,
    low_head_freq_rank=192, low_head_kernel=5, channel_time_kernel=1, head_time_kernel=1,
)
cfg_c2_hk3 = V10Config(**s4_base, encoder_time_kernel=1, high_head_time_kernel=3)
cfg_c2_ek3_hk3 = V10Config(**s4_base, encoder_time_kernel=3, high_head_time_kernel=3)
```

上面两段配置严格保留 `C2` 的 `low_head`（`k_f=5, k_t=1`）与中段宽全局混合，只消融高频与入口时间核。

### 4.3 执行 1200 步同口径过拟合、反事实探针与试听导出
1. 训练日程与 S1 逐字一致：`batch_size=8`、单卡 fp32、`AdamW`（`lr=3e-4`、`wd=0.0`、`clip=5.0`）、前 `800` 步恒定、后 `400` 步余弦退火至 `3e-5`，跑满 `1200` 步。
2. 每 `200` 步记录与 S1 同口径全部指标（`eval` 总损失、低带 `0–4 kHz` SI-SDR、`1.5–4 kHz` 带内 SI-SDR、STOI、三带电平比与 $\Delta_{\text{eval}}$）。
3. 第 `1200` 步在同 `8` 条 `wind` 行上跑 `run_counterfactual_probe`，记录低带 `G4 gap`（`full - zero_fb`）与 `4–8 kHz` 高频幅度误差差（`full - zero_ff`）。
4. 导出与 S1 相同的 `4` 条代表样本（须包含 `diffuse 2331` 与 `clip 25358`），将 `C2`、`C2-hk3`、`C2-ek3-hk3`、`C3` 四组试听 wav 与 `0–8 kHz` 语谱图并排归档。
5. 如果出现胜出者且 §5 预先固定的判据 G0–G3 全过，就用 `export_onnx.py` 导出单帧 ONNX。导出产物留作上板复测输入。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、哈希与数值稳定 | V10 `23` 项单测全过，`subset_32.json` 哈希与 S1 一致，全程零 NaN/Inf 且 $\Delta_{\text{eval}} \le 10\%$ | 停下排查代码或子集，不继续 |
| G1 | 低中频不丢 `C2` 优势 | 相对 `C2` 锚点：低带 SI-SDR 降幅 `<= 0.4 dB`（`>= +6.29 dB`），`1.5–4 kHz` 带内 SI-SDR `>= +0.8 dB`，STOI `>= 0.835` | 判定 `k_t=3` 伤及低中频，停下复盘 |
| G2 | 高频显著改善并吃进 `FF` | `4–8 kHz` 电平比相对 `C2`（`-7.23 dB`）提升 `>= +4.0 dB`（即 `>= -3.2 dB`），且高频 `full - zero_ff` 差优于 `-2.5 dB` | 判定高频瓶颈不在 `k_t=3`，回查末段全局或损失权重 |
| G3 | 低带 `FB` 利用与流式核验 | 低带 `G4 gap >= +14.0 dB`。若 G0–G2 全过，胜出配置导出单帧 ONNX 的 31 帧流式误差 `< 1e-5` 且 64 MHz 预测 `< 8.5 ms` | 补查门控或导出脚本 |
| G4 | 四方试听与路由结论 | 产出 `C2 / C2-hk3 / C2-ek3-hk3 / C3` 四方并排表与试听包（含 `2331`、`25358`），明确推荐进入 `70k` 主训的唯一配置 | 补齐试听后停下等验收 |

上述判据在观测前冻结，不得根据曲线事后修改阈值。

## 6. 明确禁止
- 禁止在本轮重跑 `C0–C4`、重抽 `subset_32` 或启动 `70k` 长训。
- 禁止把高频 ERB 从 `32` 扩到 `64`，禁止改用 `max(|S_FB|, |S_FF|)` 作为高频目标。
- 禁止开启堵孔增强（`blockage_prob` 恒为 `0.0`）或修改 `losses.py` 源码。
- 禁止覆盖 `runs/v10_cap_probe_s1` 归档文件，禁止向公开仓回传内网音频或实测明细。

## 7. 交付与停点
- 公开仓 commit SHA、`subset_32.json` SHA256、`23` 项单测计数与参数核对表。
- `C2`、`C2-hk3`、`C2-ek3-hk3`、`C3` 四方 `1200` 步指标并排表与反事实双带对照表。
- 包含 `diffuse 2331` 与 `clip 25358` 的四方试听清单、`0–8 kHz` 语谱图及条件导出的单帧 ONNX 核验记录。
- G0–G4 逐条判定与唯一 `70k` 候选推荐。完成后停下等验收，不自行启动 `70k` 长训。

## 8. 变更记录
- 2026-12-04：创建 V10-CapProbe-S1b 微探针规格。针对 S1 试听反馈（`C2` 低中频最佳、`C3` 高频最佳），单变量验证 `C2-hk3`（`8.07 ms`）与 `C2-ek3-hk3`（`8.26 ms`）的高频拉升效果。
