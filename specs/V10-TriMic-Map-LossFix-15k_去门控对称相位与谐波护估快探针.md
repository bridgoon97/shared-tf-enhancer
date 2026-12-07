---
title: "V10-TriMic-Map-LossFix-15k：去门控对称相位与谐波护估快探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-07
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-TriMic-Map-LossFix-15k：去门控对称相位与谐波护估快探针
> [!abstract] 任务卡
> - **一句话任务**：从Map 50k起跑15k步去门控微调，剥离损失不对称对低中频谐波的抑制影响
> - **执行方**：内网 Agent
> - **基线**：公开仓 `shared_tf_enhancer_v10_trimic_max`（`16f56c3`）与 `V10-Map` `step_50000.pt`
> - **允许改**：在独立目录 `runs/v10_trimic_map_lossfix_15k` 新增训练、评测与报告脚本
> - **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码与历史 `V10-Map`、`DF3`、`V7 XL` 归档
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V10-TriMic-Map-S1_分频入口纯Mapping70k主训]] 实测报告与人工试听复核。
`V10-Map` 将 `ratio_2k` 压至 `-87.27 dB`，将 `out_power` 压至 `1.31e-7`（低于 `V7 XL` 的 `3.12e-7`）。
实听显示 `V10-Map` 在 `0–1 kHz` 谐波偏糊，在 `1–4 kHz` 低信噪比偏抑制，弱于纯阶段 1 `V7 XL`。
同时 `subway_mix STOI` 从 `50k` 的 `0.8655` 回落至 `70k` 的 `0.8528`，下降 `0.0127`。

对照源码定位两项损失失衡：
1. `snr_gate_enabled=True` 在低信噪比下把活跃谐波复谱权重砍至 `0.24` 以下，而谷底与静音锁死 `1.0`。
2. `gd_weight=0.03` 再乘门控使群延迟几乎归零，削弱 `0–4 kHz` 频域谐波锐度。
3. 上轮 G3 中 `full - zero_ff = -1.27 dB` 实际弱于 `-2.5 dB`（越负表示 `FF` 贡献越大），高频略保守。

本轮固定模型与权重起点 `step_50000.pt`，零改源码，并行跑 `L1` 与 `L2` 两组 `15k` 步单变量微调。
同时将 G1 的 `out_power` 阈值对齐同批料 `V7 XL` 实测线（`<= 3.1e-7`），避免继续过度压噪。

## 1. 目标与终止条件
**目标**：验证关闭 `FB` 门控、还原对称群延迟与瞬时频率，以及叠加温和 `1–8 kHz` 护估后，能否在不反弹底噪的前提下，把 `0–1 kHz` 锐度与 `1–4 kHz` 谐波恢复拉齐纯阶段 1 `V7 XL`。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 前置核验后，再启动 `L1` 与 `L2` 微调。
2. `L1` 与 `L2` 各完成 `15k` 步微调，每 `3k` 步产出完整电池指标与反事实探针。
3. 输出五方并排指标表、实录试听包与局部语谱图，按 §7 交付与停点 留档并停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_trimic_map_lossfix_15k` 新增配置、训练、评测、语谱与报告产物。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、`runs/v10_trimic_map_s1_70k/` 与并行线 `runs/v10_trimic_abcd_20k/`。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`step_50000.pt` SHA256、种子（`42`）、GPU 拓扑与有效 batch 口径。
- 通道序固定 `[ffmic, fbmic, vpu]`，严禁向训练模式批归一化（BN）传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码与模型 | `shared_tf_enhancer_v10_trimic_max`（`16f56c3`）+ `config_s4_split_map.yaml`（`820,182` 折叠参数） | 公开仓当前 `main` |
| 起始权重 | `runs/v10_trimic_map_s1_70k` 归档的 `step_50000.pt`（STOI 峰值 `0.8655`） | 上轮归档 |
| 训练管线 | 与 `V10-Map-S1` 逐字一致的全量三麦 `normal` 训练集与非对称加噪（`blockage_prob=0.0`） | 内网训练管线 |
| 监督目标 | 分频段双目标：`target=S_FB`（`0–4 kHz`）、`target_high=S_FF`（`4–8 kHz`） | 同步双通道目标 |
| 对照锚点 | 同批料归档 `Map@50k`、`Map@60k`、`Map@70k`、`V7 XL (n37@50k)` 与 `v9@70k` | 已有同口径评测 |

上表固定本轮单变量边界。模型架构、数据管线与起始权重保持不变，仅变更损失配置。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 核验代码基线、起始权重与两组损失快照（G0）
1. 核对 `shared_tf_enhancer_v10_trimic_max/` 工作树干净，记录 commit SHA 与 `step_50000.pt` SHA256。
2. 复用 `config_s4_split_map.yaml`，断言 `low_df_order=0`、折叠参数 `820,182`、`state=112`。
3. 按下段代码实例化 `L1` 与 `L2` 损失配置，打印全部字段并写入 `g0_loss_snapshot.json`：

```python
from dataclasses import replace
from shared_tf_enhancer_v10_trimic_max.losses import (
    HarmonicHybridLoss,
    tri_mic_split_band_loss_config,
)

base_loss = tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112)
loss_l1 = replace(
    base_loss,
    snr_gate_enabled=False,
    phase_deriv_weight=0.15,
    if_weight=None,
    gd_weight=None,
)
loss_l2 = replace(
    loss_l1,
    harmonic_start_bin=32,
    harmonic_end_bin=128,
    harmonic_band_weight=1.6,
    high_under_est_start_bin=32,
    high_under_est_weight=1.20,
)
```

上面 `L1` 还原纯阶段 1 `V7 XL` 的 `0–4 kHz` 对称复谱与群延迟监督。`L2` 在 `L1` 上额外聚焦 `1–4 kHz` 谐波带，并对 `1–8 kHz` 活跃区加 `1.20` 倍温和欠估权重。

4. 在 1 批 `wind` 与 1 批 `pure` 数据上各跑 1 次前向，断言 `L1` 与 `L2` 的 `FF门控均值 == 1.0` 且无 NaN。

### 4.2 并行运行 L1 与 L2 各 15k 步微调与第 3k 步早期熔断核查
1. 两组分别加载 `step_50000.pt` 模型权重，重置 `AdamW` 优化器状态（`weight_decay=1e-4`、`max_grad_norm=5.0`）。
2. 学习率日程固定：前 `500` 步由 `1e-5` 线性预热至 `1e-4`，后 `14500` 步余弦退火至 `1e-5`，跑满 `15k` 步。
3. 保持有效 batch `128`、种子 `42`、fp32 与 `blockage_prob=0.0`，每 `3k` 步存档（`3k/6k/9k/12k/15k` 共 5 点）。
4. 每点运行全口径电池（`subway_mix`、`snr_m5`、`snr_p5`、`pure`）与风噪双带反事实探针（低带 `G4 gap` 与高频 `full - zero_ff`）。
5. **第 `3k` 步早期纯噪核查**：检查 `ratio_2k`、`out_power` 与 `4–8 kHz` 净压噪。如果任一组出现 `ratio_2k > -76.0 dB` 或 `out_power > 5.0e-7`，就立即暂停该组并回报。

### 4.3 优选对比、实录试听与归因收口
1. 分别在 `L1` 与 `L2` 的 `9k/12k/15k` 中选出各自最佳权重（记录 SHA256）。
2. 输出 `L1`、`L2`、`Map@50k`、`Map@60k`、`V7 XL (n37@50k)`、`v9@70k` 六方并排指标表。
3. 复用 `V10-Map-S1` 的同 `8` 条实录地铁与强风样本，导出 `L1`、`L2`、`Map@50k`、`Map@60k`、`V7 XL` 试听 wav。
4. 同步导出 `0–1.5 kHz` 局部放大语谱图与 `0–8 kHz` 全带语谱图，重点标出低频基频锐度与 `1–4 kHz` 谐波条纹变化。
5. 本轮不导出单帧 ONNX（开放神经网络交换格式），等待验收后与线 B 结论合并决策。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 基线、配置与去门控核验 | 代码工作树干净，`low_df_order=0`，`state=112`，`L1/L2` 的 `FF门控均值 == 1.0` 且前向零 NaN | 停下排查配置或路径，不开训 |
| G1 | 纯噪压制不劣于 `V7 XL` | `ratio_2k <= -82.0 dB`、`out_power <= 3.1e-7`（同批料 `V7 XL` 为 `3.12e-7`）、`4–8 kHz` 净压噪 `>= 35 dB` | 第 `3k` 步超熔断线则停下复盘护估权重 |
| G2 | 消除回落并逼近 `V7 XL` | `L1` 或 `L2` 至少 `1` 组满足：`subway_mix STOI >= 0.873` 且 `subway_mix SI-SDR >= 9.0 dB`（较 `Map@60k` 净升 `>= +0.41 dB`） | 判定损失非唯一瓶颈，保留曲线并与线 B 架构探针汇总 |
| G3 | 双麦利用与低中频锐度 | 风噪低带 `G4 gap >= +12.0 dB`。高频 `full - zero_ff <= -2.5 dB`（越负表示 `FF` 贡献越大，禁止判反符号）。`0–1.5 kHz` 与 `1–4 kHz` 语谱明显锐于 `Map@60k` | 记录 `L1` 与 `L2` 差值并停下等人工复核 |
| G4 | 交付完整与明确分流 | 产出 `3k–15k` 轨迹、六方表、试听包与双频段语谱图，给出是否直接用胜出损失定型 `S4` 的结论 | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据微调曲线事后修改阈值。

## 6. 明确禁止
- 禁止修改 `shared_tf_enhancer_v10_trimic_max/` 下任何源码或 YAML 文件。
- 禁止从 `step_70000.pt` 或随机初始化启动本单微调，必须从 `step_50000.pt` 启动。
- 禁止开启堵孔增强（`blockage_prob=0.0`）或启用判别器（GAN）对抗损失。
- 禁止把 `full - zero_ff` 的数值方向判反（`-1.27 dB` 劣于 `-2.5 dB`，`-3.0 dB` 优于 `-2.5 dB`）。
- 禁止覆盖 `V10-Map-S1`、`V10-DF3`、`V7 XL` 或并行线 `runs/v10_trimic_abcd_20k` 的任何产物。

## 7. 交付与停点
- 公开仓 commit SHA、`step_50000.pt` SHA256、`g0_loss_snapshot.json` 与 `L1/L2` 最佳权重 SHA256。
- `L1` 与 `L2` 的 `3k–15k` 全量曲线（含第 `3k` 步纯噪核查）与六方并排指标表。
- 同 `8` 条实录样本的五方试听 wav 清单、`0–1.5 kHz` 放大语谱图与 `0–8 kHz` 全带语谱图。
- §5 预先固定的判据 G0–G4 逐条判定，以及与并行线 B 的协同建议。完成后停下等验收，不自行启动 `70k` 重训。

## 8. 变更记录
- 2026-12-07：创建 V10-TriMic-Map-LossFix-15k 规格。承接 `V10-Map-S1` 实测（`50k→70k` STOI 掉 `0.0127`、实听低中频偏糊/抑制、G3 `full - zero_ff = -1.27 dB` 判反），将 G1 `out_power` 对齐同批料 `V7 XL` 线，验证去门控对称相位与温和护估微调。
