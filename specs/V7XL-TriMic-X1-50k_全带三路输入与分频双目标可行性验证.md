---
title: "V7XL-TriMic-X1-50k：全带三路输入与分频双目标可行性验证"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-08
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7XL-TriMic-X1-50k：全带三路输入与分频双目标可行性验证
> [!abstract] 任务卡
> - **一句话任务**：钉死V7 XL主干改全带三路输入与分频双目标损失，训满50k验证不伤中低频且升高频
> - **执行方**：内网 Agent
> - **基线**：内网归档 `n37@50k`（`V7 XL` 主干）与公开仓 `8816153` 的 `losses.py`
> - **允许改**：在独立目录 `runs/v7xl_trimic_x1_50k` 新增模型封装、训练、评测与报告脚本
> - **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、`n37@50k` 原件与并行线 `runs/v7xl_trimic_x2_50k/`
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 `V10-TriMic-Map-LossFix-15k` 与 `V10-TriMic-ABCD-20k` 实测复盘。
此前所有三麦实验同时改动架构、输入通道与损失，始终缺少 `V7 XL` 本尊的中间对照。
`LossFix-15k` 证实 `S4` 主干改损失后仍落后 `n37@50k` `0.81 dB`。
本单暂不考虑端侧 `10 ms` 预算，先在 `V7 XL` 原生主干上验证全带三路输入与分频双目标损失的可行性。
本单与 [[V7XL-TriMic-X2-50k_低频隔离FF输入与分频双目标可行性验证]] 并行。两组对照用于拆清 `FF` 低频输入影响。

## 1. 目标与终止条件
**目标**：保持 `V7 XL` 主干不变，仅改全带三路输入、`4–8 kHz` 双麦复融合与分频双目标无门控损失。
验证该配置跑满 `50k` 后，能否显著提升 `4–8 kHz` 高频，同时保住 `n37@50k` 的 `0–4 kHz` 谐波与指标。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 前置核验，完成 `V7 XL` 主干对齐与三麦数据配比统计。
2. 从零跑满 `50k` 步，每 `10k` 步产出全带与三频段拆账指标，不因 `10k` 早期纯噪线中断。
3. 交付并排表、三频段拆账、同 `8` 条实录试听与局部语谱图，按 §7 交付与停点 停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v7xl_trimic_x1_50k` 新增模型封装、训练、评测、试听与报告产物。
- **禁止改**：公开仓 `shared_tf_enhancer_v10_trimic_max/` 源码、`n37@50k` 归档与并行线 `runs/v7xl_trimic_x2_50k/`。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`n37@50k` 配置快照、种子（`42`）、GPU 拓扑与有效 batch 口径。
- 通道序固定 `[ffmic, fbmic, vpu]`，严禁向训练模式批归一化（BN）传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 主干架构 | 1:1 复刻内网 `n37@50k`（`V7 XL`）主干与极简 `low_head`，不加 `Global` 或 `k_t=3` | 内网 `n37@50k` 归档 |
| 输入与高频头 | 全带 `0–8 kHz` 入口 `Conv2d(6→dim, (3,1))` 接 `[FF, FB, VPU]`，高频头改 `dual_complex`（4 通道） | 本单最小接口改动 |
| 监督与损失 | `target=S_FB`、`target_high=S_FF`，`NoGate-SymPhase` 损失（`0–4 kHz` 与 `n37` 逐字一致） | 公开仓 `losses.py` |
| 训练管线 | 全量三麦 `normal` 训练集与非对称加噪（`blockage_prob=0.0`），开训前统计场景占比 | 内网训练管线 |
| 对照锚点 | 同批料 `n37@50k`（`V7 XL` 2ch）、`Map@60k`、`L2@12k` 与并行线 `X2@50k` | 冻结批料 `0d2719b65dbcaa96` |

上表固定 `X1` 控制变量边界。本单不设端侧 `10 ms` 与内存约束，不导出单帧 ONNX（开放神经网络交换格式）。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 锁定 V7 XL 主干、搭建 X1 接口与统计数据配比（G0）
1. 读取内网 `n37@50k` 权重与配置，导出并打印完整超参（`pattern`、`num_freqs`、`low_bins`、`high_bands`、`dim`、`hidden_dim`、`freq_rank`、`channel_hidden`、`low_head`），写入 `g0_v7xl_arch.json`。
2. 在独立目录封装 `V7XLTriMicX1`，保持主干与 `low_head` 逐层一致，仅改两处接口：
   - 入口 `encoder` 改为 `Conv2d(6, dim, (3, 1), padding=(1, 0))`，全带输入 `[FF, FB, VPU]`。
   - 高频 `high_head` 改为 `Conv2d(dim, 4, (3, 1), padding=(1, 0))`，按 `Y_high = M_FF * X_FF + M_FB * X_FB` 融合 `4–8 kHz`。权重用 `std=1e-3` 正态初始化，偏置仅 `bias[0]=initial_gain`，其余为 `0.0`。
3. 对 `X1` 执行 `15` 帧逐帧流式等价校验，断言输出与状态最大绝对误差均 `< 1e-5`。
4. 按下段代码实例化统一损失，打印全字段并断言 `FF门控均值 == 1.0` 且前向零 NaN：

```python
from dataclasses import replace
from shared_tf_enhancer_v10_trimic_max.losses import (
    HarmonicHybridLoss,
    tri_mic_split_band_loss_config,
)

loss_cfg = replace(
    tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112),
    snr_gate_enabled=False,
    phase_deriv_weight=0.15,
    if_weight=None,
    gd_weight=None,
)
```

上面配置在 `0–4 kHz` 与纯阶段 1 `n37` 的对称复谱、幅度和群延迟监督逐字一致，仅新增 `4–8 kHz` 的 `S_FF` 幅度目标。

5. 抽样统计当前三麦训练集 `2000` 条样本的场景占比（风噪、地铁、常规低 SNR、纯噪），与 `n37` 历史占比并排写入 `g0_data_mix.json`。

### 4.2 从零运行 50k 步主训（不设 10k 误停）
1. 从 `seed=42` 随机初始化，严禁加载 `n37@50k` 或任何旧权重。
2. 沿用全量三麦训练管线、fp32、有效 batch `128` 与 `blockage_prob=0.0`，验证首步双靶 `S_FF` 与 `S_FB` 相对差 `> 0.05`。
3. 参数更新器固定为 `AdamW`（`weight_decay=1e-4`、`max_grad_norm=5.0`）。前 `2000` 步由 `1e-5` 线性预热至 `3e-4`，后 `48000` 步余弦退火至 `1e-5`，跑满 `50k` 步。
4. 每 `10k` 步存档（`10k/20k/30k/40k/50k` 共 5 点），在冻结批料 `battery_batches.pt`（SHA256 `0d2719b65dbcaa96`）上评测。
5. 第 `10k` 步仅记录纯噪 `ratio_2k` 与 `out_power`，不设 `-75 dB` 杀训线。如果出现 NaN、Inf 或 `ratio_2k > -45.0 dB` 真实发散，就立即暂停并回报。

### 4.3 三频段拆账、实录试听与可行性裁决
1. 在每个 `10k` 存档点与终点 `50k`，同步计算 `X1` 与 `n37@50k`、`Map@60k`、`L2@12k` 的全带及三频段指标：
   - 全带：`subway_mix` 与 `snr_m5` 的 `comp` 与 `S_FB` 双参考口径 SI-SDR 和 STOI，`pure` 的 `ratio_2k`、`out_power` 与 `4–8 kHz` 净压噪。
   - 三频段拆账：`0–1.5 kHz`（对 `S_FB`）、`1.5–4 kHz`（对 `S_FB`）、`4–8 kHz`（对 `S_FF`）的带内 SI-SDR、压缩幅度误差与电平比。
   - 反事实探针：风噪低带 `G4 gap`（`full - zero_fb`）与高频 `full - zero_ff`（如实记录，越负代表 `FF` 贡献越大）。
2. 复用同 `8` 条实录地铁、强风与常规语音样本，导出 `X1@50k`、`n37@50k`、`Map@60k`、`L2@12k` 试听 wav。
3. 导出 `0–1.5 kHz` 放大、`1–4 kHz` 放大与 `0–8 kHz` 全带三组语谱图，重点核查中低频谐波是否无损与高频是否饱满。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 主干对齐、流式与去门控核验 | `X1` 主干与 `n37@50k` 逐层一致，15 帧流式误差 `< 1e-5`，`FF门控均值 == 1.0`，数据占比表已落盘 | 停下排查结构或配置，不开训 |
| G1 | 纯噪压制不劣于 `n37@50k` | `50k` 终点 `ratio_2k <= -82.0 dB`、`out_power <= 3.1e-7`、`4–8 kHz` 净压噪 `>= 35 dB` | 保留曲线并停下复盘高频融合泄漏 |
| G2 | 中低频保真线（不伤 `0–4 kHz`） | `50k` 终点 `0–4 kHz` 对 `S_FB` 的 SI-SDR 相对 `n37@50k` 降幅 `<= 0.30 dB`，且 `subway_mix STOI >= 0.870` | 判定全带三路或分频损失伤及中低频，停下与 `X2` 对照归因 |
| G3 | 高频净收益线（显著超 `n37@50k`） | `4–8 kHz` 对 `S_FF` 的压缩幅度误差明显低于 `n37@50k` 且电平比净升 `>= +2.0 dB`，风噪低带 `gap >= +12.0 dB` | 记录差值，判断高频是否因对称权重保守 |
| G4 | 交付完整与三频段归因 | 产出 `10k–50k` 曲线、三频段拆账表、数据占比差账、实录试听与三组语谱图，给出与 `X2` 并排的清晰结论 | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据训练曲线事后修改阈值。

## 6. 明确禁止
- 禁止改动 `V7 XL` 主干块数、通道宽度或引入 `GlobalConvMixer`、`LowFreqHarmonicHead` 与因果 `k_t=3` 卷积。
- 禁止修改公开仓 `shared_tf_enhancer_v10_trimic_max/` 源码。
- 禁止加载 `n37@50k` 权重初始化，禁止开启 `snr_gate_enabled=True`、堵孔增强或判别器（GAN）。
- 禁止调整 `high_band_weight` 或 `high_under_est_weight` 大于 `1.0`，本轮保持与 `n37` 一致的对称权重。
- 禁止覆盖 `n37@50k`、`V10` 历史归档或并行线 `runs/v7xl_trimic_x2_50k/` 产物。

## 7. 交付与停点
- 公开仓 commit SHA、`g0_v7xl_arch.json`、`g0_data_mix.json`、流式核验日志与 `step_50000.pt` SHA256。
- `10k–50k` 全量轨迹表，以及含 `n37@50k`、`Map@60k`、`L2@12k` 的全带加三频段拆账并排表。
- 同 `8` 条实录样本的试听 wav 清单，以及 `0–1.5 kHz`、`1–4 kHz` 与 `0–8 kHz` 三组语谱图。
- §5 预先固定的判据 G0–G4 逐条判定与损失可行性结论。完成后停下等验收，不自行改参重训。

## 8. 变更记录
- 2026-12-08：创建 V7XL-TriMic-X1-50k 规格。暂不限端侧算力，钉死 `V7 XL` 主干验证三路输入与分频损失，与 `X2` 并行对照。
