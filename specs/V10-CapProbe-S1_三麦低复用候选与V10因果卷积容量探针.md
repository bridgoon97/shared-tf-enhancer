---
title: "V10-CapProbe-S1：三麦低复用候选与V10因果卷积容量探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-03
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-CapProbe-S1：三麦低复用候选与V10因果卷积容量探针
> [!abstract] 任务卡
> - **一句话任务**：在分频段双目标下过拟合对比V9与S2、S4、V10-B、V10-C，并加C3-SFF拆解目标收益
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v9_trimic`、`shared_tf_enhancer_v10_trimic_max` 与三麦管线
> - **允许改**：新增探针脚本、模型配置快照、日志、语谱图与诊断报告（独立目录）
> - **禁止改**：V9/V10 原目录源码、`erb.py`、`losses.py`、`augment.py`、数据管线与旧归档权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7-CapProbe-S0_容量验证与浅宽ABAB过拟合诊断]]。
本单衔接 [[V9-TriMic-S1B-Fix_活跃区门控修复与S1B极简损失快探针]]。
架构预算依据 [[芯片64MHz时延计算定律_完整版_2026-12-02]]。
S0 实测表明 V7 `286K` 容量偏紧，且 `ABAB` 路线因共享 BN（批归一化）失配已淘汰。
`V9-TriMic-S1B-Fix` 已完成实测：纯噪压制大幅恢复（`ratio_2k` 从 `-61.97` 升至 `-77.21 dB`），G1 也排除了 `FF` 标签底噪（`+0.27 dB`）。
但试听仍显示：全带 `S_FF` 监督下高频饱满，中频谐波清晰度仍弱于此前用 `S_FB` 做目标的 `n37`。

因此本轮将主目标切换为**分频段双目标**（`0–4 kHz` 对齐 `S_FB` 配 `FB` 活跃区门控，`4–8 kHz` 对齐 `S_FF`，`3.5–4.5 kHz` 幅度余弦平滑）。
同时补 `1` 组单点对照 `C3-SFF`，定量拆开「分频段目标收益」与「架构扩容收益」。本轮不启动 `70k` 长训。

## 1. 目标与终止条件
**目标**：用约 `1.8` 小时短训回答四个问题。
一是分频段目标下，`S2`、`S4`、`V10-B`、`V10-C` 相对三麦 `V9` 基线（`287K`）各自带来多少拟合与谐波收益。
二是 `6.7–7.6 ms` 甜点（`S2`/`S4`）与 `10 ms` 上限（`V10-B`/`V10-C`）差距多大，决定直训甜点还是先训上限再蒸馏。
三是通过 `C3` 与 `C3-SFF` 并排对照，确认分频段目标能否显著拉清 `1.5–4 kHz` 谐波且 `4 kHz` 衔接自然。
四是 `power_epsilon = 1e-3` 是否仍压低 `1.5–4 kHz` 电平。

**终止条件**（同时满足）：
1. 固定三麦 `32` 条高噪子集，跑完分频段 `C0–C4` 共 `5` 组、单点对照 `C3-SFF`（及条件项 `C3-eps`）的 `1200` 步过拟合对照。
2. §5 预先固定的判据 中 G0–G5 全部输出实测值、语谱图、试听清单、反事实结果与路由结论。
3. 产物按 §7 交付与停点 留档，停下等待验收，不启动 `70k` 长训。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_cap_probe_s1` 新建探针训练脚本、配置快照、日志、语谱图、试听音频与诊断报告。
- **禁止改**：`shared_tf_enhancer_v9_trimic/` 与 `shared_tf_enhancer_v10_trimic_max/` 源码、训练数据集、`losses.py` 源码及旧权重目录。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，公开仓与本 vault 不回写内网数据。
- 开工先记录：仓库路径、公开仓 commit SHA（安全哈希算法校验值）、分支名、工作树状态、配置 SHA256、随机种子（`42`）、GPU 型号与精度设置。
- 如果任一模型在前 `200` 步出现 NaN 或 Inf，就记录梯度与配置并停下回报。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v9_trimic`（`28` 项单测）与 `shared_tf_enhancer_v10_trimic_max`（`22` 项单测） | GitHub 公开仓最新 `main` |
| 主组监督目标 | 分频段双目标：`target = S_FB`（`0–4 kHz`）、`target_high = S_FF`（`4–8 kHz`），门控输入 `gate_noisy = inputs[:, 1]`（`FB`） | 当前三麦干净双通道链 |
| 主组损失配置 | `tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112)` | V9 / V10 `losses.py` |
| 目标单点对照 | `C3-SFF`：沿用全带 `target = S_FF`、`gate_noisy = inputs[:, 0]` 与 `tri_mic_s1b_loss_config()` | 同 `V9-TriMic-S1B-Fix` |
| 堵孔开关 | `BlockageAugmentConfig(blockage_prob=0.0)`（关闭，保持单变量） | V9 / V10 `augment.py` |

上表固定本轮输入边界。`C0–C4` 与 `C3-SFF` 共用同一份 `32` 条三麦子集与随机种子 `42`。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的测量无效。

### 4.1 拉取公开仓并复跑 V9 与 V10 全套单测
1. 拉取公开仓最新 `main` 并记录精确 commit SHA，同步 V9 与 V10 最新 `losses.py`、`training.py` 与测试文件。
2. 运行 V9 全部 `28` 项单测与 V10 全部 `22` 项单测。如果任一项失败，就停下回报。
3. 沿用 S1 勘误修复：实例化数据集后强制对齐组合通道序 `[ffmic, fbmic, vpu]`。
4. 断言主组训练步传入 `target=S_FB`、`target_high=S_FF` 与 `gate_noisy=inputs[:, 1]`，断言 `C3-SFF` 传入 `target=S_FF` 与 `gate_noisy=inputs[:, 0]`。

### 4.2 冻结三麦高噪难例子集与双目标损失
1. 从当前三麦训练集按 `seed=42` 洗牌抽取 `32` 条活跃语音。按最大能量窗裁为 `3.0 s` 等长片段（`48000` 样本，零补零帧），同时物化 `S_FB` 与 `S_FF` 目标，写入 `subset_32.json` 并记录 SHA256。
2. 冻结抽样条件：`S_FB` 与 `S_FF` 目标 RMS（均方根）均 `> 1e-4`、`FF` 实际全带信噪比落在 `[−5.0, 0.0] dB`、`FF` 输入 `1.5–4 kHz` 噪声功率大于等于目标功率、目标 `1.5–4 kHz` 功率大于等于目标全带功率的 `0.5%`、覆盖至少 `4` 个说话人。
3. 在这 `32` 条中至少包含 `8` 条强风噪或非对称样本（`FB` 信噪比高于 `FF` 至少 `3.0 dB`），用于同步校验三麦融合路径。
4. 显式实例化 `tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112)`，打印全部字段并断言 `snr_gate_active_only=True`、`split_band_low_hz=3500.0`、`split_band_high_hz=4500.0`、`stft_consistency_weight=0.0`、`cmvn_mel_weight=0.0`。

### 4.3 构建 5 个主候选（C0–C4）与 1 个目标对照（C3-SFF）
所有模型统一从 `seed=42` 随机初始化，禁止加载任何旧权重。`C0` 实例化 V9 默认配置，`C1–C4` 与 `C3-SFF` 直接实例化 `SharedTFEnhancerV10TriMicMax`，零源码改动：

| 编号 | 模型与拓扑 | 目标模式 | 训练 / 折叠参数 | `state` 通道 | 64 MHz 预测族 | 回答什么问题 |
|---|---|---|---:|---:|---:|---|
| `C0` | V9 默认（`4` 块 `ABCD`，`C32`，带 `proj`，`k_t=1`） | 分频段 `FB+FF` | 291,494 / 286,886 | 128 | ~8.1 ms 族 | 分频段目标下的三麦容量下界 |
| `C1` | `S2-TriMic`（`2` 块 `AB` 去 `proj`，`f256 ch160`，`2×Global(48)`，`LowHead(224, k=5)`，`k_t=1`） | 分频段 `FB+FF` | 794,374 / 779,846 | 64 | ~6.7 ms 族 | 2 块低复用甜点能否大幅超越 `C0` |
| `C2` | `S4-TriMic`（`3` 块 `ABC` 去 `proj`，`f192 ch128`，`1×Global(96)`，`LowHead(192, k=5)`，`k_t=1`） | 分频段 `FB+FF` | 827,606 / 817,654 | 96 | ~7.6 ms 族 | 对比 `2` 块双全局与 `3` 块单全局 |
| `C3` | `V10-B`（`config.yaml`：`3` 块 `ABC` 去 `proj`，`f256 ch160`，`2×Global(64)`，`LowHead(256, k=3)`，头尾 `k_t=3`） | 分频段 `FB+FF` | 1,087,622 / 1,071,494 | 172 | 10.25 ms | 头尾因果 `k_t=3` 相对 `S4` 的净收益 |
| `C4` | `V10-C`（`config_all_kt3.yaml`：`2` 块 `AB` 去 `proj`，`f320 ch160`，`2×Global(64)`，`LowHead(256, k=3)`，全网 `k_t=3`） | 分频段 `FB+FF` | 1,049,062 / 1,033,958 | 268 | 10.75 ms | `V10-B` 与 `V10-C` 上限二选一 |
| `C3-SFF` | `V10-B`（与 `C3` 逐参数一致） | 全带 `S_FF` | 1,087,622 / 1,071,494 | 172 | 10.25 ms | 剥离分频段目标与容量扩容的各自贡献 |

上表列出全部 `6` 组必跑对照。`C1` 与 `C2` 的精确实例化代码固定如下：

```python
cfg_c1 = V10Config(
    pattern="AB", freq_rank=256, channel_hidden=160, use_time_proj=False,
    global_after_blocks=(0, 1), global_proj_dim=16, global_dim=48, global_hidden=96,
    low_head_freq_rank=224, low_head_kernel=5,
    encoder_time_kernel=1, channel_time_kernel=1, head_time_kernel=1,
)
cfg_c2 = V10Config(
    pattern="ABC", freq_rank=192, channel_hidden=128, use_time_proj=False,
    global_after_blocks=(1,), global_proj_dim=16, global_dim=96, global_hidden=192,
    low_head_freq_rank=192, low_head_kernel=5,
    encoder_time_kernel=1, channel_time_kernel=1, head_time_kernel=1,
)
```

上面两段配置直接复用 `V10Config` 默认三麦与双麦复数融合字段，开训前须打印实测参数量并与上表逐字核对。

### 4.4 执行 32 条高噪 1200 步同口径过拟合与双带反事实核查
1. 对 `C0–C4` 与 `C3-SFF` 各跑 `1200` 步（`batch_size=8`，共 `300` 轮），单卡 fp32，关闭权重衰减以测纯容量上限。
2. 更新器与学习率日程统一：`AdamW`（`lr=3e-4`，`weight_decay=0.0`，`max_grad_norm=5.0`），前 `800` 步恒定，后 `400` 步余弦退火至 `3e-5`。
3. 每 `200` 步在全 `32` 条上以 `eval()` 模式记录：总损失、各分项损失（`lc_low`、`lc_mid`、`lm`、`l_if`、`l_gd`、`l_mr_mag`）、低带 `0–4 kHz` 相对 `S_FB` 的 SI-SDR、全带 STOI（短时客观可懂度）、三带电平比（`0–1.5 kHz` 与 `1.5–4 kHz` 对 `S_FB`，`4–8 kHz` 对 `S_FF`）、`train/eval` 相对漂移率 $\Delta_{\text{eval}}$、峰值显存与单步耗时。

$$
\Delta_{\text{eval}} = \frac{\mathcal{L}_{\text{eval}} - \mathcal{L}_{\text{train}}}{\mathcal{L}_{\text{train}}}
$$

该比值越接近 `0`，说明 BN 训练统计与部署推理统计越一致。如果超过 `10%`，说明存在显著统计漂移。

4. 第 `1200` 步结束时，在至少 `8` 条强风或非对称子集上对 `C0–C4` 运行 `run_counterfactual_probe`。记录低带 `G4 gap`（`full` 相对 `zero_fb`），并记录 `4–8 kHz` 高频 `full` 相对 `zero_ff` 的幅度误差差值。
5. 导出第 `1200` 步固定 `4` 条代表样本的 `0–8 kHz` 语谱图与试听（`2` 条强噪普通 + `2` 条强风噪，`C0–C4` 与 `C3-SFF` 并排）。重点核验 `1.5–4 kHz` 谐波锐度与 `3.5–4.5 kHz` 衔接自然度。

### 4.5 条件单点对照（`C3-eps`）
1. 观测 `C3 (V10-B)` 第 `1200` 步 `eval` 的 `1.5–4 kHz` 电平比。
2. 如果 `C3` 的 `1.5–4 kHz` 电平比低于 `−8.0 dB`，就用种子 `42` 重训分频段 `V10-B`（记为 `C3-eps`）。仅将 `power_epsilon` 从 `1e-3` 改为 `1e-4`，跑满 `1200` 步并输出并排对比。
3. 如果 `C3` 的 `1.5–4 kHz` 电平比高于或等于 `−8.0 dB`，就跳过 `C3-eps` 并在报告中标注跳过依据。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、同口径与数值稳定 | V9 `28` 项与 V10 `22` 项单测全过，`C0–C4` 与 `C3-SFF` 全程无 NaN/Inf，`subset_32` 零补零帧且每组 $\Delta_{\text{eval}} \le 10\%$ | 停下排查脚本、通道序或 BN 统计 |
| G1 | 低复用扩容胜过三麦 `V9` 基线 | 分频段 `C1–C4` 至少 `1` 组相对 `C0` 满足：eval 总损失降幅 `>= 10%` 或低带 SI-SDR 净升 `>= 0.8 dB`，且 `1.5–4 kHz` 语谱图谐波更清 | 判定低复用扩容增益不足，停下复盘 |
| G2 | 甜点与上限分层路由判据 | 按分频段 `1200` 步结果固定路由：若 `max(C3, C4)` 相对 `max(C1, C2)` 的低带 SI-SDR 净升 `>= 0.5 dB` 且 `1.5–4 kHz` 更清，就判「先训 V10 上限 `70k` 再蒸馏」。否则判「直训 `S2` 或 `S4` `70k`」 | 本条为决策分流门，须输出原始差值与路由结论 |
| G3 | 目标归因与组内唯一收口 | 并排输出 `C3`（分频段）vs `C3-SFF`（全带 `S_FF`）的 `1.5–4 kHz` 谐波与 `4 kHz` 衔接对比，并在甜点组（`C1`/`C2`）与上限组（`C3`/`C4`）各给唯一胜出者 | 补齐对比表后停下 |
| G4 | 双麦分频利用不退化 | 胜出候选在非对称子集上满足低带 `G4 gap >= 2.0 dB`（`FB` 利用），且 `4–8 kHz` 高频 `full` 明显优于 `zero_ff`（`FF` 利用），`4 kHz` 衔接无咔嗒声 | 停下核查通道序、门控或双麦高频融合头 |
| G5 | 交付完整、条件项合规且未越界 | 产出 `C0–C4` 与 `C3-SFF` 轨迹表、分损失拆解、语谱图、试听清单、反事实表与条件 `C3-eps` 判定，且未启动 `70k` 长训 | 补齐缺失产物后停下 |

上述判据在观测前冻结，不得根据过拟合曲线事后修改阈值。

## 6. 明确禁止
- 禁止在本轮启动任何 `70k` 满程训练，禁止开启堵孔增强（`blockage_prob` 恒为 `0.0`）或 GAN（生成对抗网络）判别器。
- 禁止修改 `shared_tf_enhancer_v9_trimic/` 与 `shared_tf_enhancer_v10_trimic_max/` 原目录源码。
- 禁止加载 `p3t2_step=70000.ckpt` 或任何旧权重作为初始化起点，每组模型必须从 `seed=42` 独立随机初始化。
- 禁止用硬拼接复谱波形代替 `losses.py` 内置的分频段双目标损失。
- 禁止向公开仓或本 vault 回传内网原始音频、权重、凭据或内部实测明细。

## 7. 交付与停点
- 运行元数据：公开仓 commit SHA、模型参数实测核对表、`subset_32.json` 哈希、损失配置快照、GPU 型号与精度。
- `C0–C4` 与 `C3-SFF` 每 `200` 步（`200–1200` 步）eval 损失轨迹表与 `1200` 步全指标表（含 6 项分损失拆解、三带电平比、$\Delta_{\text{eval}}$、显存与步时）。
- `C0–C4` 的双带 `run_counterfactual_probe` 对照表（低带 `G4 gap` 与 `4–8 kHz` `full vs zero_ff`）。
- 固定 `4` 条代表样本的 `0–8 kHz` 语谱图对照与试听音频清单（含 `C3` vs `C3-SFF` 归因与 `4 kHz` 衔接核验），以及条件 `C3-eps` 判定。
- G0–G5 逐条判定、下一阶段 `70k` 架构与目标路由建议、妥协与未验证边界。
- 完成后停下等待验收，不自行启动 `70k` 长训。

## 8. 变更记录
- 2026-12-03：创建 V10-CapProbe-S1 规格。承接 S0 容量结论与 64 MHz 芯片定律，冻结三麦 `V9`、`S2-TriMic`、`S4-TriMic`、`V10-B`、`V10-C` 五组真实候选的同口径过拟合对照与条件 `power_epsilon` 单点验证。
- 2026-12-04：采纳方案 A 修订。承接 `V9-TriMic-S1B-Fix` 中频谐波反馈，将 `C0–C4` 切至分频段双目标（`0–4 kHz S_FB + 4–8 kHz S_FF` + `FB` 活跃区门控），新增 `C3-SFF` 单点对照以拆解目标收益与容量收益。
