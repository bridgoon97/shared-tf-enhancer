---
title: "V7-Loss-S1R2：零点梯度解劫持与高频辅音恢复探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-11-26
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V7-Loss-S1R2：零点梯度解劫持与高频辅音恢复探针
> [!abstract] 任务卡
> - **一句话任务**：修复纯噪零点千倍梯度劫持并从60k权重短续训恢复高噪2k以上语音与4k辅音
> - **执行方**：内网 Agent
> - **基线**：HEAD `6a6f6d8`、`s1r_step60000.pt` 与 `shared_tf_enhancer_v7_hybridmap_2026-11-26.zip`
> - **允许改**：同步 `losses.py`/`test_losses.py`、短续训配置、评估脚本与探针报告
> - **禁止改**：`model.py` 网络结构、`erb.py`、n36 数据管线、`high_complex_weight`、`discriminators.py` 与原 60k 归档权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7-Loss-S1R_新数据管线70k从零重训与压噪损失定版]] 与 2026-11-26 的 60k 停止总结（v3）。
实测与主观试听暴露两项核心问题，同时推翻 v3 总结中的两项判读：
1. **推翻 P4「良性」判读**：`scale_floor=0.0092` 叠加 `power_epsilon=1e-8`、`charbonnier_eps=1e-5`，导致极干净纯噪（功率 `1e-12`）梯度高达正常语音的 `3,800` 倍。裁剪前梯度范数升至 `677`，重裁剪按 `1/135` 压扁了正常语音重建梯度。
2. **否决 P1 开启 `high_complex_weight` 建议**：4–8 kHz 为实增益掩码，开启复谱约束会进一步抹死清辅音。
3. **高噪 `> 2 kHz` 过压与 `> 4 kHz` 辅音损伤根因**：`VPU > 2 kHz` 置零，4–8 kHz 权重被稀释至 `0.833`，叠加纯噪梯度劫持，迫使模型对无 VPU 的 2–8 kHz 一刀切狠压。

本轮先从 `s1r_step60000.pt` 短续训 `12k` 步作低成本探针，验证通过后再决定定版或重训 70k。

## 1. 目标与终止条件
**目标**：解除纯噪零点梯度劫持并补强 `> 2 kHz` 语音与 `4–8 kHz` 清辅音监督。在守住 `subway_pure` 压噪优势与 SI-SDR 收益的前提下，使高噪 `> 2 kHz` 能量与 `> 4 kHz` 辅音回暖，并推动 `subway_mix STOI` 反超阶段 1 基线。

**终止条件**（同时满足）：
1. §5 预先固定的判据 G0–G4 全部产出实测值与判定，写入独立探针报告。
2. 输出新探针权重与旧阶段 1、60k v3 的三方对照表、语谱图与地铁/餐厅/办公室/马路试听清单。
3. 改动按 §7 交付与停点 提交成独立 commit，完成后停下等待验收。

## 2. 执行边界
- **允许改**：同步新版 `losses.py` 与 `test_losses.py`，新增 `12k` 步短续训配置与诊断报告。
- **禁止改**：`model.py` 网络结构、`erb.py`、n36 数据集划分、VPU 标定、将 `high_complex_weight` 设为非零，以及覆盖 `s1r_step60000.pt`。
- **数据等级**：PRIVATE local verification。内网数据与试听文件不出内网，本 vault 只收规格与结论形式，不回写数字。
- 开工先记录仓库路径、分支名、起始 HEAD、`s1r_step60000.pt` 路径与 SHA256、配置 SHA256、随机种子、GPU 型号与精度。
- 如果起始 HEAD 与 `6a6f6d8` 不符，先说明差异，不执行 `git reset`。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v7_hybridmap_2026-11-26.zip` | 零点解劫持与高频护辅音版 |
| 起点权重 | `s1r_step60000.pt`（v3 60k 权重） | `run_20261125-115735_v3` |
| 对照基线 | 阶段 1 基线（`ddb2808`）与 v3 60k（`6a6f6d8`） | 已有同口径评估报告 |
| 训练数据 | n36 重烘管线（`30000` 行，活跃复谱 RMS P50 = `0.1112`） | `9a0c908` |
| 损失实现 | `HarmonicHybridLoss`（v3 解劫持版） | `losses.py` |

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 同步代码包与 34 项单测核验
1. 解压 `shared_tf_enhancer_v7_hybridmap_2026-11-26.zip`，同步 `losses.py`、`test_losses.py` 与 `README.md`。
2. 核对 `losses.py` 已包含三项新机制：`power_epsilon=1e-3` 与 `charbonnier_eps=2e-3`、`pure_noise_scale` 纯噪独立归一化、`high_band_weight=1.3` 与 `high_under_est_weight=1.35`（`start_bin=64`）。
3. 运行全套单测：`python -m unittest shared_tf_enhancer_v7_hybridmap.test_model shared_tf_enhancer_v7_hybridmap.test_mapping shared_tf_enhancer_v7_hybridmap.test_losses -v`。
4. 确认全部通过（含 `test_losses.py` 18 项，其中 2 项分别验证极干净纯噪不劫持梯度与高频保护不污染 `< 2 kHz`）。若有失败，停下回报。

### 4.2 固定解劫持与护辅音损失配置
直接采用以下显式配置（不改 `high_complex_weight=0.0`）：

```python
cfg = HarmonicHybridLossConfig(
    center=False,
    scale_floor=0.0092,                # 保留给极弱有声语音
    pure_noise_scale=0.1112,           # n36 活跃复谱 RMS P50，专用于整句纯噪零目标
    power_epsilon=1e-3,                # 消除 p=0.3 零点奇点梯度爆炸
    charbonnier_eps=2e-3,              # 极低静音地板自动转平滑 L2，停止劫持梯度
    # 主干谐波与高频护辅音权重
    low_complex_weight=0.35,
    mid_complex_weight=0.08,
    high_complex_weight=0.0,           # 4-8 kHz 实掩码物理约束，严禁改非零
    magnitude_weight=0.7,
    harmonic_band_weight=1.5,
    high_band_weight=1.3,              # 4-8 kHz 压缩幅度不再被稀释至 0.833
    under_est_weight=1.0,              # < 2 kHz 保持对称，不拉回地铁低频压噪
    high_under_est_weight=1.35,        # >= 2 kHz 活跃语音与 4-8 kHz 清辅音欠估保护
    high_under_est_start_bin=64,       # 2000 Hz（对齐 VPU 置零边界）
    phase_deriv_weight=0.15,
    mr_mag_weight=0.6,
    # 压噪与边界项（保持有界，沿用 v3）
    silent_frame_rel_db=-45.0,
    silent_frame_over_est_weight=1.4,
    valley_over_est_weight=1.0,
    lin_mag_weight=0.1,
    mr_sc_weight=0.15,
    delta_mag_weight=0.15,             # 小幅提至 0.15，在梯度解劫持后观察 P1 点状伪影变化
    leak_topk_weight=0.12,
    leak_topk_ratio=0.03,
    leak_cap=1.0,
)
```

上述配置切断极干净静音的千倍梯度劫持，并定向补偿 `>= 2 kHz` 无 VPU 频段的欠估损失。

### 4.3 从 60k 权重短续训 12k 步探针
1. 加载 `s1r_step60000.pt` 生成器权重，重置优化器（不复用旧一二阶动量，防止沿用被劫持的梯度统计）。
2. 优化器使用 `AdamW`（`weight_decay=1e-4`，`max_grad_norm=5.0`），前 `500` 步由 `0` 线性预热至 `1e-4`，随后 `11500` 步余弦退火至 `2e-5`。
3. 沿用 n36 等长 `2–4 s` 批次训练，不传补零帧给训练模式 BN。
4. 每 `2k` 步评估一次（共 6 个评估点：`2k, 4k, 6k, 8k, 10k, 12k`），全量记录：
   - 裁剪前梯度范数（P50 / P95 / 均值）与重裁剪触发率；
   - `snr_m5/0/p5` 与 `subway_mix` 的 SI-SDR 和 STOI；
   - `subway_pure ratio_2k`、`pure` 组输出功率与条纹度；
   - P1 点状残留计数（点/秒，分 `< 2 kHz` 与 `> 2 kHz`）；
   - 高噪样本的 `2–4 kHz` 与 `4–8 kHz` 活跃语音输出能量比（预测/目标，单位 dB）。

### 4.4 三方对比与试听交付
1. 选出 `12k` 探针中综合最优 checkpoint，与阶段 1 基线、v3 60k 并排对比全部指标。
2. 导出地铁、餐厅、办公室、马路四类实测场景的三方对比试听音频与 0–8 kHz 语谱图。
3. 给出明确建议：该探针权重是否已可直接进入 G4 导出，还是需用同配置从零重训 70k。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测与梯度解劫持生效 | 18 项 `test_losses` 全过，续训稳态裁剪前梯度范数均值较 60k 的 `677` 下降至少 `10` 倍（`< 60`），全程无 NaN/Inf 且无塌缩 | 停下排查 `pure_noise_scale` 与 `power_epsilon` 接入 |
| G1 | 高频与清辅音回暖 | 高噪场景 `2–4 kHz` 与 `4–8 kHz` 活跃语音欠压幅度较 v3 60k 改善至少 `2.0 dB`，且 `subway_mix STOI` 较 v3 60k 净提升并追平或超过基线（`>= 0.8356`） | 保留三方音频与分频能量表，停下复盘 `high_under_est_weight` |
| G2 | 常规语音守线且不丢 SI-SDR | `snr_m5/0/p5` STOI 相对阶段 1 基线降幅均 `<= 0.005`（或反超），SI-SDR 保持高于基线 | 停下复盘高低频权重配平 |
| G3 | 地铁压噪不反弹 | `subway_pure ratio_2k` 相对基线保持下降至少 `8.0 dB`（`<= -92.1 dB`），`pure` 组输出功率不劣于基线 | 停下排查 `pure_noise_scale` 是否过大 |
| G4 | 点状伪影与主观试听记录 | 完整记录 P1 点状计数轨迹与四类场景试听对照，无新增明显爆音或金属伪影 | 记录差异并进入后续专项治理 |

## 6. 明确禁止
- 禁止把 `high_complex_weight` 调大于 `0.0`。
- 禁止在本轮接入 `discriminators.py`、`HarmonicGANLoss` 或任何对抗训练项。
- 禁止沿用 v3 60k 的旧优化器状态直接续训。
- 禁止修改 `model.py` 网络结构、n36 数据管线或覆盖 `s1r_step60000.pt`。
- 禁止在观测后修改 §5 预先固定的判据。

## 7. 交付与停点
- 准确净 diff（`git diff --name-status <base>..HEAD`）与探针配置快照。
- 34 项单测计数与裁剪前梯度范数变化曲线（对照 v3 的 `677`）。
- 阶段 1 基线、v3 60k 与本轮 `2k–12k` 全部评估点的并排指标表、分频能量欠压表、P1 点状计数与 G0–G4 逐项判定。
- 地铁、餐厅、办公室、马路四类场景的三方试听清单与 0–8 kHz 语谱图对照。
- 最佳 checkpoint 路径及明确分流建议（直接导出 vs 同配置重训 70k）。
- 列出全部妥协、风险与未验证边界。
- 完成后停下等待验收，不自行启动 70k 重训或阶段 2 GAN。

## 8. 变更记录
- 2026-11-26：创建 V7-Loss-S1R2 探针规格。针对 v3 60k 复现的 3,800 倍纯噪零点梯度劫持与高噪 `> 2 kHz` / `> 4 kHz` 辅音受损，落地 `power_epsilon=1e-3`、`charbonnier_eps=2e-3`、`pure_noise_scale` 与高频护辅音权重，从 60k 短续训 `12k` 步验证。
