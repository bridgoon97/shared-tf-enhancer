---
title: "V8-ConvGlobal-S1B：1.8M大容量方案B与V7极简基线70k对照"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-11-26
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V8-ConvGlobal-S1B：1.8M大容量方案B与V7极简基线70k对照
> [!abstract] 任务卡
> - **一句话任务**：拉取公开仓V8方案B代码并先测过拟合与编译，再与V7同口径70k对照
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v8_convglobal` 与 n36 数据管线（`9a0c908`）
> - **允许改**：训练配置、启动脚本、评估脚本与对照报告
> - **禁止改**：`model.py` 网络结构、`erb.py`、n36 数据管线、`losses.py` 算法逻辑、`discriminators.py` 与 V7 权重
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 [[V7-Loss-S1B_n36管线极简基线损失70k控制变量对照]]。
本单用于纯架构容量单变量对照。
V7 仅 `286K` 折叠参数、规划内存 `0.90 MB`，在高噪 `1.5–4 kHz` 存在谐波模糊风险。
平台限制单帧内禁用 `seq_len > 1` GRU（门控循环单元），因此全带扩展必须采用纯 `Conv` 结构。

本轮引入 `SharedTFEnhancerV8ConvGlobal`（方案 B）：折叠参数 `1.12M`（`3.91×`）、规划总内存 `1.82 MB`、FLOPs（浮点运算次数）`5.25 G/s`（`+28.9%`），状态接口与 V7 保持 `80.0 KiB` 不变。

## 1. 目标与终止条件
**目标**：固定 n36 数据管线与极简基线损失，验证模型内存扩至 `1.82 MB` 能否改善高噪 `1.5–4 kHz` 谐波拟合。

**终止条件**（同时满足）：
1. 拉取公开仓代码并复跑全部单测。核对随机初始化单帧 ONNX（开放神经网络交换格式）导出与资源审计。
2. 先完成 32 条高噪样本 800 步过拟合快测，再与 V7 S1B 同配置从零跑满 `70k` 步。
3. §5 预先固定的判据 中 G0–G5 全部输出实测值与判定，按 §7 交付与停点 停下等待验收。

## 2. 执行边界
- **允许改**：新增 V8 过拟合探针脚本、`70k` 训练配置与启动脚本，在独立目录 `runs/v8_convglobal_s1b_70k` 产出权重、语谱图、试听包与报告。
- **禁止改**：`model.py` 结构参数、`erb.py`、n36 数据集内容与划分、`losses.py` 源码、`high_complex_weight`（恒为 `0.0`），以及修改或覆盖 V7 的 S1B 或 S1R2 运行目录。
- **数据等级**：PRIVATE local verification。内网数据、权重与试听音频不出内网，本 vault 与公开仓只收规格与代码，不回写实测数字。
- 开工先记录公开仓 commit SHA（安全哈希算法校验值）、训练机仓库状态、配置 SHA256、随机种子（`42`）、GPU（图形处理器）型号与混合精度设置。
- 如果在 32 条过拟合快测中出现数值发散或无谐波收益，就按 §5 预先固定的判据 中 G1 停下回报，不启动 `70k` 长训。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v8_convglobal`（方案 B，折叠参数 `1,119,107`） | GitHub 公开仓 |
| 预置单帧图 | `artifacts/stage2_v8_convglobal_frame.onnx`（`232` 节点，`1.82 MB`） | 公开仓预导出产物 |
| 训练数据 | n36 重烘管线（`30000` 行，纯噪 `10.1%`，活跃复谱 RMS P50 = `0.1112`） | `9a0c908` |
| 损失实现 | `HarmonicHybridLoss`（与 S1B 逐字一致的极简 5 项加 3 安全垫） | `losses.py` |
| 主对照锚点 | V7 `V7-Loss-S1B`（`286K` 参数，同种子 `42`、同损失、同 n36 管线） | 并行 70k 对照 |

上表固定本轮输入边界。V8 与 V7 S1B 仅改变模型架构，不改变数据、损失、参数更新器与学习率日程。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 拉取公开仓、复跑单测与编译器预审
1. 在内网服务器拉取公开仓并记录精确 commit SHA，确认 `shared_tf_enhancer_v8_convglobal` 目录完整。
2. 运行全套单测：`python -m unittest shared_tf_enhancer_v8_convglobal.test_model shared_tf_enhancer_v8_convglobal.test_mapping shared_tf_enhancer_v8_convglobal.test_losses -v`。如果任一项失败，就停下回报。
3. 如果当前环境可调用 NPU（神经网络处理器）编译器，就将 `artifacts/stage2_v8_convglobal_frame.onnx` 送入编译器测速。记录实测 SRAM、权重读取耗时与单帧总耗时（对照 `10 ms` 上限）。如果无法调用编译器，就标记为未验证并继续下一步。

### 4.2 32 条高噪样本 800 步过拟合快测（谐波能力前置门）
1. 固定抽取 32 条高噪活跃语音（输入 `2–4 kHz` 谐波淹没、目标谐波清晰），裁成 `2–4 s` 等长片段。
2. 用 §4.3 固定与 S1B 一致的极简基线损失配置 分别随机初始化 V7 与 V8（同种子 `42`），各跑 `800` 步过拟合（`AdamW`，`lr=3e-4`）。
3. 每 `200` 步记录总损失、中高频压缩幅度损失及 4 条代表样本的 `0–4 kHz` 语谱图。
4. 对比 `800` 步时 V8 与 V7 的 `1.5–4 kHz` 谐波条纹清晰度与损失下界。如果出现 NaN 或 V8 过拟合损失劣于 V7，就停下回报，不启动 `70k`。

### 4.3 固定与 S1B 一致的极简基线损失配置
在正式 `70k` 配置中显式固定以下 `HarmonicHybridLossConfig`，启动前打印配置并写入快照：

```python
cfg = HarmonicHybridLossConfig(
    center=False,
    scale_floor=0.0092,
    pure_noise_scale=0.1112,
    power_epsilon=1e-3,
    charbonnier_eps=2e-3,
    low_complex_weight=0.35,
    mid_complex_weight=0.08,
    high_complex_weight=0.0,
    magnitude_weight=0.7,
    harmonic_band_weight=1.5,
    phase_deriv_weight=0.15,
    mr_mag_weight=0.6,
    mr_complex_weight=0.0,
    high_band_weight=1.0,
    under_est_weight=1.0,
    high_under_est_weight=1.0,
    silent_frame_over_est_weight=1.0,
    valley_over_est_weight=1.0,
    lin_mag_weight=0.0,
    mr_sc_weight=0.0,
    delta_mag_weight=0.0,
    leak_topk_weight=0.0,
)
```

上述配置与 S1B 逐项一致，只保留防纯噪零点梯度劫持的 3 个数值安全垫，确保 V8 与 V7 之间无损失变量混杂。

### 4.4 从零训练满程 70k 步
1. 随机初始化 `SharedTFEnhancerV8ConvGlobal`（种子 `42`），禁止复用过拟合快测权重或任何旧权重。
2. 沿用 n36 等长 `2–4 s` 批次，禁止向训练模式 BN（批归一化）传入补零帧。
3. 参数更新器固定为 `AdamW`（`weight_decay=1e-4`，`max_grad_norm=5.0`）。
4. 学习率日程与 S1B 完全一致：前 `1000` 步由 `0` 线性预热至 `3e-4`，随后 `69000` 步余弦退火至 `3e-5`，跑满 `70k` 步。
5. 每 `5k` 步保存 checkpoint 并执行全口径评估（`5k` 至 `70k` 共 14 点），记录以下五组指标：
   - 裁剪前梯度范数（窗口均值、P50、P95、跨卡最大均值）与单步训练耗时。
   - `snr_m5/0/p5` 与 `subway_mix` 的 SI-SDR（尺度不变信噪比失真比）和 STOI（短时客观可懂度）。
   - `subway_mix` 的 `2–4 kHz`、`4–6 kHz`、`6–8 kHz` 与 `4–8 kHz` 活跃语音欠压（dB）。
   - `subway_pure` 的 `ratio_2k`、`ratio_1k`、输出 RMS（均方根）、点状残留计数（`< 2 kHz` 与 `> 2 kHz`）。
   - `pure` 组输出功率与条纹度。
6. 过程护栏：如果出现 NaN 或 Inf，或连续 2 个评估点 `snr_0` SI-SDR 突降超过 `1.5 dB`，立即停训排查。

### 4.5 V8 与 V7 同口径对照、试听与条件 ONNX 导出
1. 选出 V8 `70k` 综合最佳 checkpoint，与 V7 S1B `70k`（同损失对照）及旧阶段 1 基线并排输出全指标表。
2. 导出地铁、餐厅、办公室、马路四场景试听音频与 `0–8 kHz` 语谱图，重点标出高噪 `1.5–4 kHz` 谐波条纹差异。
3. 如果 §5 预先固定的判据 中 G0–G4 全部通过，就执行 `eval()`、`fold_bn()` 与单帧 ONNX 导出核验。如果未全过，就不导出交付图。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测与静态审计通过 | 全套单测全过，导出图为 `232` 节点、`1,119,107` 折叠参数、规划内存 `<= 2.0 MB`、零 `seq_len > 1` GRU | 停下核对代码与依赖，不开训 |
| G1 | 32 条过拟合前置门 | `800` 步无 NaN/Inf，V8 过拟合损失低于 V7 且 `1.5–4 kHz` 语谱谐波条纹更清晰 | 停下复盘结构，不启动 `70k` 长训 |
| G2 | 满程训练稳定 | `70k` 全程无 NaN/Inf 且无塌缩，稳态裁剪前梯度均值 `< 60` | 停下排查梯度与初始化 |
| G3 | 容量扩容带来谐波净收益 | `subway_mix` 与 `snr_m5/0` 的 SI-SDR 相对 V7 S1B 净提升至少 `0.3 dB`，且 `2–4 kHz` 欠压改善或 `subway_mix STOI` 净升至少 `0.005` | 写入「1.8M 纯容量扩容收益有限」结论，停下复盘 |
| G4 | 纯噪与常规场景不回退 | `pure` 输出功率 `<= 1.07e-9`，`subway_pure ratio_2k` 不劣于 V7 S1B 超过 `1.0 dB`，`snr_p5` STOI 降幅 `<= 0.003` | 保留完整曲线并停下复盘 |
| G5 | 试听与条件 ONNX 核验 | 产出四场景对照试听与 `0–8 kHz` 语谱图。若 G0–G4 全过，导出 ONNX 为 `232` 节点、31 帧流式误差 `< 1e-5` | 停下补齐试听或排查导出脚本 |

上述判据在观测前冻结，不得根据训练曲线调整阈值。

## 6. 明确禁止
- 禁止在本轮开启 S1R2 额外压噪项、护辅音不对称项或 `discriminators.py` 对抗项。
- 禁止在单帧部署图中引入任何 `seq_len > 1` 的 GRU 或动态控制流算子。
- 禁止修改 `model.py` 网络结构或 n36 数据管线，禁止把 `high_complex_weight` 调大于 `0.0`。
- 禁止复用过拟合快测权重作为 `70k` 起点，禁止覆盖 V7 S1B 或 S1R2 归档权重。
- 禁止向公开仓回传任何内网实测数值、音频或凭据。

## 7. 交付与停点
- 公开仓 commit SHA、配置 SHA256、准确净 diff 与单测计数。
- NPU 编译器预审结果（如果工具可用）及 32 条 800 步过拟合 V8 vs V7 对比表与语谱图。
- `70k` 全程每 `5k` 步指标与梯度曲线摘要，以及 V8 最佳点、V7 S1B 与旧基线三方并排表与 G0–G5 逐项判定。
- 地铁、餐厅、办公室、马路四场景试听清单、`0–8 kHz` 语谱图对照与条件 ONNX 核验记录。
- 列出全部妥协、风险（含全带权重 `~130 MB/s` 读取带宽边界）与未验证边界。
- 完成后停下等待验收，不自行继续扩参或启动阶段 2 GAN（生成对抗网络）。

## 8. 变更记录
- 2026-11-26：创建 V8-ConvGlobal-S1B 规格。固定方案 B（`1.82 MB`、`5.25 G/s`、零 `seq_len > 1` GRU）的过拟合前置门与 `70k` 同口径对照。
