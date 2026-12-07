---
title: "V10-TriMic-ABCD-20k：四块窄带无全局全量泛化探针"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-07
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-TriMic-ABCD-20k：四块窄带无全局全量泛化探针
> [!abstract] 任务卡
> - **一句话任务**：零改源码跑20k步全量泛化探针，对比4块ABCD宽通道与现S4主干的低中频谐波
> - **执行方**：内网 Agent
> - **基线**：公开仓 `shared_tf_enhancer_v10_trimic_max`（`16f56c3`）与三麦全量管线
> - **允许改**：在独立目录 `runs/v10_trimic_abcd_20k` 新增配置、训练、评测与报告脚本
> - **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码与历史 `V10-Map`、`DF3`、`V7 XL` 归档
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单与 [[V10-TriMic-Map-LossFix-15k_去门控对称相位与谐波护估快探针]] 双线并行，承接 [[V10-TriMic-Map-S1_分频入口纯Mapping70k主训]] 实测复盘。
同批料实测显示：仅 `287K` 参数的 4 块 `v9@70k`（无 `GlobalConvMixer`）在 `subway_mix STOI` 达到 `0.8769`，4 块 `V7 XL` 达到 `0.8734` 与 `9.46 dB`。
而 `820K` 参数的 `V10-Map (S4)` 在 `50k` 仅达 `0.8655`，`70k` 回落至 `0.8528` 与 `8.58 dB`，且 `0–1 kHz` 谐波比 `V7 XL` 偏糊。

结构归因指向此前 32 条小样本过拟合的选型盲区：
1. `S4` 把约 `530K` 参数（`64%`）押在单帧无记忆 `GlobalConvMixer(96)`，缺乏跨帧窄带追踪且后期易过拟合。
2. 主干从 4 块 `ch=192` 缩为 3 块 `ch=128`，逐频通道非线性容量不足 `V7 XL` 三分之一。
3. 低频头 `low_head_kernel=5` 叠 `out(k=3)` 形成 `7` bin（`219 Hz`）频率感受野，易横向抹糊 `0–1 kHz` 细谐波。

本轮放弃 32 条小样本过拟合，改在全量三麦训练集跑 `20k` 步泛化对照。
利用芯片 64 MHz 定律预审，两组 4 块 `ABCD + ch=192 + k=3` 候选均在 `10.0 ms` 预算内，且零改仓库源码即可实例。

## 1. 目标与终止条件
**目标**：在统一去门控对称损失下，于全量训练集从零跑 `20k` 步，裁决「4 块窄带无全局 `A1`（`9.19 ms`）」与「4 块配末段轻全局 `A2`（`9.77 ms`）」谁的 `0–4 kHz` 泛化谐波最接近或超越 `V7 XL`，并对比 `Map@20k` 确认架构净收益。

**终止条件**（同时满足）：
1. 通过 §5 预先固定的判据 G0 参数、流式与损失前置核验后，再启动训练。
2. 完成 `A1` 与 `A2` 各 `20k` 步全量从零训练，每 `5k` 步产出完整电池与反事实探针。
3. 输出五方并排表、同 `8` 条实录试听与双频段语谱图，按 §7 交付与停点 留档并停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_trimic_abcd_20k` 新增配置、训练、评测、试听与报告产物。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、`runs/v10_trimic_map_s1_70k/` 与并行线 `runs/v10_trimic_map_lossfix_15k/`。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`A1/A2` 参数与布局核对、种子（`42`）、GPU 拓扑与有效 batch 口径。
- 通道序固定 `[ffmic, fbmic, vpu]`，严禁向训练模式批归一化（BN）传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码包 | `shared_tf_enhancer_v10_trimic_max`（`16f56c3`，零源码改动） | 公开仓当前 `main` |
| 候选架构 | `A1 (ABCD-NoG)`：`428,166` 折叠参数、`9.19 ms`。`A2 (ABCD-G48end)`：`637,654` 折叠参数、`9.77 ms` | 本单 `V10Config` 实例 |
| 统一损失 | 去门控对称相位损失（与线 A 的 `L1` 逐字一致，避免 `snr_gate` 混杂变量） | `losses.py` 既有字段 |
| 训练管线 | 与 `V10-Map-S1` 逐字一致的全量三麦 `normal` 训练集与非对称加噪（`blockage_prob=0.0`） | 内网训练管线 |
| 对照锚点 | 同口径归档 `Map@20k`、`Map@50k`、`Map@60k`、`V7 XL (n37@50k)` 与 `v9@70k` | 已有同口径评测 |

上表固定架构单变量边界。两组新架构共用种子 `42`、相同去门控对称损失与全量三麦训练管线。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 核验 A1/A2 实例化、流式等价与损失前置闸门（G0）
1. 核对 `shared_tf_enhancer_v10_trimic_max/` 工作树干净并记录 commit SHA。
2. 按下段代码构建 `A1` 与 `A2` 模型配置及统一损失，打印参数量与 `state_layout()`：

```python
from dataclasses import replace
from shared_tf_enhancer_v10_trimic_max.model import Config as V10Config
from shared_tf_enhancer_v10_trimic_max.losses import tri_mic_split_band_loss_config

abcd_base = dict(
    num_mics=3, reference_mic=0,
    high_fusion_mode="dual_complex", high_mic_indices=(0, 1),
    low_df_order=0,
    encoder_time_kernel=1, high_encoder_time_kernel=3,
    channel_time_kernel=1, head_time_kernel=1, high_head_time_kernel=3,
    pattern="ABCD", dim=32, hidden_dim=32, use_time_proj=False,
    channel_hidden=192, low_head_kernel=3,
)
cfg_a1 = V10Config(
    **abcd_base, freq_rank=224, low_head_freq_rank=224,
    global_after_blocks=(), global_proj_dim=16, global_dim=48, global_hidden=96,
)
cfg_a2 = V10Config(
    **abcd_base, freq_rank=192, low_head_freq_rank=192,
    global_after_blocks=(3,), global_proj_dim=16, global_dim=48, global_hidden=96,
)
loss_abcd = replace(
    tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112),
    snr_gate_enabled=False,
    phase_deriv_weight=0.15,
    if_weight=None,
    gd_weight=None,
)
```

上面 `cfg_a1` 彻底移除静态全带模块，将算力投入 4 块宽频宽通道主干与 `k=3` 低频头。`cfg_a2` 在第 4 块后保留 1 个轻量全带混合器。

3. 断言精确计数：
   - `A1`：可训练 `434,054` / 折叠 `428,166`、`state=144`（`{gru: 128, encoder: 3, channel: 0, head: 13}`）。
   - `A2`：可训练 `648,822` / 折叠 `637,654`、`state=144`（`{gru: 128, encoder: 3, channel: 0, head: 13}`）。
4. 对 `A1` 与 `A2` 各跑 1 次 `15` 帧 PyTorch 逐帧流式核验，断言输出与状态最大绝对误差均 `< 1e-5`。
5. 如果训练机已安装 `onnx` 与 `onnxruntime`，就对随机初始化的 `A1` 与 `A2` 各跑 1 次 `export_onnx.py` 静态审计并核验 64 MHz 预测 `<= 10.0 ms`。如果缺少 `onnx` 依赖，就记录「未导出，待本机复核」并继续。

### 4.2 从零运行 A1 与 A2 各 20k 步全量泛化探针
1. 两组均从 `seed=42` 随机初始化，不加载任何旧权重。
2. 沿用全量三麦训练管线、fp32、有效 batch `128` 与 `blockage_prob=0.0`。
3. 参数更新器固定为 `AdamW`（`weight_decay=1e-4`、`max_grad_norm=5.0`）。前 `2000` 步由 `1e-5` 线性预热至 `3e-4`，随后 `18000` 步余弦退火至 `3e-5`，跑满 `20k` 步。
4. 每 `5k` 步存档（`5k/10k/15k/20k` 共 4 点），运行完整评测电池（`subway_mix`、`snr_m5`、`snr_p5`、`pure`）与风噪双带反事实探针。
5. **第 `10k` 步纯噪安全核查**：核对 `ratio_2k` 与 `out_power`。如果任一组在 `10k` 步出现 `ratio_2k > -75.0 dB` 或发散，就立即暂停该组并回报。

### 4.3 同里程碑横评、实录试听与 70k 架构裁决
1. 汇总 `A1@20k`、`A2@20k` 与归档 `Map@20k`（同步数直比）、`Map@50k`、`Map@60k`、`V7 XL (n37@50k)`、`v9@70k` 的七方并排表。
2. 复用 `V10-Map-S1` 的同 `8` 条实录地铁与强风样本，导出 `A1@20k`、`A2@20k`、`Map@60k`、`V7 XL` 试听 wav。
3. 同步导出 `0–1.5 kHz` 局部放大语谱图与 `0–8 kHz` 全带语谱图，重点核查 `0–1 kHz` 低频条纹锐度是否追平 `V7 XL`。
4. 明确给出 `A1` 与 `A2` 二选一结论，以及是否携胜出架构（配线 A 胜出损失）进入 `70k` 从零主训。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 参数、流式与损失前置核验 | `A1` 为 `434,054 / 428,166`，`A2` 为 `648,822 / 637,654`，`state=144`，15 帧流式误差 `< 1e-5`，`FF门控均值 == 1.0` | 停下排查配置，不开训 |
| G1 | 纯噪压制安全线（`20k`） | `ratio_2k <= -80.0 dB`、`out_power <= 3.1e-7`、`4–8 kHz` 净压噪 `>= 35 dB` | 第 `10k` 步异常则暂停复盘 |
| G2 | 同 `20k` 里程碑泛化反超 `S4` | `A1@20k` 或 `A2@20k` 至少 `1` 组相对 `Map@20k` 满足：`subway_mix STOI` 净升 `>= +0.015` 且 `subway_mix SI-SDR` 净升 `>= +0.5 dB` | 判定 4 块无明显泛化优势，停下与线 A 合并复盘 |
| G3 | 双麦利用与低中频锐度 | 风噪低带 `G4 gap >= +12.0 dB`、`full - zero_ff` 如实记录（越负代表 `FF` 贡献越大，禁止判反符号）、`0–1.5 kHz` 放大语谱明显锐于 `Map@60k` | 保留结果并停下等人工试听复核 |
| G4 | 交付完整与 `70k` 架构路由 | 产出 `5k–20k` 轨迹、七方表、实录试听包与双频段语谱图，给出 `A1/A2` 胜出者及 `70k` 建议，且未擅自续训至 `70k` | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据训练曲线事后修改阈值。

## 6. 明确禁止
- 禁止修改 `shared_tf_enhancer_v10_trimic_max/` 源码或新增未授权网络算子。
- 禁止使用 32 条小样本过拟合替代本单的全量 `20k` 步泛化训练。
- 禁止在本轮开启 `snr_gate_enabled=True`、堵孔增强（`blockage_prob=0.0`）或判别器（GAN）。
- 禁止把 `full - zero_ff` 的数值方向判反（越负越强）。
- 禁止擅自将 `20k` 探针延长至 `70k`，禁止覆盖 `V10-Map-S1` 或并行线 `runs/v10_trimic_map_lossfix_15k` 的产物。

## 7. 交付与停点
- 公开仓 commit SHA、`A1/A2` 参数与流式核验日志、条件 ONNX 静态审计摘要（如环境支持）与 `20k` 权重 SHA256。
- `A1` 与 `A2` 的 `5k–20k` 完整轨迹表，以及含 `Map@20k`、`Map@60k`、`V7 XL`、`v9@70k` 的七方并排表。
- 同 `8` 条实录样本的四方试听 wav 清单、`0–1.5 kHz` 放大语谱图与 `0–8 kHz` 全带语谱图。
- §5 预先固定的判据 G0–G4 逐条判定与唯一 `70k` 架构路由建议。完成后停下等验收，不自行启动 `70k` 主训。

## 8. 变更记录
- 2026-12-07：创建 V10-TriMic-ABCD-20k 规格。针对 `V10-Map (S4)` `50k→70k` STOI 回落且不敌 4 块 `v9@70k` / `V7 XL` 的泛化短板，零改源码验证 4 块 `ABCD + ch=192 + k=3` 的全量 `20k` 泛化收益。
