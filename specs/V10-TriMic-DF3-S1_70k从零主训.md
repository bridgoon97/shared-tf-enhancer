---
title: "V10-TriMic-DF3-S1：分频入口与低频3帧DeepFilter 70k从零主训"
type: note
project: "[[麦克风阵列拾音]]"
created: 2026-12-04
status: 待派发
priority: P0
spec_format: v1
tags: [任务规格]
---
# V10-TriMic-DF3-S1：分频入口与低频3帧DeepFilter 70k从零主训
> [!abstract] 任务卡
> - **一句话任务**：从零训满70k步V10分频DF-3三麦模型，验证全量客观与实录显著超越V9
> - **执行方**：内网 Agent
> - **基线**：GitHub 公开仓 `shared_tf_enhancer_v10_trimic_max` 最新 commit（`config_s4_split_df3.yaml`）
> - **允许改**：在独立目录新增 70k 训练配置、启动脚本、评估脚本、试听导出与报告
> - **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、历史 V9 权重与 S1–S1d 归档目录
> - **判据**：§5 预先固定的判据（观测前冻结）
> - **完成后动作**：停下等验收
> - **状态**：待派发

## 0. 本轮依据
本单承接 S1–S1d 容量探针与人工试听定型结论。上游见 [[V10-CapProbe-S1d_高频加权与低频3帧DeepFilter微探针]]。
S1d 实测 `C2-split-df3`（`8.67 ms / 1.477 MB`）创全系列最佳：统一标尺损失 `0.1913`、STOI `0.886`、低带 `+6.94 dB`、高频 FF 依赖 `-9.55 dB`。
人工试听确认：`C2-split-df3` 的 `0–4 kHz` 谐波显著更清且干净，`4–8 kHz` 饱满自然且无嘶声。

本轮采纳方案 A（两段式路线）：先关闭堵孔增强（`blockage_prob=0.0`），从零训满 `70k` 步拉满正常、强噪与风噪全量音质上限。
验收通过后再接 S2 阶段，引入堵孔与双气导丢谐波退化唤醒 `R_map` 残差兜底。
公开仓现已固化 `config_s4_split_df3.yaml`、`tri_mic_split_band_hboost_loss_config()` 及 `export_onnx.py` 的 PyTorch 2.1 兼容修复。

## 1. 目标与终止条件
**目标**：在全量三麦管线上从零训满 `70k` 步 `C2-split-df3`，验证其客观指标、纯噪压制、双麦利用、实录听感与单帧 ONNX 全部过关。

**终止条件**（同时满足）：
1. 通过 G0 全部前置核验（`26` 项单测、参数量、损失字段与三批门控探针）后再开训。
2. 完成 `70k` 步从零主训，每 `10k` 步产出完整电池指标，并执行第 `10k` 步早期纯噪安全核查。
3. 导出最佳权重单帧 ONNX、四方实录试听与 `0–8 kHz` 语谱图。输出 §5 预先固定的判据 G0–G5 判定并停下等验收。

## 2. 执行边界
- **允许改**：在独立目录 `runs/v10_trimic_df3_s1_70k` 新建训练配置、启动脚本、评测脚本、导出 ONNX、试听 wav 与报告。
- **禁止改**：`shared_tf_enhancer_v10_trimic_max/` 源码、V9 归档权重、`n37@50k` 锚点及 `runs/v10_cap_probe_s1{,b,c,d}` 归档。
- **数据等级**：PRIVATE local verification。内网音频、权重与实测数值不出内网，不回写公开仓与本 vault。
- 开工先记录：公开仓 commit SHA、`config_s4_split_df3.yaml` SHA256、种子（`42`）、GPU 拓扑与有效 batch 口径。
- 强制约束：数据集通道序锁定为 `[ffmic, fbmic, vpu]`，严禁向训练模式 BN 传入补零帧。

## 3. 基线与输入
| 项 | 值 | 来源 |
|---|---|---|
| 代码与模型 | `shared_tf_enhancer_v10_trimic_max` + `config_s4_split_df3.yaml`（`831,298 / 821,346` 参数，`state=120`） | GitHub 公开仓最新 `main` |
| 监督目标与损失 | `target=S_FB`、`target_high=S_FF`、`gate_noisy=inputs[:, 1]`、`tri_mic_split_band_hboost_loss_config(0.0092, 0.1112)` | `losses.py` |
| 堵孔开关 | `BlockageAugmentConfig(blockage_prob=0.0)`（方案 A，本轮关闭） | `augment.py` |
| 训练管线 | 沿用 V9 S1 全量三麦 `normal` 训练集与非对称风噪/地铁加噪（同步物化 `S_FB` 与 `S_FF`） | 内网训练管线 |
| 对照锚点 | 同口径已归档 `v9_s1b_fix`（`15k`）、`v9@70k` 与 `n37@50k`（V7 S1B 2ch，`-87.76 dB`） | 已有同口径评测 |

上表固定本轮全量训练契约。本轮为全新架构从零随机初始化训练，不加载任何 V9 旧权重。

## 4. 工作范围
按编号顺序执行。前一项不过，后一项的训练与测量无效。

### 4.1 拉取公开仓、单测与 G0 前置闸门（不过不开训）
1. 拉取公开仓最新 `main` 并记录 commit SHA，同步 `shared_tf_enhancer_v10_trimic_max/` 全部源码与 `config_s4_split_df3.yaml`。
2. 运行 V10 全部 `26` 项单测：`python -m unittest shared_tf_enhancer_v10_trimic_max.test_model shared_tf_enhancer_v10_trimic_max.test_mapping shared_tf_enhancer_v10_trimic_max.test_losses shared_tf_enhancer_v10_trimic_max.test_augment -v`。
3. 实例化 `config_s4_split_df3.yaml` 并断言参数量为 `831,298 / 821,346`、`state` 为 `120` 通道（`96+3+0+13+8`）。
4. 实例化 `tri_mic_split_band_hboost_loss_config(0.0092, 0.1112)` 并打印全字段，断言 `high_band_weight=2.0`、`high_under_est_weight=1.4`、`high_under_est_start_bin=128`、`snr_gate_active_only=True`、`stft_consistency_weight=0.0`、`cmvn_mel_weight=0.0`。
5. 在 `clean`、`wind`（`-5 / 0 / +5 dB` 单档）与 `pure` 批次上跑前向门控核验，断言 `gate_noisy` 路由至 `FB(1)` 且满足 G0 门控条款。

### 4.2 从零运行 70k 步全量主训与第 10k 步早期熔断核查
1. 从 `seed=42` 随机初始化，沿用 V9 S1 的多卡有效 batch 与全量三麦非对称加噪管线，保持 `blockage_prob=0.0`。
2. 参数更新器固定为 `AdamW`（`weight_decay=1e-4`、`max_grad_norm=5.0`）。前 `2000` 步由 `1e-5` 线性预热至 `3e-4`，随后 `68000` 步余弦退火至 `1e-5`，跑满 `70k` 步。
3. 每 `10k` 步存档（`10k/20k/30k/40k/50k/60k/70k` 共 7 点），记录训练/验证分项损失、完整评测电池（`subway_mix`、`snr_m5`、`pure`）、纯噪 `4–8 kHz` 压噪与风噪双带反事实探针。
4. **第 `10k` 步早期安全检查**：核对纯噪 `ratio_2k`、`out_power` 与纯噪 `4–8 kHz` 压噪量。如果第 `10k` 步出现 `ratio_2k > -75.0 dB` 或 `4–8 kHz` 纯噪净压噪 `< 20 dB`，立即暂停并回报，不空耗后续 `60k` 步算力。

### 4.3 终点优选、四方实录对比与单帧 ONNX 导出闭环
1. 在 `50k/60k/70k` 中选出综合最佳 checkpoint（记录 SHA256），与 `v9_s1b_fix`、`v9@70k`、`n37@50k` 输出四方全口径对照表。
2. 统计最佳权重在全量测试集上的 `aux["low_df_residual"]` RMS 占比，留作后续 S2 唤醒残差的基线档案。
3. 导出实录地铁低信噪比与强风噪样本的四方试听 wav 及 `0–8 kHz` 语谱图。重点核查中频谐波、高频饱满度、纯噪底噪与 `4 kHz` 衔接。如果内网 ASR 评测链已就绪，同步产出四方字错率对比。
4. 直接调用仓库 `python -m shared_tf_enhancer_v10_trimic_max.export_onnx --config shared_tf_enhancer_v10_trimic_max/config_s4_split_df3.yaml --checkpoint <best_ckpt> --out runs/v10_trimic_df3_s1_70k/onnx`（已自动兼容 PyTorch 2.1），归档 ONNX、`导出验证.json` 与 `资源预算.json`。

## 5. 预先固定的判据
观测前冻结。本节名称不得改写。

| 编号 | 判据 | 阈值 | 不过时的动作 |
|---|---|---|---|
| G0 | 单测、配置与门控前置核验 | `26` 项单测全过，参数 `831,298 / 821,346`、`state=120`，`clean >= 0.85`、`force -5 dB <= 0.30`、分档单调且 `pure` 复谱门控 `== 1.0` | 停下排查配置或管线，不开训 |
| G1 | 低高频纯噪压制不退化 | `ratio_2k <= -82.0 dB`、`out_power <= 1.2e-8`，且纯噪段 `4–8 kHz` 相对输入净压噪 `>= 30 dB`（无高频漏噪嘶声） | 第 `10k` 步触发熔断则停下复盘 `high_under_est_weight` |
| G2 | 高噪与地铁语音显著超越 V9 | `subway_mix STOI >= 0.900`，且 `subway_mix SI-SDR` 与 `snr_m5 SI-SDR` 均较 `v9@70k` 净升 `>= +0.8 dB` | 保留完整 `10k–70k` 曲线并停下复盘 |
| G3 | 双麦分频利用与全带连续性 | 风噪低带 `G4 gap >= +6.0 dB`、`4–8 kHz` `full - zero_ff` 优于 `-3.0 dB`，实录语谱与试听无 `4 kHz` 凹坑、咔嗒声或高频发毛 | 停下核查门控、分频平滑带或高频权重 |
| G4 | 单帧 ONNX 与芯片预算闭环 | 最佳权重直接由 `export_onnx.py` 导出，31 帧输出与状态误差均 `< 1e-5`，64 MHz 预测 `<= 9.0 ms`（规格 `8.67 ms`），内存 `<= 1.60 MB` | 排查权重导出或算子兼容 |
| G5 | 交付完整与 S2 路由建议 | 交付 `10k–70k` 轨迹、四方对照表、实录试听包、残差占比档案与 ONNX 审计，明确是否转入 S2 堵麦微调 | 补齐缺失产物后停下等验收 |

上述判据在观测前冻结，不得根据训练曲线事后修改阈值。

## 6. 明确禁止
- 禁止在本轮开启堵孔增强（`blockage_prob` 恒为 `0.0`）或加载 V9 旧权重初始化。
- 禁止修改 `shared_tf_enhancer_v10_trimic_max/` 下任何模型或损失源码，禁止改动 `config_s4_split_df3.yaml`。
- 禁止在未过 G0 时强行开训，禁止跳过第 `10k` 步纯噪安全检查。
- 禁止覆盖 V9、`n37@50k` 或 S1–S1d 归档目录，禁止向公开仓回传内网音频、权重或实测明细。

## 7. 交付与停点
- 公开仓 commit SHA、`config_s4_split_df3.yaml` SHA256、`26` 项单测计数、参数与损失配置核对及 G0 三批门控快照。
- `10k–70k` 全量里程碑曲线（含第 `10k` 步纯噪安全核查）、最佳权重 SHA256 及残差占比基线。
- `V10-DF3`、`v9_s1b_fix`、`v9@70k`、`n37@50k` 四方并排指标表、风噪双带反事实表、实录试听清单与 `0–8 kHz` 语谱图。
- 最佳权重单帧 ONNX 的 `导出验证.json` 与 `资源预算.json` 摘要，以及 G0–G5 逐条判定。完成后停下等验收，不自行启动 S2 堵麦微调。

## 8. 变更记录
- 2026-12-04：创建 V10-TriMic-DF3-S1 `70k` 从零主训规格。基于 S1d 主客观一致定型的 `C2-split-df3`（`8.67 ms / 1.477 MB`）与 `hboost` 分频段损失，按方案 A 先关闭堵孔训满 `70k` 音质基线。
