# Shared TF Enhancer (V1–V10)

面向端侧 NPU（单核、静态 shape、16 kHz / 10 ms 帧移）的共享时频语音增强网络演进仓库，包含各版本模型实现、流式单帧 ONNX 导出、静态资源审计、谐波混合与判别器训练损失，以及配套实验任务规格。

## 版本总览

| 目录 | 架构定位 | 折叠参数量 | 规划总内存 (INT8口径) | FLOPs/s (100 fps) | 节点数 | 备注 |
|---|---|---:|---:|---:|---:|---|
| `shared_tf_enhancer/` | V1/V2 初版 ERB128 共享时频主干 | — | — | — | — | 早期探索基线 |
| `shared_tf_enhancer_v3/` | V3 Balanced（含 BN 折叠） | — | — | — | — | 均衡主干演进 |
| `shared_tf_enhancer_v4/` | V4 1M 内存 / 1G 算力预算版 | — | — | — | — | 首次单帧 ONNX 与审计闭环 |
| `shared_tf_enhancer_v5/` | V5 104K 内存预算版 | — | — | — | — | 轻量化主干 |
| `shared_tf_enhancer_v5_mask/` | V5 掩码版（ERB144 / U2 ERB152） | — | — | — | — | 频带扩展对照 |
| `shared_tf_enhancer_v6_linmask/` | V6 线性无界乘性掩码（ABCD 四块） | 286,403 | 0.91 MB | 4.07 G | 223 | 低频线性复数掩码 + 高频 32 带实掩码 |
| `shared_tf_enhancer_v7_hybridmap/` | V7 混合头（低频复谱 Mapping + 高频 Mask） | 286,403 | 0.90 MB | 4.07 G | 152 | 默认保留原生 `GRU`（`seq_len=1` 不拆开，`--unfold-gru` 可回退旧版）；含 `HarmonicHybridLoss` 与 `HarmonicGANLoss` |
| `shared_tf_enhancer_v7_magerb/` | **V7MagERB（0–4/5 kHz 复谱 + 高频幅度 ERB + mag_mask/mag_map 双模式，含 V7 XL 配置）** | **286,531** | **0.87 MB** | **4.06 G** | **118–123** | 消除复谱 ERB 窗中心 `(-1)^k` 相消；支持 `crossover_hz` 4000/5000 切换、`--dsp-phase` 与 DSP `alpha-max+beta-min` 幅值模拟 |
| `shared_tf_enhancer_v8_convglobal/` | V8 方案 B（1.82M 大容量纯 Conv 全带混合 + 低频谐波精修头） | 1,119,107 | 1.82 MB | 5.25 G | 232 | 2 路输入 `[Mic, VPU]`，零 `seq_len>1` GRU，状态 `80.0 KiB` |
| `shared_tf_enhancer_v9_trimic/` | V9 TriMic（基于 V7 主干，3 路 `[FF, FB, VPU]` + 4–8 kHz 双麦复融合） | 286,886 | 0.91 MB | 4.07 G | 216 | 守住 V7 1.0 MB / 10 ms 算力边界；S1B 极简损失 + 活跃区门控 + 分频段双目标 + 独立 IF + 三档堵孔开关 |
| `shared_tf_enhancer_v10_trimic_max/` | **V10 TriMic Max（三麦低复用主干 + 因果时间卷积，含 S4 / V10-B / V10-C）** | **1,071,494** | **1.72 MB** | **4.62 G** | **213** | 支持分频段入口/出口因果 `k_t=3`、低频 `low_df_order` 多帧复数 DF 加残差与分频段双目标损失 |

> 注：表中内存与 FLOPs 来自各版本 `resource_audit.py` 的静态审计（固定 `B=1/T=1`、FP16 激活、INT8 滤波器、DSP 持有状态），不替代芯片编译器实测。

## 实验规格目录（`specs/`）

- `V6-L1_帧间近零降噪的预算结构规格.md`
- `V7-Loss-S1_阶段1谐波混合损失接入与训练.md`
- `V7-Loss-S2_阶段2判别器微调与止损验证.md`
- `V7-Loss-S2G_闸门检查与阶段2启动联动.md`
- `V7-Loss-S1R_新数据管线70k从零重训与压噪损失定版.md`
- `V7-Loss-S1R2_零点梯度解劫持与高频辅音恢复探针.md`
- `V7-Loss-S1B_n36管线极简基线损失70k控制变量对照.md`
- `V7-Loss-S1R2-70k_n36管线解劫持与护辅音70k从零重训.md`
- `V7-CapProbe-S0_容量验证与浅宽ABAB过拟合诊断.md`
- `V8-ConvGlobal-S1B_1.8M大容量方案B与V7极简基线70k对照.md`
- `V9-TriMic-S1_三路联合输入与FF门控损失基线训练.md`
- `V9-TriMic-S1B-Fix_活跃区门控修复与S1B极简损失快探针.md`
- `V9-TriMic-S2_脏污堵孔三档增强微调与退化门禁.md`
- `V10-CapProbe-S1_三麦低复用候选与V10因果卷积容量探针.md`
- `V10-CapProbe-S1b_S4高频因果卷积微探针.md`
- `V10-CapProbe-S1c_中频谐波归因与分频入口微探针.md`
- `V10-CapProbe-S1d_高频加权与低频3帧DeepFilter微探针.md`
- `V10-TriMic-DF3-S1_70k从零主训.md`
- `V10-TriMic-Map-S1_分频入口纯Mapping70k主训.md`
- `V10-TriMic-Map-LossFix-15k_去门控对称相位与谐波护估快探针.md`
- `V10-TriMic-ABCD-20k_四块窄带无全局全量泛化探针.md`
- `V7XL-TriMic-X1-50k_全带三路输入与分频双目标可行性验证.md`
- `V7XL-TriMic-X2-50k_低频隔离FF输入与分频双目标可行性验证.md`
- `V7XL-2ch-F1-15k_局部谷底压噪与防颤抖微调.md`
- `V7XL-2ch-Diag-M1_金属声根因零训练拆因诊断.md`
- `V7XL-2ch-A1-15k_谱包络对齐与去相位收缩微调.md`
- `V7XL-2ch-A2-12k_活跃区谐波过冲削峰与高分辨线性SC微调.md`
- `V7XL-Diag-FR1_FB中频耳廓反射频响与SNR核查.md`
- `V7MagERB-Pre1_battery修复与SBM目标相干频响质检.md`
- `V7XL-2ch-A3-12k_高分辨窄带非对称过估与谐波去抖微调.md`
- `V7MagERB-2ch-4kMap-A3v2-50k_全频段Mapping与去噪感损失从零主训.md`
- `V7XL-2ch-A3v2-6k_n37基座去噪感短抛光收口.md`
- `V7XL-Diag-ERB1_输入端ERB高频复谱相消核查.md`
- `V7XL-MagERB-F1-15k_高频非语音竖条压制微调.md`
- `V7XL-MagERB-F1H-9k_高频专属防竖条微调.md`

## NPU 编译器微基准探针（`npu_probes/`）

- `npu_probes/onnx/P0, P0b, P1–P7`：`9` 张随机初始化单帧静态 ONNX。除 `P0` 保留旧版手拆 GRU 作参照外，其余含 GRU 探针（`P0b`、`P1`、`P2`、`P3`、`P4`、`P6`、`P7`）全部采用原生 ONNX `GRU`（`seq_len=1, batch=160`）。
- `npu_probes/静态资源审计对比表.md` 与 `npu_probes/编译部门测试清单.md`：静态算子拆账、A/B 对照矩阵与回填模板。
- `npu_probes/scripts/export_probes.py`：探针导出、31 帧 ORT 流式校验及 `ShallowTConvEnhancer` / `ShallowMatMulEnhancer` 参考实现。

## 快速验证

```bash
# 验证 V7（34 项单测）
python -m unittest \
  shared_tf_enhancer_v7_hybridmap.test_model \
  shared_tf_enhancer_v7_hybridmap.test_mapping \
  shared_tf_enhancer_v7_hybridmap.test_losses -v

# 验证 V8 方案 B（30 项单测）
python -m unittest \
  shared_tf_enhancer_v8_convglobal.test_model \
  shared_tf_enhancer_v8_convglobal.test_mapping \
  shared_tf_enhancer_v8_convglobal.test_losses -v

# 验证 V9 TriMic（28 项单测）
python -m unittest \
  shared_tf_enhancer_v9_trimic.test_model \
  shared_tf_enhancer_v9_trimic.test_mapping \
  shared_tf_enhancer_v9_trimic.test_losses \
  shared_tf_enhancer_v9_trimic.test_augment -v

# 验证 V10 TriMic Max（27 项单测）
python -m unittest \
  shared_tf_enhancer_v10_trimic_max.test_model \
  shared_tf_enhancer_v10_trimic_max.test_mapping \
  shared_tf_enhancer_v10_trimic_max.test_losses \
  shared_tf_enhancer_v10_trimic_max.test_augment -v

# 验证 V7MagERB（29 项单测）
python -m unittest \
  shared_tf_enhancer_v7_magerb.test_model \
  shared_tf_enhancer_v7_magerb.test_mapping \
  shared_tf_enhancer_v7_magerb.test_losses -v

# 导出 V10 单帧 ONNX 与静态资源审计
python -m shared_tf_enhancer_v10_trimic_max.export_onnx
```

## 数据与边界声明

本仓库仅包含模型结构、损失实现、合成 CPU 单元测试、随机初始化单帧 ONNX 与脱敏实验规格，不含任何训练数据、音频样本、已训练权重或私有凭据。
