# V8 ConvGlobal（方案 B）：双点纯 Conv 全带混合 + 低频谐波精修头

## 设计目标与改动范围

本包独立于 V7（`shared_tf_enhancer_v7_hybridmap`）。V7 文件保持原样。

目标是在总规划内存 `1.5–2.0 MB` 区间内显著扩大 `0–4 kHz` 谐波拟合容量，同时严守单帧 `seq_len > 1` GRU 禁用边界并控制 FLOPs 涨幅。

相对 V7 的三处结构升级（全部采用纯 4D `Conv2d + ReLU`，零新增 GRU，零新增状态）：

- **频率 MLP 扩宽**：4 个主干块 `ABCD` 的 `freq_rank` 从 `160` 扩至 `224`（`1.4×`），零新增节点，直接增强跨频 `F0 → k·F0` 非线性映射。
- **双点纯 Conv 全带联合混合器**：在 B 块后（索引 `1`）与 D 块后（索引 `3`）各插入 1 个 `GlobalConvMixer`：
  `Conv1×1(32→16) → Reshape([B, 2560, 1, T]) → Conv1×1(2560→64→128→64→2560) → Reshape → Conv1×1(16→32) → 残差加回`。
  该模块在单帧内完成 `160` 频点与 `16` 通道的全耦合交互，每帧独立执行，严格因果，所有 BN 可全部折叠。
- **0–4 kHz 低频专属谐波精修头**：将 V7 原有 `194` 参数的单层 `low_head` 升级为 `LowFreqHarmonicHead`（仅运行于低 `128` 频点）：
  `128→192→128` 低频跨频精修 MLP + `5×1` 宽局部频谱卷积 + `3×1` 复谱输出头。
- **保持不变的接口**：
  - 训练输入 `[B, M, 2, 256, T]`，输出增强复谱 `[B, 2, 256, T]`（`0–4 kHz` 直接复谱 mapping，`4–8 kHz` 为 32 带 ERB 实增益 mask）。
  - 单张量状态接口 `[B, 128, 160, 1]`（`80.0 KiB`，DSP 持有），与 V7 逐字节一致，部署侧无需修改状态 DMA 接口。
  - 复用 `HarmonicHybridLoss`（含零点梯度解劫持与高频护辅音保护）及 `HarmonicGANLoss`（MPD + MRD，训练期可选）。

## 实测资源审计对照（同口径 `resource_audit.py`）

> 以下为固定 `B=1/T=1`、FP16 激活、INT8 滤波器（`1 B/元素`）、FP32 bias、DSP 持有状态口径下的静态审计结果，不替代芯片编译器实测。

| 指标 | V7 HybridMap 基线 | V8 ConvGlobal（方案 B） | 变化 |
|---|---:|---:|---:|
| 可训练参数量 | 291,011 | **1,136,387** | **3.91×** |
| BN 折叠后参数量 | 286,403 | **1,119,107** | **3.91×** |
| 权重常量对齐字节（INT8） | 378,880 B | **1,297,408 B** | +0.92 MB |
| 活跃张量峰值字节 | 182,272 B | **182,272 B** | **+0 B** |
| 状态持久缓冲（DSP 持有） | 81,920 B | **81,920 B** | **+0 B** |
| 规划总内存字节 | 896,564 B（0.90 MB） | **1,815,092 B（1.82 MB）** | 距 2.0 MB 剩 185 KB |
| FLOPs 每秒音频（100 fps） | 4.07 G | **5.25 G** | **+28.9%**（距 6.0 G 剩 0.75 G） |
| ONNX 算子节点数 | 186 | **232** | +46（与 V6 的 223 同量级） |
| 门控非线性（Sigmoid / Tanh） | 8 / 4 | **8 / 4** | **+0 / +0** |
| 31 帧连续状态导出最大误差 | 1.19e-7 | **1.19e-7** | 严格流式等价 |

指令与 task 预留沿用 V6 旧图（`223` 节点）的 `319,028 B` 估算。全带层每帧读取权重约 `1.30 MB`（`100 fps` 约 `130 MB/s`）。正式长训前应先将导出的随机初始化单帧 ONNX 送入供应商编译器，复核真实 SRAM 占用与 `10 ms` 帧耗时余量。

## 快速运行与测试

```bash
# 导出单帧 ONNX 并运行静态资源审计
python -m shared_tf_enhancer_v8_convglobal.export_onnx

# 运行全套单元测试（模型、流式、映射与损失）
python -m unittest \
  shared_tf_enhancer_v8_convglobal.test_model \
  shared_tf_enhancer_v8_convglobal.test_mapping \
  shared_tf_enhancer_v8_convglobal.test_losses -v
```

## Checkpoint 契约

导出训练权重时传入 `--checkpoint`，checkpoint 须包含三个字段：

- `architecture`：字符串 `"V8ConvGlobal"`。
- `config`：`dataclasses.asdict(model.config)`。
- `model`：未折叠模型的 `state_dict()`。
