# V9 TriMic（基于 V7 主干）：3 路联合输入 `[FF, FB, VPU]` + `4–8 kHz` 双麦复数融合

## 设计目标与改动范围

本包独立于 V7（`shared_tf_enhancer_v7_hybridmap`）与 V8，直接沿用已验证 `10 ms` 算力边界的 V7 主干。V7 与 V8 文件保持原样。

本版面向真实佩戴下 `FF` 与 `FB` 不存在全局最优通道的问题，在 V7 的 `1.0 MB` 内存与 `4.07 G/s` 算力预算内完成三项核心升级：

- **3 路联合复谱输入**：输入固定为 `[FF, FB, VPU]`（`num_mics=3`，通道序 `0=FF, 1=FB, 2=VPU`）。首层卷积扩为 `6→32`。
- **`4–8 kHz` 双麦复数加权融合头**：升级为 `dual_complex` 模式，`high_head` 输出 4 通道 ERB 复数权重。通过纯 4D 实数乘加实现双麦复融合，同时保留 `single_real` 消融模式。
- **面向多麦监督的解耦损失与堵孔开关**：
  - `losses.py` 提供 `tri_mic_s1b_loss_config()` 与分频段预设 `tri_mic_split_band_loss_config()`（`0–4 kHz` 对齐 `S_FB`、`4–8 kHz` 对齐 `S_FF`，`3.5–4.5 kHz` 幅度余弦平滑）。启用活跃区门控 `snr_gate_active_only=True`，静音、纯噪与谷底复谱门控恒为 `1.0`。
  - `augment.py` 提供三档单麦脏污堵孔增强（第 1 步 `blockage_prob=0.0`，第 2 步 `0.08`）。另附反事实探针 `run_counterfactual_probe`。
- **保持不变的部署边界**：单张量状态 `[B, 128, 160, 1]`（`80.0 KiB`，DSP 持有）、零新增 GRU、零新增 Sigmoid/Tanh 门控。

## 实测资源审计对照（同口径 `resource_audit.py`）

> 以下为固定 `B=1/T=1`、FP16 激活、INT8 滤波器（`1 B/元素`）、FP32 bias、DSP 持有状态口径下的静态审计结果，不替代芯片编译器实测。

| 指标 | V7 HybridMap（2 路） | V9 TriMic（基于 V7，3 路双麦复融合） | 变化 |
|---|---:|---:|---:|
| 可训练参数量 | 291,011 | **291,494** | +483 |
| BN 折叠后参数量 | 286,403 | **286,886** | +483 |
| 权重常量对齐字节（INT8） | 378,880 B | **385,024 B** | +6.0 KB |
| 活跃张量峰值字节 | 182,272 B | **190,464 B** | +8.0 KB |
| 状态持久缓冲（DSP 持有） | 81,920 B | **81,920 B** | **+0 B** |
| 规划总内存字节 | 896,564 B（0.90 MB） | **910,900 B（0.91 MB）** | 距 1.0 MB 剩 89 KB |
| FLOPs 每秒音频（100 fps） | 4.07 G | **4.07 G** | 与 V7 持平（+0.1%） |
| ONNX 算子节点数 | 186 | **216** | +30（零新增门控） |
| 门控非线性（Sigmoid / Tanh） | 8 / 4 | **8 / 4** | **+0 / +0** |
| 31 帧连续状态导出最大误差 | 1.19e-7 | **4.77e-7** | 严格流式等价 |

## 快速运行与测试

```bash
# 导出单帧 ONNX 并运行静态资源审计
python -m shared_tf_enhancer_v9_trimic.export_onnx

# 运行全套单元测试（28 项：模型、双麦高频融合、分频段门控损失与堵孔增强）
python -m unittest \
  shared_tf_enhancer_v9_trimic.test_model \
  shared_tf_enhancer_v9_trimic.test_mapping \
  shared_tf_enhancer_v9_trimic.test_losses \
  shared_tf_enhancer_v9_trimic.test_augment -v
```

## Checkpoint 契约

导出训练权重时传入 `--checkpoint`，checkpoint 须包含三个字段：

- `architecture`：字符串 `"V9TriMic"`。
- `config`：`dataclasses.asdict(model.config)`。
- `model`：未折叠模型的 `state_dict()`。
