# V10 TriMic-Max：`~1.8 MB / ~10 ms` 上限模型（V9 三路输入 + 因果 `k_t=3` 卷积 + 原生 `GRU`）

本包独立于 V7、V8 与 V9，原目录文件保持不变。目标是在约 `1.8 MB` 规划内存与 `64 MHz` 下约 `10 ms` 预测时延内拉满音质上限，供先期追效果，后续工程化阶段可向同族 `S2` / `S4` 蒸馏压缩。

## 核心改动

1. **输入与输出沿用 V9 TriMic**
   - 输入固定 `3` 路复谱 `[FF, FB, VPU]`（`[B, 3, 2, 256, T]`），部署单帧为 `[1, 6, 256, 1]`。
   - `0–4 kHz`（低 `128` 点）默认直接预测复谱。通过 `low_df_order=3` 与 `low_df_mic_indices=(0, 1)` 可切换为 3 帧双麦复数 Deep Filter 加 Mapping 残差。
   - `4–8 kHz`（高 `32` ERB 带）默认走双麦复数加权融合（`dual_complex`），保留 `single_real` 消融开关。
   - 完整复用 V9 的 `losses.py`（支持全带 `S_FF` 与分频段 `0–4 kHz S_FB + 4–8 kHz S_FF` 双目标、活跃区 SNR 门控与独立 IF）、`augment.py`（三档堵孔增强）与 `discriminators.py`。
2. **因果时间卷积 `k_t=3`（看 `t-2, t-1, t`，零前视）**
   - 默认配置 `config.yaml`（`V10-B`）：将入口 `encoder` 升为 `Conv2d(6→32, (3, 3))`，将出口 `low_head.local_conv` 与 `high_head` 升为因果 `(3, 3)` 卷积，主干保留 `3` 层窄带原生 `GRU`（`ABC`）。
   - 备选配置 `config_all_kt3.yaml`（`V10-C`）：同时将 `2` 块主干（`AB`）内的 `channel[0]` 也升为因果 `Conv2d(32→160, (1, 3))`，全网卷积均看 `3` 帧。
   - 支持通过独立字段 `high_encoder_time_kernel` 与 `high_head_time_kernel` 仅对 `4–8 kHz` 入口与出口开启因果 `k_t=3`（保持 `0–4 kHz` 为 `k_t=1`），高频缓存分别紧凑打包为 `3` 与 `13` 通道。
   - 全部因果历史缓存与 `GRU` 状态拼入同一状态张量 `[B, C_state, 160, 1]`，保持单帧图 `2` 入 `2` 出接口不变。
3. **低复用容量分配与芯片友好默认导出**
   - 令 `dim = hidden_dim = 32` 并移除 `proj` 过渡层，将约 `1.07M` 折叠参数投入宽 `freq`（`160→256→160`）、双点 `GlobalConvMixer(64→128→64)` 与 `LowFreqHarmonicHead(256)`。
   - 默认导出采用原生 ONNX `GRU`（`seq_len=1, batch=160`）、置空未用 `GRU output[0]`，并开启 `opt1/2/3`（ERB 零转置、折叠残差 `0.5`、`freq` `Gemm` 化）。

## 实测静态审计与 64 MHz 芯片定律预测

| 指标 | 默认 `V10-B` (`config.yaml`) | 备选 `V10-C` (`config_all_kt3.yaml`) |
|---|---:|---:|
| 主干与 `k_t=3` 范围 | `3` 块 `ABC`，头尾 `Conv` 为 `k_t=3` | `2` 块 `AB`，头尾加块内 `ch[0]` 均为 `k_t=3` |
| 可训练 / BN 折叠参数量 | 1,087,622 / **1,071,494** | 1,049,062 / **1,033,958** |
| 权重常量对齐字节（INT8） | 1,243,648 B（`1.21 MB`） | 1,192,960 B（`1.16 MB`） |
| 活跃张量峰值字节 | 190,464 B（`186 KB`） | 221,184 B（`216 KB`） |
| DSP 状态双向载荷（`state` 通道） | 112,640 B（`172` 通道：`96` GRU + `76` 缓存） | 174,080 B（`268` 通道：`64` GRU + `204` 缓存） |
| 规划总内存（含 `319 KB` 旧指令预留） | **`1.770 MB`** | **`1.750 MB`** |
| FLOPs 每秒音频（100 fps） | `4.35 G/s` | `4.18 G/s` |
| ONNX 节点数（含原生 `GRU`） | `206`（`3` 个 `GRU`，`0` 零散 `Sigmoid/Tanh`） | `205`（`2` 个 `GRU`，`0` 零散 `Sigmoid/Tanh`） |
| **64 MHz 定律预测周期 / 耗时** | **`643,396` cycles（`10.25 ms`）** | **`675,228` cycles（`10.75 ms`）** |
| 31 帧 ORT 连续流式最大误差 | `1.13e-6`（输出）/ `7.15e-7`（状态） | `< 2e-6` |

上述 `64 MHz` 预测值基于实测校准定律自动算出，不替代芯片编译器最终上板验收。

## 快速运行与单测

```bash
# 导出默认 V10-B 单帧 ONNX、静态资源审计与 64 MHz 定律预测
python -m shared_tf_enhancer_v10_trimic_max.export_onnx

# 切换导出 V10-C（全网含块内均为 k_t=3）
python -m shared_tf_enhancer_v10_trimic_max.export_onnx \
  --config shared_tf_enhancer_v10_trimic_max/config_all_kt3.yaml \
  --out shared_tf_enhancer_v10_trimic_max/artifacts_all_kt3

# 导出 S4 分频入口纯 Mapping 甜点版（8.30 ms / 1.444 MB）
python -m shared_tf_enhancer_v10_trimic_max.export_onnx \
  --config shared_tf_enhancer_v10_trimic_max/config_s4_split_map.yaml \
  --out shared_tf_enhancer_v10_trimic_max/artifacts_s4_split_map

# 导出 S4 分频段 DF-3 甜点定型版（8.67 ms / 1.477 MB）
python -m shared_tf_enhancer_v10_trimic_max.export_onnx \
  --config shared_tf_enhancer_v10_trimic_max/config_s4_split_df3.yaml \
  --out shared_tf_enhancer_v10_trimic_max/artifacts_s4_split_df3

# 运行全套 27 项单元测试（模型因果、分频入口/出口 k_t=3、低频 DF-3 流式、YAML/hboost 预设、双麦复融合与堵孔增强）
python -m unittest \
  shared_tf_enhancer_v10_trimic_max.test_model \
  shared_tf_enhancer_v10_trimic_max.test_mapping \
  shared_tf_enhancer_v10_trimic_max.test_losses \
  shared_tf_enhancer_v10_trimic_max.test_augment -v
```

## Checkpoint 契约

导出训练权重时传入 `--checkpoint`，checkpoint 须包含三个字段：

- `architecture`：字符串 `"V10TriMicMax"`。
- `config`：`dataclasses.asdict(model.config)`。
- `model`：未折叠模型的 `state_dict()`。
