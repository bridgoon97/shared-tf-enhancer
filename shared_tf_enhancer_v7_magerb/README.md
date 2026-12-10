# V7MagERB：分频幅度 ERB 输入与双模式高频头（支持 4 kHz / 5 kHz 切换）

本包独立于 `shared_tf_enhancer_v7_hybridmap` 与 `shared_tf_enhancer_v10_trimic_max`，原目录保持不变。

## 核心改动

1. **分频输入，消除高频 ERB 复谱相消**
   - `0–f_c` 低频段输入各麦复谱 `low_spec = [B, 2M, low_bins, T]`，进入 `low_encoder`。
   - `f_c–8 kHz` 高频段仅对气导麦（`mag_mic_indices`，2 通道取 `FB=(0,)`，3 通道取 `FF/FB=(0, 1)`，不计算 `VPU`）在 DSP 侧逐 bin 算非负幅值 `high_mag = [B, K, high_bins, T]`。
   - `ERBTransform.encode_high` 仅压缩非负幅值，消除标准 STFT（短时傅里叶变换）窗中心 `(-1)^k` 反相带来的 `20–34 dB` 复谱抵消。
   - 参考麦高频单位相位 `high_ref_phase = [B, 2, high_bins, T]` 不进 ERB 与主干，直通输出头用于复谱重合成。
   - 提供 `compute_high_mag_and_phase(..., mode="exact" | "alpha_beta")`，支持在训练或评测期模拟 DSP 定点 `alpha-max + beta-min` 近似幅值。

2. **统一双模式高频输出头（`high_output_mode`）**
   - `mag_mask`（默认）：高频头输出实增益，展开后直接拍在参考麦幅值上（`high_mag_out = ref_high_mag * high_gain`），再乘 `high_ref_phase` 还原复谱。
   - `mag_map`：高频头经 `ReLU` 直接预测非负高频 ERB 幅度包络，展开成 `high_mag_out` 后乘 `high_ref_phase` 还原复谱。零 `Exp/Log` 算子且支持纯噪精确压零。

3. **可配置分频点（`crossover_hz`：`4000` 或 `5000`）**
   - `crossover_hz: 4000`：自动对应 `low_bins=128`（`0–4 kHz`）、`high_bins=128`、默认 `high_bands=32`、`num_freqs=160`、`freq_rank=160`。
   - `crossover_hz: 5000`：自动对应 `low_bins=160`（`0–5 kHz`）、`high_bins=96`、默认 `high_bands=16`（可显式改 `32`）、`num_freqs=176`、`freq_rank=176`。
   - 切换 `crossover_hz=5000` 训练时，建议损失 `HarmonicHybridLossConfig` 中的复谱与相位导数边界仍保持 `low_bins=128`（`0–4 kHz`），`4–5 kHz` 仅用幅度与多分辨率 STFT 监督。

4. **NPU 单帧部署零非线性扩张**
   - 默认导出（`FrameExport(..., output_high_mag_only=False)`）：输入 `(low_spec, high_mag, high_ref_phase, state)`，输出 `(enh_frame, state_next)`。
   - 传 `--dsp-phase` 时把高频相位复乘留在 DSP 侧：输入 `(low_spec, high_mag, state)`，输出 `(low_spec_out, high_mag_out, state_next)`。
   - 部署图保持原生 ONNX `GRU`（`seq_len=1`）、置空未消费 `GRU Y` 与 `opt1/2/3`，图内零 `Sqrt/Div/Pow/Exp/Log/Sigmoid/Tanh`。

## 实测静态审计（2 通道 `[FB, VPU]`，随机初始化导出）

| 配置 | 分频布局（`low+erb=F`） | 可训练 / 折叠参数 | ONNX 节点 | 规划总内存（含 `319 KB` 预留） | FLOPs/s | 31 帧 ORT 最大误差 |
|---|---|---:|---:|---:|---:|---:|
| `config.yaml` (`4k_mag_mask`) | `128 + 32 = 160` | 291,139 / **286,531** | `123` | **888,372 B**（余 `111.6 KB`） | `4.06 G/s` | `1.19e-7` |
| `config_high_map.yaml` (`4k_mag_map`) | `128 + 32 = 160` | 291,139 / **286,531** | `118` | **882,228 B**（余 `117.8 KB`） | `4.06 G/s` | `1.49e-8` |
| `config_5k_mask.yaml` (`5k_mag_mask`) | `160 + 16 = 176` | 334,531 / **329,667** | `123` | **941,108 B**（余 `58.9 KB`） | `4.61 G/s` | `1.19e-7` |
| `config_5k_map.yaml` (`5k_mag_map`) | `160 + 16 = 176` | 334,531 / **329,667** | `118` | **935,988 B**（余 `64.0 KB`） | `4.61 G/s` | `1.49e-8` |

### V7 XL 配置（`dim=48, hidden_dim=32, freq_rank=352, channel_hidden=288, ABCD`）

| 配置 | 分频布局（`low+erb=F`） | 折叠参数 | FLOPs/s | 规划总内存 | 64 MHz 推算时延 |
|---|---|---:|---:|---:|---:|
| `config_v7xl_4k_mask.yaml` | `128 + 48 = 176` | `648,739` | `10.30 G/s` | `1,327.6 KB` | `15.29 ms` |
| `config_v7xl_4k_map.yaml` | `128 + 48 = 176` | `648,739` | `10.30 G/s` | `1,321.6 KB` | `15.28 ms` |
| `config_v7xl_5k_mask.yaml` | `160 + 16 = 176` | `648,739` | `10.30 G/s` | `1,317.1 KB` | `15.27 ms` |
| `config_v7xl_5k_map.yaml` | `160 + 16 = 176` | `648,739` | `10.30 G/s` | `1,312.1 KB` | `15.26 ms` |

上表静态预算不包含供应商编译器实测指令重算，最终片上耗时以芯片编译报告为准。

## 快速运行与单测

```bash
# 导出 4 kHz / 5 kHz 与 mag_mask / mag_map 单帧图
python -m shared_tf_enhancer_v7_magerb.export_onnx --config shared_tf_enhancer_v7_magerb/config.yaml
python -m shared_tf_enhancer_v7_magerb.export_onnx --config shared_tf_enhancer_v7_magerb/config_high_map.yaml
python -m shared_tf_enhancer_v7_magerb.export_onnx --config shared_tf_enhancer_v7_magerb/config_5k_mask.yaml
python -m shared_tf_enhancer_v7_magerb.export_onnx --config shared_tf_enhancer_v7_magerb/config_5k_map.yaml

# 将高频相位复乘留在 DSP 侧导出
python -m shared_tf_enhancer_v7_magerb.export_onnx --config shared_tf_enhancer_v7_magerb/config_high_map.yaml --dsp-phase

# 运行全套 28 项单元测试
python -m unittest \
  shared_tf_enhancer_v7_magerb.test_model \
  shared_tf_enhancer_v7_magerb.test_mapping \
  shared_tf_enhancer_v7_magerb.test_losses -v
```

## Checkpoint 契约

导出训练权重时传入 `--checkpoint`，须包含三个字段：

- `architecture`：字符串 `"V7MagERB"`。
- `config`：`dataclasses.asdict(model.config)`。
- `model`：未折叠模型的 `state_dict()`。
