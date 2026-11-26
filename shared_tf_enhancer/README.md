# 共享块多麦语音增强 PyTorch 原型

实现目标：2/3 麦输入，固定 ERB 压缩，频率 MLP 与时间 GRU/LSTM 交替，支持同构块跨深度共享。它是待训练的结构原型，不是已有训练权重或论文复现结果；未执行 NPU 编译、量化和语音质量评估。

## 数据路径

```text
B,M,2,256,T 实虚谱（512 FFT 丢 DC）
  → ERB：前 64 bins 直通，后 192 bins → 64 bands
  → B,M,2,128,T
  → 因果 Conv2d 编码器（频率×时间默认 3×3，stride=1）
  → 按 pattern 执行同构块
      LN → 可选局部频率深度卷积 → 低秩频率 MLP → 残差
      LN → 通道 MLP → 残差
      LN → 时间 GRU/LSTM → 投影 → 残差
  → 因果 Conv2d 解码器（默认 3×3，stride=1）→ B,2,128,T
  → ERB 近似重建 → B,2,256,T
  → 默认加上原始参考麦复数谱
```

实虚维大小为 2，顺序为 real、imag。频率轴没有任何 GRU/LSTM；时间路径的全部频点并行计算。LayerNorm 只作用于特征维，不跨时间统计。频率 MLP 的频率矩阵由全部特征通道共享，另有通道 MLP 完成通道混合。

Encoder/Decoder 都使用 Conv2d，频率对称补零、时间仅在序列起点左补零，不读取未来。每层默认读取当前帧和前两帧；分块调用通过外部缓存延续历史。没有频率下采样，因此 Decoder 无需转置卷积。YAML 的 `encoder_kernel_freq/time` 和 `decoder_kernel_freq/time` 可分别修改；频率核为正奇数，时间核为任意正整数。设为 1×1 可做逐点投影对照。

本版流式 state 从旧版单个张量改为三个张量组成的字典；旧 Linear Encoder/Decoder checkpoint 不能直接严格加载，需要重新训练或另行做权重迁移。

## ERB 的具体定义

- 默认采样率 16 kHz，FFT 长度 512；输入为 FFT bins 1..256（含 Nyquist，不含 DC）。
- 前 64 点对应 31.25..2000 Hz，逐点保留；“0～2 kHz”不包含已丢弃的 DC。
- 后 192 点对应 2031.25..8000 Hz，按 ERB-rate 等距中心构造 64 个三角滤波器。ERB-rate 使用 `21.4*log10(1+0.00437*f)`。
- 分析矩阵每个频带归一化为加权平均；重建矩阵按每个输出频点归一化为频带插值。高频常量可保持，但任意高频谱不能精确恢复。
- 实部和虚部分别用同一组实值矩阵处理；这是复数谱压缩，不是能量谱或幅度谱压缩。
- 矩阵注册为固定 buffer，随模型保存和迁移，不计入可训练参数。两个高频矩阵合计 24,576 个常量：FP32 为 96 KiB，FP16 为 48 KiB；最终编译常量内存还需实测。
- `output_mode: residual` 时，先重建预测修正量，再加未经压缩的参考麦谱；零修正会逐点返回参考麦。`mapping` 则直接返回重建后的预测谱，没有参考旁路。

残差模式保留参考谱的细节，同时也意味着高频修正受 64 个频带的表达能力限制；强窄带抑制等能力需要训练评估。

## 安装与运行

从本文件夹的上一级执行：

```bash
python -m pip install -r shared_tf_enhancer/requirements.txt
python shared_tf_enhancer/model.py
python shared_tf_enhancer/model.py --all-presets
python shared_tf_enhancer/model.py --preset medium --experiment shared
python -m unittest shared_tf_enhancer.test_model -v
```

所有配置集中在 `config.yaml`。优先级为：`defaults < presets 中选定项 < experiments 中选定项 < overrides < Python 调用 overrides`。CLI 的 `--preset/--experiment` 覆盖 YAML 的 selection。未知模型字段会报错，避免拼错后悄悄使用默认值。

例如，用 2 麦、medium、6 次全共享、LSTM：

```yaml
selection:
  preset: medium
  experiment: shared
overrides:
  num_mics: 2
  pattern: AAAAAA
  temporal_cell: lstm
```

将以上部分改入同一配置文件即可。`pattern` 的每个字母对应一个唯一块，同一字母指向同一个模块对象；不同字母分别初始化。`local_kernel: 0` 关闭局部频率卷积。`dim/hidden_dim/freq_rank/channel_expansion` 控制容量。切换麦数后需重建输入层，不能直接严格加载不同麦数的模型权重。

## 六档 preset

下面是实际构建统计，条件为 **3 麦、128 内部频点、GRU、ABAB、local_kernel=3**，只统计可训练唯一参数，不含固定 ERB 常量。

| preset | dim / hidden | 频率秩 | 唯一参数 | FP16 递归状态 + 卷积缓存 / 每条流 |
|---|---:|---:|---:|---:|
| tiny | 24 / 24 | 16 | 23,866 | 39 KiB |
| small | 32 / 32 | 16 | 34,626 | 51 KiB |
| base | 48 / 48 | 24 | 68,706 | 75 KiB |
| medium | 64 / 64 | 32 | 114,050 | 99 KiB |
| large | 96 / 96 | 48 | 238,530 | 147 KiB |
| xlarge | 128 / 128 | 64 | 408,066 | 195 KiB |

默认 3×3 编码器下，2 麦比 3 麦少 `18*dim` 个参数。更换共享模式、卷积核或 LSTM 后参数会改变，以 `parameter_report()` 为准。表中包括 Encoder/Decoder 历史缓存，不包含模型权重、ERB 常量、临时 workspace、其他激活与 STFT 缓冲；FP32 状态翻倍，LSTM 相对同宽 GRU 的递归 h/c 状态翻倍（卷积缓存不变）。共享深度增加仍会增加计算量和递归状态内存。

| experiment | pattern | 唯一块数 | 有效深度 |
|---|---|---:|---:|
| single | A | 1 | 1 |
| shared | AAAA | 1 | 4 |
| alternating | ABAB | 2 | 4 |
| unshared | ABCD | 4 | 4 |

建议首批使用 small/base，固定宽度比较四种模式，再做固定参数预算的跨宽度比较。不同模式的结果需要各自训练，不能只在推理时增加层数就评价方案。

## Python 使用

```python
import torch
from shared_tf_enhancer import SharedTFEnhancer, load_config

cfg = load_config("shared_tf_enhancer/config.yaml")
model = SharedTFEnhancer(cfg)

# 外部 STFT 输出 spectrum: complex [B,M,257,T]。
# x = torch.stack((spectrum[:, :, 1:].real,
#                  spectrum[:, :, 1:].imag), dim=2)
x = torch.randn(2, cfg.num_mics, 2, 256, 10)
y, state = model(x)          # y: [2,2,256,10]
enhanced = torch.complex(y[:, 0], y[:, 1])  # [2,256,10]

# 单帧流式调用。一个新音频流用 None 重置；同一流必须回传 state。
model.eval()
state = None
frames = []
with torch.no_grad():
    for frame in x.unbind(-1):
        out, state = model.forward_frame(frame, state)
        frames.append(out)
stream_output = torch.stack(frames, dim=-1)
```

本包只实现谱域模型，不包含波形 STFT/iSTFT、数据集或完整训练器。上游沿用因果 framing 的 `n_fft=512, win=480, hop=160`；合成端需按产品约定补回 DC（例如置零），并处理窗、重叠相加与边界。不能直接把去 DC 的 256 点作为完整 rFFT 传入 iSTFT。

训练片段的调用：

```python
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
prediction, state = model(x)
target = torch.zeros_like(prediction)  # 示例占位；训练时换成真实目标谱
loss = (prediction - target).abs().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

实际训练应提供目标说话人的对齐干净参考，并选定损失与归一化策略；上面只展示反向接口。独立音频片段用 `state=None`。同一长流做截断 BPTT 时，在选定边界显式 `state = {k: v.detach() for k, v in state.items()}`；模型不会自动 detach，也不会隐藏缓存，避免意外截断梯度或串流污染。

建议 checkpoint 同时保存解析后的配置，避免 YAML 后续修改造成歧义：

```python
from dataclasses import asdict
from shared_tf_enhancer import ModelConfig
torch.save({"config": asdict(cfg), "model": model.state_dict()}, "model.pt")
ckpt = torch.load("model.pt", map_location="cpu", weights_only=True)
restored = SharedTFEnhancer(ModelConfig(**ckpt["config"]))
restored.load_state_dict(ckpt["model"])
```

## 时间递归与共享状态

`state` 为包含三个张量的字典：

- `recurrent`：`[depth, S, B, F_internal, hidden_dim]`，GRU 的 S=1，LSTM 的 S=2（h、c）。
- `encoder`：`[B, 2*M, F_internal, encoder_kernel_time-1]`，保存 ERB 后的历史输入。
- `decoder`：`[B, dim, F_internal, decoder_kernel_time-1]`，保存主干历史输出。

同一深度的递归状态跨音频帧传递，不同深度永远分开。AAAA 只有一份块权重、四套递归状态；模型只在 ModuleDict 注册一次共享块，不为每次调用复制权重。两个外围卷积各有一份历史缓存，不随主干深度复制。时间核为 1 时对应缓存最后一维为 0。

- `native`：调用 PyTorch 原生 GRU/LSTM，频点合并进 batch。
- `basic`：相同权重按 Linear、Sigmoid、Tanh、Mul、Add 展开，全部频点并行，只循环时间。GRU 使用与 PyTorch 相同的 reset-after 公式。
- 两种后端 state_dict 格式相同，已核对输出、最终状态及梯度；部署初版建议单帧 `forward_frame`，避免多帧 Python 时间循环展开过大。
- `Linear` 门投影可以在部署适配时映射为 1×1 Conv，但本包尚未提供 ONNX 导出或验证编译器映射。权重在 PyTorch 中共享不代表编译器一定物理去重。

## 已执行验证

环境：Python 3.12.7，PyTorch 2.14.1，PyYAML 6.0.3，CPU。13 项 unittest 全部通过：

1. 2/3 麦 × GRU/LSTM × native/basic × 四种 pattern 的分块、逐帧、整段一致性，共 32 组配置，包含非零初始状态。
2. native/basic 的输出、状态、输入梯度和权重梯度一致性。
3. 全共享与复制相同权重的非共享网络等价，且共享梯度等于各深度梯度之和。
4. 修改未来输入不影响过去输出。
5. 每个深度的状态单独影响输出，不能忽略或覆盖。
6. 六个 preset 的 2/3 麦实际构建、参数范围及前向输出。
7. 无局部卷积及直接映射输出路径、参考麦索引。
8. 配置覆盖、未知字段及错误输入的拒绝。
9. ERB 低频精确直通、高频常量保持、所有频点覆盖、梯度可达。
10. 带 ERB 的 GRU/LSTM 分块一致性、反向传播与零修正参考旁路。
11. 因果卷积逐帧结果与独立的整段左补零 conv2d 参考一致，覆盖时间核 1/2/3/5。
12. 分别故意清空 Encoder/Decoder 缓存会改变输出，确认缓存确实参与计算。
13. 不同频率/时间核配置的分块一致性、零长度缓存及非法配置拒绝。

这些是模型语义与数值验证，不是降噪质量、NPU 可运行性或实时功耗证明。
