# V3 单次训练推荐版：效果与芯片开销折中

唯一推荐配置：`balanced + alternating`，3 麦（可改 2 麦）、D=H=64、频率秩 32、ABAB、GRU、残差缩放 0.5。本包独立于旧版，不直接加载 V2 权重。没有预训练模型，也没有验证降噪质量或 NPU 时延。

实际构建统计：3 麦训练模型 **129,538 个唯一可训练参数**，四层递归状态与两个卷积缓存合计 **99 KiB（FP16、每条流）**；不含 workspace、模型权重与固定 ERB 矩阵。2 麦时参数为 128,386。BN 折叠会去除独立 BN 仿射参数；ERB 矩阵不计入上述可训练参数。

## 这次为什么选它

保留全频 Mixer、四次有效深度和时间 GRU，避免只训练一次却同时削弱全频空间建模与长期记忆。删除频率/通道分支的 LayerNorm，改为紧跟卷积的 BN；时间分支仍保留一个 LayerNorm。默认每帧执行 4 次 LN，而非 V2 的 12 次。局部 DWConv 改为普通瓶颈卷积，消除 group/depthwise。

中间结构如下，图中每个 BN 都由同一个字母的所有调用位置共用：

```text
输入 B,M,2,256,T
 → ERB 256→128（低 64 bins 直通）
 → 因果 Conv2d Encoder：2M→64，3×3
 → A → B → A → B
 → 因果 Conv2d Decoder：64→2，3×3
 → ERB 近似重建 128→256
 → 加未经压缩的参考麦谱 → 输出 B,2,256,T

每个块：
  局部频率支路：
    1×1 Conv 64→32 → BN → ReLU
    普通频率 Conv 32→32，3×1 → BN → ReLU
    1×1 Conv 32→64 → BN → 与支路输入相加
  全频支路：转换到频率作为 C 的布局
    1×1 Conv 128→32 → BN → ReLU
    1×1 Conv 32→128 → BN → 转回布局 → 缩放 0.5 → 外部残差相加
  通道支路：
    1×1 Conv 64→128 → BN → ReLU
    1×1 Conv 128→64 → BN → 缩放 0.5 → 残差相加
  时间支路：
    LN → 单向 GRU 64→64 → Linear 64→64 → 缩放 0.5 → 残差相加
```

频率轴没有递归。内部 Conv 的输入输出通道均为 16 的倍数；窄 Encoder/Decoder、时间 LN、GRU sigmoid/tanh、频率轴布局转换仍保留。普通瓶颈卷积增加 MAC，是否更快必须在实际芯片测量，不能按参数量或算子名称保证加速。

## 开始训练

在本文件夹上一级运行：

```bash
python -m pip install -r shared_tf_enhancer_v3/requirements.txt
python shared_tf_enhancer_v3/model.py
python -m unittest shared_tf_enhancer_v3.test_model -v
```

只改 `config.yaml`。默认使用 `native` GRU 加速 GPU 训练；切换 `basic` 可使用相同 state_dict 的显式门公式实现。不要因为激活昂贵直接将 GRU 门换成 ReLU。本版只提供模型与验证，不捆绑数据生成器或完整训练器。

```python
from dataclasses import asdict
import torch
from shared_tf_enhancer_v3 import SharedTFEnhancer, ModelConfig, load_config

cfg = load_config("shared_tf_enhancer_v3/config.yaml")
model = SharedTFEnhancer(cfg).cuda().train()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
# spectrum 为外部因果 STFT 产生的 complex [B,M,257,T]。
# x = torch.stack((spectrum[:,:,1:].real, spectrum[:,:,1:].imag), dim=2)
# target_ri 为对齐的目标说话人参考谱 [B,2,256,T]。
prediction, state = model(x, state=None)
loss = criterion(prediction, target_ri)  # 使用已有增强任务损失
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
optimizer.step()
torch.save({"config": asdict(cfg), "model": model.state_dict()}, "v3.pt")
```

输入归一化对所有麦使用相同增益，保留相对幅度和相位；数据中的目标说话人定义、麦通道顺序及 reference_mic 必须固定。先沿用已有有效数据与损失，避免同时改模型、数据和目标。16 kHz、n_fft=512、win=480、hop=160；本包不处理 STFT/iSTFT 与 DC 恢复。

## BN 与流式训练规则

- 训练片段内 BN 使用批次及空间/时间统计，训练态不保证逐帧与整段相等。真实流式评估必须 `model.eval()`，使用固定 running statistics。
- 同一块 A 的 BN 参数和 running statistics 也共享，B 同理，不做不同深度独立 BN。共享统计是否影响实际效果需要验证集判断。
- 独立片段传 `state=None`。同一流分块训练时携带 state；截断 BPTT 边界用 `{k: v.detach() for k,v in state.items()}`。
- 可在训练后期、统计已稳定时冻结 BN running statistics，继续微调并评估；每次调用 `model.train()` 后需再次将 BN 设成 eval。该做法仍属于同一版本的训练阶段，不是另一套模型。
- 不要用默认初始化的 BN 统计直接报告增强质量。

state 字典包括：`recurrent=[depth,S,B,128,H]`、`encoder=[B,2M,128,2]`、`decoder=[B,D,128,2]`。GRU 的 S=1，LSTM 的 S=2。逐帧调用 `model.forward_frame(x_frame,state)`；完整 state 原样回传，重置音频流时传 None。

## 训练完成后折叠 BN

```python
from shared_tf_enhancer_v3.fold_bn import fold_batch_norm
ckpt = torch.load("v3.pt", map_location="cpu", weights_only=True)
model = SharedTFEnhancer(ModelConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
folded = fold_batch_norm(model)
```

折叠函数返回副本，不修改原训练模型；A、B 各自只折叠一次，保留跨深度共享。频率支路 BN 使用频率作为通道轴，因此可折入相应频率 Conv，而不是不可直接折叠的跨轴通道归一化。

若保存 folded.state_dict，重载时先构建模型、eval、调用 fold_batch_norm 创建相同结构，再加载。训练 checkpoint 仍应保留未折叠权重和统计。

**BN 折叠不等于 INT8 量化。** 建议在这一次训练的后期接入芯片对应的 QAT，使用对称 s8 权重，单独验证 GRU 状态精度和残差尺度；本包没有供应商量化实现。多深度激活尺度与权重打包仍可能影响物理复用，需检查编译产物。

本包也不是可直接交给 NPU 的最终静态图：仍需导出适配去掉 stack/unbind 等中间表示、核对 BN 折叠、固定单帧 shape、将缓存管理映射到运行时。不要将一次浮点训练完成等同于芯片部署完成。

## 验证范围

测试覆盖流式推理一致性、因果性、共享梯度累加、native/basic 输出及梯度一致性、ERB、卷积缓存、自定义卷积核，另增加真实 train 模式优化器步骤与具有更新统计的 BN 折叠一致性。仅验证数值与机制，不能证明降噪效果。

已在 Python 3.12.7 / PyTorch 2.14.1 / PyYAML 6.0.3 的 CPU 环境执行：**14 项测试全部通过**。其中训练态测试检查梯度有限且优化器实际改变权重；折叠测试比较更新过 running statistics 的模型与折叠模型，并验证分块输出。所有依赖流式等价的测试均使用 eval 模式。
