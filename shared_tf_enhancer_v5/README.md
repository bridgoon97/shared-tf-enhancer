# V5 Memory：约104K参数，1 MB规划内存

本版按用户最新要求取消1 GFLOPs/s限制，以1,000,000字节总内存为规划上限，增加有效模型容量。默认只有一套推荐配置：**两路参考麦+VPU、D=H=32、两个独立块AB、频率MLP 128→160→128、ERB128**。不直接加载V4/V3 checkpoint。

## 选择理由

与V4相比，AA改为AB，给两层独立参数；频率隐层由16增加到160，从低秩压缩变为扩张MLP。保留逐频点32维GRU以控制常驻状态和门计算的峰值激活。增加独立块参数本身不增加执行深度；扩大频率MLP会增加计算。

这不是简单补零或存储闲置权重：新增参数直接参与频率建模。原来的频率和通道Mixer、时间LN/GRU、3×1频率卷积编解码器、ERB及参考谱残差均保留。两个块仍可复用适配的临时workspace/同形状指令，但权重不再相同，不能按共享权重减半计数。

`候选配置预算比较.json`保存12组已导出、数值核验和预算过的配置，使用与本版一致的估算规则。直接加宽GRU或增加多个独立块容易超预算；选择AB+频率160提供约100K容量，同时留一些额外额度。此搜索不是全空间最优性证明，不能预先断言效果最佳。

## 资源口径

- 可训练参数：**103,650**；BN折叠后参数为**102,242**。
- 常驻GRU状态：**16 KiB FP16**，两份独立状态。
- 单帧对齐算术量估计：约**1.224 GFLOPs/s**，100帧/秒；只记录，不限制。
- 规划总内存：**965,632字节，约0.966 MB**，包括384 KiB指令/task预留和128 KiB其他运行时预留。
- 距1,000,000字节还剩**34,368字节**，除此之外上述128 KiB本身也是预留额度。不要把所有余额都当作可再增加参数的空间。

完整分项以重新生成的 `artifacts/资源预算.json` 为准。浮点数据流按FP16、卷积通道16对齐、矩阵乘M/N/K均16对齐、常量增加32B后512B对齐；图活跃张量按拓扑存活分析，不依赖原地覆盖。状态/IO额外双缓冲也计入。

**总内存是规划值，不是供应商编译验收值。** 指令、task、内部scratch、权重格式以及前后处理可能与预留不同。用户的1 MB目标仍需用实际NPU工具核验。没有通过缩小这些预留额度来凑100K参数。规划依赖固定单帧图，不能拿T=100整秒图替代。

## 训练接口与部署接口

```python
from dataclasses import asdict
import torch
from shared_tf_enhancer_v5 import SharedTFEnhancerV5, load_config

cfg = load_config("shared_tf_enhancer_v5/config.yaml")
model = SharedTFEnhancerV5(cfg).cuda().train()
# 用户现有输入：spec_ri=[B,2,257,T,2]，最后一维real/imag。
prediction, states = model.forward_spec_ri(spec_ri)
# 输出=[B,2,256,T]；DC由消费方补零。沿用原有损失/优化器。
loss = criterion(prediction, target_ri)
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
optimizer.step()
torch.save({"config": asdict(cfg), "model": model.state_dict()}, "v5.pt")
```

示例中的输入、目标、损失和优化器由训练工程提供。核心接口也接受`model(x,states)`，x为`[B,M,2,256,T]`。独立片段用None初始化状态；同一长流传递tuple，截断BPTT时逐个detach。BN训练态使用片段统计，流式评估必须eval固定统计。部署适配器只接受eval且已折叠BN的模型；训练用原生GRU整段路径。

单帧ONNX接口：

```text
spec_frame [1,4,256,1]：re0,im0,re1,im1
h0、h1    各[1,32,128,1]
enh_frame [1,2,256,1]
h0_next、h1_next 各[1,32,128,1]
```

每10ms运行一次并回传状态；新流清零。使用16kHz、512FFT、hop160、因果framing，低频64点直通，高频192点压64个ERB频带。编解码器仅使用频率3×1卷积，没有时间卷积缓存。参考麦谱旁路不压缩，预测修正量先ERB近似重建再相加。

## 运行和预审

在包目录的上一级运行：

```bash
python -m pip install -r shared_tf_enhancer_v5/requirements.txt
python -m shared_tf_enhancer_v5.export_onnx
python -m shared_tf_enhancer_v5.resource_audit
python -m unittest shared_tf_enhancer_v5.test_model shared_tf_enhancer_v5.test_budget -v

# 训练后重新导出并核算；禁止用随机图替代训练权重。
python -m shared_tf_enhancer_v5.export_onnx --checkpoint v5.pt --out trained_v5
python -m shared_tf_enhancer_v5.resource_audit --onnx trained_v5/stage2_v5_frame.onnx
```

包内ONNX是随机初始化的资源预审样例，不能用于降噪。固定B=1/T=1，无GRU/Loop/Scan运行算子；GRU由常量1×1卷积与门函数展开。仍有LN、sigmoid/tanh和布局转换，不保证所有算子高效，也不保证编译器原生接受浮点ONNX而无需量化。预算是FP16存储口径，实际cube需要供应商工具量化成对称INT8权重及支持的激活格式。

建议先用同一芯片资源工具评估包内静态图，再投入一次训练：唯一硬资源门槛是**实际同时驻留总内存小于1,000,000字节**；FLOPs只记录。计算限制取消不代表10ms实时性已通过，时延和功耗仍需实机测量。训练后需重新核验数值、权重和状态存储。

已通过7项CPU机制/预算测试及ONNX Runtime连续7帧状态反馈对比，最大绝对误差约4.77e-7。测试环境为Python 3.12.7、PyTorch 2.14.1、ONNX 1.23.2、ONNX Runtime 1.31.1。未进行语音训练和实际芯片编译，不能保证效果优于旧版。
