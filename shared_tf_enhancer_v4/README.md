# Stage2 T-F Enhancer V4：1 MB / 1 GFLOPs/s 预算版本

## 本次交付与验收边界

基于 V3 用户实测 6.254 GFLOPs/s，本版重新压缩有效计算规模，不只压参数。默认输入为 **参考麦 + VPU**，不是假设 VPU 与气导麦具有相同物理特性的阵列模型。

本包包含模型、统一 YAML、训练布局适配、固定单帧 ONNX 导出、随机权重 ONNX 样例、数值验证与可重跑资源预算器。**样例 ONNX 没有降噪能力，只供结构/资源预审；训练后须重新导出。** 本轮没有执行语音训练或供应商 NPU 编译。

| 项目 | V3 用户报告 | V4 默认配置 |
|---|---:|---:|
| 特征 / GRU 隐藏维度 | 64 / 64 | 32 / 32 |
| 执行模式 | ABAB，深度 4 | AA，深度 2 |
| 唯一块数 | 2 | 1 |
| 通道 MLP | 64→128→64 | 32→32→32 |
| 频率 Mixer | 秩 32 | 秩 16，仍然全频交互 |
| 块内局部卷积 | 有普通瓶颈卷积 | 删除，频率局部信息由外围卷积提取 |
| Encoder / Decoder | 频率×时间 3×3 | 3×1，只有频率邻域 |
| 可训练唯一参数 | 128,386 | **14,834** |
| BN 折叠后参数 | — | **14,418** |
| FP16 常驻状态 | 98 KiB | **16 KiB**，不含 IO/工作区 |

V4 的小参数量来自缩窄与减少深度，而不是把原有计算隐藏在共享参数后。效果可能下降，不能承诺维持 V3 水平；保留时间 GRU、时间 LN、全频 Mixer 和参考谱旁路，是这次压缩中的质量取舍。现有已训练 V3 可以作为冻结教师用于同一次 V4 训练的蒸馏，但蒸馏集成需接入用户训练工程，本包未实现。

## 结构与接口

```text
两路实虚谱，256 bins（512 FFT 丢 DC）
 → 固定 ERB 256→128：低频 64 保留，高频 192→64
 → Conv2d 4→32，频率核3、时间核1
 → 共享块 A（状态 h0）
 → 同一共享块 A（状态 h1）
 → Conv2d 32→2，频率核3、时间核1
 → ERB 近似重建128→256
 → 加原始参考麦谱

共享块：
  频率 Conv/MLP 128→16→ReLU→128，含可折叠 BN → 缩放0.5残差
  通道 Conv 32→32→ReLU→32，含可折叠 BN → 缩放0.5残差
  时间 LN → GRU 32→32 → 1×1投影32→32 → 缩放0.5残差
```

主干频率轴不使用 RNN。时间 GRU 保留长时记忆，外围卷积无时间缓存。每个有效深度独立保存 h，不共享状态。BN 参数和统计跟随块共享；推理前折叠为一份固定权重，不为不同深度生成不同 BN 权重。

### 训练接口

```python
from dataclasses import asdict
import torch
from shared_tf_enhancer_v4 import SharedTFEnhancerV4, load_config

cfg = load_config("shared_tf_enhancer_v4/config.yaml")
model = SharedTFEnhancerV4(cfg).cuda().train()

# 适配当前报告中的输入：spec_ri=[B,2,257,T,2]。
# ch0=参考麦，ch1=VPU，最后一维依次 real/imag。
prediction, states = model.forward_spec_ri(spec_ri)
# prediction=[B,2,256,T]，实虚维在第1维；DC由消费方补零。

# 或使用核心接口：x=[B,M,2,256,T]。
# prediction, states = model(x, states=None)
loss = criterion(prediction, target_ri)  # 沿用已验证损失和对齐目标
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
optimizer.step()
torch.save({"config": asdict(cfg), "model": model.state_dict()}, "v4.pt")
```

`criterion/optimizer/spec_ri/target_ri` 由现有训练工程提供。V3 checkpoint 形状不兼容，不可直接严格加载。独立音频片段传 None；同一长流携带状态 tuple，截断 BPTT 时执行 `states=tuple(h.detach() for h in states)`。

训练 BN 使用片段统计；流式一致性只在 eval 固定统计模式验收。不要在推理验证中调用 train。部署适配器仅接受 eval 且已折叠 BN 的模型，供推理/导出使用；训练使用原生 GRU 整段路径。本环境发现未折叠 BN 的逐帧 eval 反向与整段反向不一致，已限制部署适配器只接受折叠模型，并验证其输入及未改变参数的梯度一致；不以逐帧未折叠 eval 模式做训练。

### 单帧部署接口

```text
输入 spec_frame：[1,4,256,1]，通道 re0/im0/re1/im1
输入 h0：[1,32,128,1]
输入 h1：[1,32,128,1]
输出 enh_frame：[1,2,256,1]
输出 h0_next、h1_next：各 [1,32,128,1]
```

宿主每 10 ms 调用一次，回传两份状态；新流清零。STFT 前端沿用 16 kHz、n_fft=512、win=480、hop=160、因果 framing。转换当前训练布局到单帧输入的示例：`spec_ri[:,:,1:,:,:].permute(0,1,4,2,3).reshape(1,4,256,1)`，仅用于 T=1，且应在宿主准备输入时完成。无额外前视。

部署图固定 B=1、T=1，GRU 展开为两组常量 1×1卷积和门运算；C 方向切分为32对齐。状态独立输入输出，不使用 stack/unstack，不使用 GRU/Loop/Scan。仍存在 LN、sigmoid/tanh、Transpose、Reshape、Slice、Concat，不能声称所有算子均为硬件最优。ERB 在单帧图中合并实虚/输入通道作为矩阵行，避免为每个通道单独执行对齐填充的窄 matmul；与训练 ERB 等价。

## 资源预算：同帧率、明确内存构成

计算预算基于实际导出的单帧 ONNX，100 帧/秒，每次 MAC=2 FLOPs：

| 分项 | GFLOPs/s |
|---|---:|
| 普通 Conv，Cin/Cout按16对齐 | 0.6029312 |
| ERB MatMul，M/N/K均按16对齐 | 0.0786432 |
| Add/Mul等与归约估计 | 0.0124416 |
| 两次 LayerNorm，按每元素10操作估计 | 0.0081920 |
| sigmoid/tanh，按每元素20操作估计 | 0.0491520 |
| **合计** | **0.7513600** |

其中卷积/矩阵乘是图形状计算的对齐算术量；LN/非线性是显式估计，不是编译器实际指令数。FLOPs 不包括数据搬运，不能据此证明10ms内完成。图中重排/形状操作的输出字节累计约212,992 B/帧，也不等同于实测带宽。供应商统计方式可能不同，应对同一单帧图复核。

内存采用 FP16 流通，而非假设全 INT8；浮点常量按两字节、非浮点常量按自身字节数，每常量增加32B后512B对齐。四维激活按C对齐16、分配对齐512B。对图做拓扑存活分析，不假设原地覆盖或转置零拷贝。

| 分项 | 字节 | 说明 |
|---|---:|---|
| initializer/常量存储 | 104,448 | 仅按同一initializer及别名共享；不依赖不同常量恰好数值相同 |
| 活跃张量峰值 | 106,496 | 含在对应时刻活跃的IO/状态，不是纯额外workspace |
| 额外IO/状态双缓冲预留 | 49,152 | 与部分活跃张量重复计入，作为保守额度 |
| 指令+task预留 | 393,216 | **384 KiB额度，尚未实测** |
| 其他运行时预留 | 131,072 | **128 KiB额度，尚未实测**；需覆盖所需前后处理/内部暂存等 |
| **规划总计** | **784,384** | **0.784 MB（十进制）** |
| 距1,000,000B余额 | 215,616 | 可覆盖预算器未建模开销，不能当成已验证余量 |

**这不是“已证明总内存小于1MB”。** 供应商实际的算子临时存储、打包权重、L0/L1/UB使用、指令与task、调度器、前后处理占用均可能不同。包内预算器没有供应商实现。必须以最终产物的同时驻留分配复核，也要防止把已包含在 EXEOM/MEM 的项重复相加。固定矩阵 ERB 已包含在常量存储中，状态输入输出已包含在活跃/双缓冲额度中。

本方案依赖单帧运行，不满足“整秒 T=100 图也要小于1MB”的条件。训练可以任意 T；芯片端不能将动态整段图作为本版部署接口。将1秒音频分成100次单帧，不会减少每秒算术量；减少计算量来自宽度、深度和模块收缩。

## 重跑、导出与最小验收

在本包上一级执行：

```bash
python -m pip install -r shared_tf_enhancer_v4/requirements.txt
python -m shared_tf_enhancer_v4.export_onnx
python -m shared_tf_enhancer_v4.resource_audit
python -m unittest shared_tf_enhancer_v4.test_model shared_tf_enhancer_v4.test_budget -v

# 训练完成后重新导出；必须包含本包示例的 config/model 字段。
python -m shared_tf_enhancer_v4.export_onnx --checkpoint v4.pt --out trained_v4
python -m shared_tf_enhancer_v4.resource_audit --onnx trained_v4/stage2_v4_frame.onnx
```

修改 YAML 后必须重新导出再核算；预算器会在计算或规划内存超限时退出非零。不要用缩小训练 T 或忽略状态的方法让报告通过。

建议把包内随机 ONNX **先交同一资源工具预审，再投入训练**，门槛预先固定为：

1. T=1静态图，所有状态显式且被计入；100帧/秒的总FLOPs低于1,000,000,000。
2. 按实际共享/打包/指令/task/workspace/状态/IO同时驻留方式，总占用低于1,000,000字节。
3. 单帧最坏时延有10ms帧移内的余量，额外计算STFT与宿主状态管理开销。
4. 训练后重导出，重新检查数值、对齐权重及共享是否保留；FP16预算不能替代目标芯片的INT8量化和精度验收。

未通过以上硬件预审时，不要把资源估算视为已验收。本机没有用户的 `onnx_estimate_dynamic.py`，也没有芯片编译器，因此供应商口径验收尚待完成。

## 已执行验证

- CPU 训练反向和优化器确实更新参数；具有更新统计的BN折叠输出/状态一致。
- 2/3路、AA/ABAB配置的分块一致性，未来输入不影响过去输出；用户布局适配一致。
- 原生训练GRU与折叠单帧门展开的输入梯度及未改变参数梯度一致。
- AA共享梯度等于复制权重AB的两块梯度之和，各深度状态单独影响输出。
- ERB低64点精确保留、零修正返回原参考谱。
- ONNX Runtime 7帧连续状态反馈，与PyTorch整段前向最大绝对误差约5.36e-7（随机初始化）。
- 预算器使用独立小Conv图核对乘加量，并验证超限会被拒绝；交付图算术量另用手算式复核。

仅结构、数值和预算验证；没有训练效果与真机功耗结论。
