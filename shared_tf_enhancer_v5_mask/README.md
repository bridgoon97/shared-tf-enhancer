# V5 混合掩码：U2 修订版

基于 V4 小型资源版，保持 AA 权重共享、全频 Mixer 和时间 GRU。不是此前约104K参数的另一版 V5。此次按最新规格恢复 1 GFLOPs/s 和 1,000,000 B 两个预算门槛。

默认 **B24、F152**；B16 作为基线。唯一训练配置为 `config.yaml`，可修改通道数、维度、共享模式和掩码范围。切换 B16 时同时设 `high_bands: 16`、`num_freqs: 144`。`compare_bands.py` 自动从同一配置派生两档并分别导出、审计。

## 两档实际运行预算器的结果

| 项目 | B16 基线 | B24 默认 |
|---|---:|---:|
| 总频点 | 144 | 152 |
| 可训练参数 | 15,491 | 15,771 |
| FLOPs/s，100帧/秒 | 770,966,400 | 829,403,200 |
| 规划总内存，B | 780,288 | 792,576 |
| 距1,000,000 B余量 | 219,712 | 207,424 |
| 两份GRU状态，FP16字节 | 18,432 | 19,456 |

B24 留有约17.1%的计算余量和20.7%的规划内存余量，因此设为默认。F152 在频率 Mixer 通道轴按160对齐，已计入，不能只按152/144线性外推。参数仍约16K，因为本次保持指定的 V4 主干，没有引入旧的大参数版本。

这些数字来自交付单帧 ONNX 与 `resource_audit.py`，**不是芯片编译器或真机测得的峰值内存/周期**。预算包含固定指令/task预留393,216 B、其他运行时预留131,072 B，未削减。按FP16张量、16通道对齐、512B分配和MAC=2 FLOPs估算，Sigmoid/Tanh/Reciprocal各按每元素20操作。状态、ERB常量、活跃张量和额外IO缓冲均计入。实际指令、scratch、量化打包及布局转换仍须供应商编译复核。ONNX是随机初始化的资源样例，不能用于试听效果。

## ERB与输出

16kHz、512FFT、hop160，丢弃DC。bins1..128对应31.25..4000Hz，逐点直通；bins129..256对应4031.25..8000Hz，压缩为B个三角ERB带。高频synthesis非负、每行和为1。带数选择以用户提供的相关增益包络实验为依据，不以临界带宽“正好匹配”为依据；本包没有复现用户的数据实验。

低频两个输出通道分别控制幅度和相位，默认floor=0.05、U=2.0：

$$g=f+(U-f)\operatorname{sigmoid}(u),\qquad t=2\operatorname{sigmoid}(v)-1$$

$$a=\frac{1-t^2}{1+t^2},\quad b=\frac{2t}{1+t^2},\quad M=g[(a^2-b^2)+j(2ab)]$$

相位等价于四倍atan(t)，覆盖完整圆周，饱和端点到达负实轴。实现没有调用atan、sin、cos或sqrt，分母始终在[1,2]。比径向归一化更容易避免零方向奇点，且幅度不受非负半径的sigmoid下限限制。本实现不是DCCRN-E原版复刻；有理式仍含倒数及乘加，不能称为免费。

高频按其余规格不变，保留实增益上界1.0，单独配置为 `high_mask_ceiling`；低频为 `low_mask_ceiling: 2.0`。先在ERB域计算增益，再用synthesis展开：

$$m=f+(U_h-f)\operatorname{sigmoid}(c),\quad g_h=S m,\quad Y_h=X_{ref,h}\odot g_h$$

采用此顺序是为了增益语义和损失探针清晰，不是因为另一顺序会越界。三角重建得到相邻带的凸组合，并非硬分带逐点常数。低频复乘、高频实乘都直接作用于参考谱，输出没有加性残差。主干内部仍保留0.5残差缩放。

扩大低频上界允许恢复相消导致的局部幅度缺失；不构成额外抑制能力，但也不保证训练时不会放大噪声。floor=0.05允许最多约26.02dB的掩码幅度衰减，**不保证whisper的0.178预算线**。损失侧约束仍由训练工程负责。参考谱严格为零的位置，纯乘性输出仍无法合成缺失能量。

两个头分别按自身上界初始化偏置，初始增益均接近0.95、相位接近0；不会因低频U改为2而把初始增益翻倍。小非零头权重保留首步主干梯度。

## 训练与导出接口

```python
from dataclasses import asdict
import torch
from shared_tf_enhancer_v5_mask import SharedTFEnhancerV5Mask, load_config
cfg = load_config()
model = SharedTFEnhancerV5Mask(cfg)
# spec_ri: [B,M,257,T,2]，最后一维是实虚部
pred, states, mask = model.forward_spec_ri(spec_ri, return_mask=True)
# pred和mask均为[B,2,256,T]；默认不返回mask
# 接入现有loss/optimizer；保存时保留完整配置
checkpoint = {"config": asdict(cfg), "model": model.state_dict()}
torch.save(checkpoint, "v5_mask.pt")
```

核心forward也接受 `[B,M,2,256,T]`。默认M=2，支持3路但需重新审计。独立片段不传状态；连续流传回tuple，截断BPTT时detach。AA两次调用共享参数，各自维护独立状态。训练使用原生GRU；部署要求eval并折叠BN，展开单帧GRU门。

默认静态接口：输入 `spec_frame=[1,4,256,1]`，通道re0/im0/re1/im1；h0、h1各 `[1,32,152,1]`；输出增强谱 `[1,2,256,1]` 及两份下一帧状态。B16状态频率轴改为144。无动态shape、Loop、Scan、GRU、LSTM算子；仍包含LN、Sigmoid、Tanh、倒数和布局操作，需芯片后端支持和量化。

ERB频点及头语义改变，不能直接严格加载V4或上一版完整checkpoint。掩码可直接进入损失；iSTFT/STFT往返后的谱受一致性投影影响，重新测得的G不必严格等于网络mask。

## 复核命令

在包的父目录运行：

```bash
python -m pip install -r shared_tf_enhancer_v5_mask/requirements.txt
python -m shared_tf_enhancer_v5_mask.compare_bands
python -m shared_tf_enhancer_v5_mask.test_mask
python -m unittest shared_tf_enhancer_v5_mask.test_model shared_tf_enhancer_v5_mask.test_mask shared_tf_enhancer_v5_mask.test_budget -v
# 训练后导出必须重做资源审计
python -m shared_tf_enhancer_v5_mask.export_onnx --checkpoint v5_mask.pt --out trained_mask
python -m shared_tf_enhancer_v5_mask.resource_audit --onnx trained_mask/stage2_v5_mask_frame.onnx
```

`artifacts/` 为默认B24 ONNX及报告，`artifacts/b16/` 为基线；`两档对比.json` 保存两档完整配置及预算。导出逐档对比7帧连续非零状态的ORT输出与PyTorch整段原生GRU。预算器拒绝未知算子，超任一预算返回失败。

测试覆盖训练反向、共享、独立状态、因果性、折叠、流式/整段一致性、ERB直通边界、完整幅相范围、极端logit、乘性输出无加性旁路、高频15dB衰减、两档初始0.95增益及低频1.5倍实际输出。预算测试独立手算两档对齐卷积并用小图验证倒数计数和超预算拒绝。

`表达力机制验证.json` 用固定种子的独立随机相位复现加性子空间与乘性缩放的区别，仅是机制测试，不能代表真实语音质量，也不复述为用户数据上的oracle。测试原始记录见 `测试记录.txt`。未进行训练或NPU量化验收；开训前仍需原供应商工具确认实际总内存门槛。
