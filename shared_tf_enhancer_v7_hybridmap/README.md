# V7：低频复谱mapping与高频mask

## 改动范围

本包独立于V6。V6文件保持原样。

- 主干保留四个独立块ABCD。
- 特征宽度为32。GRU hidden为32。
- 频率MLP宽度为160。通道MLP宽度为192。
- 低128点直接预测目标谱实部和虚部。
- 高128点仍由32带实增益乘参考谱。
- 单一状态接口保持不变。

低128点对应FFT bins 1–128，末点为4 kHz。
本包不包含4–8 kHz的全分辨率mapping解码器。
高频不能从零参考谱重建非零输出。

低频mapping头的bias设为0。
高频mask头的bias保留0.3。
两个头均用标准差1e-3的随机权重初始化。
本包不将增益0.3解释成目标谱幅度。

## 输入与输出

输入为 `[B,M,2,256,T]`。
第二个轴按参考通道、VPU排列，默认M=2。
实虚轴按实部、虚部排列。
输入丢DC，保留Nyquist。

输出为 `[B,2,256,T]`。
输出全部是增强谱，不是mask。
模型预测原尺度复谱，不预测压缩复谱。
目标须与参考通道使用同一幅度单位。
VPU标定须沿用mask基线的输入契约。

`forward_spec_ri` 接受 `[B,M,257,T,2]`。
该适配器丢DC后调用同一模型。

默认 `forward` 返回 `(spectrum, state_next)`。
`return_aux=True` 时追加诊断字典。
字典包含 `low_spectrum` 与 `high_gain`。
两个字段单位不同，不能合称为mask。
原V6的 `return_mask` 接口不再接受。

## 首版训练损失

建议先用压缩复谱MSE与压缩幅度MSE。
首轮不叠加旧的增益预算损失。

$$
\mathcal L=0.3\mathcal L_{\mathrm{complex}}+0.7\mathcal L_{\mathrm{mag}},\qquad p=0.3.
$$

复谱项约束幅度与相位。
幅度项约束谐波能量。
权重是实验起点，不是本项目的已验证最优值。

实现使用平滑压缩。
设归一化复谱为Z，功率保护量为ε。

$$
C_p(Z)=Z(|Z|^2+\varepsilon)^{(p-1)/2}.
$$

该变换在Z为零时仍提供有限的复谱导数。

$$
A_p(Z)=(|Z|^2+\varepsilon)^{p/2}-\varepsilon^{p/2}.
$$

幅度变换将零谱映射为零。
ε只保护训练损失，不给模型输出增加floor。
默认ε为1e-8。
复谱误差先将实部与虚部平方误差相加。
两项均按有效频点和帧取均值。
再按样本取均值。

### 尺度与静音

预测与目标共用同一个归一化尺度。
两者不能各自归一化，否则会丢失幅度约束。
默认尺度来自有效目标谱的复数RMS。
默认尺度下限为0.1，单位与输入谱一致。

0.1不是跨数据集通用常数。
如果FFT归一化或幅度单位变化，就重设尺度下限。
先记录训练集目标谱RMS分布。
再检查耳语是否长期触发尺度下限。
噪声样本的零目标使用尺度下限。

如果训练器已计算目标活跃语音谱RMS，
就将该值作为 `normalization_scale=[B]` 传入。
该尺度须与目标谱具有相同单位。
不能直接传波形RMS而忽略FFT尺度。

### 为什么首轮不单用SI-SDR

SI-SDR不约束整体幅度。
静音目标也需要单独分支。
本损失直接监督最终目标谱。
补全后的谱幅度与相位都有训练信号。

如果首轮谱损失得到清晰但欠自然的输出，
再用同一合成链增加波形L1或多分辨率幅度损失。
增加前固定对照，不同时改变主干。

## 高噪谐波强化损失（2026-11-19 新增）

为解决高噪场景下0–4 kHz谐波模糊与4–8 kHz实掩码过抑制，
本包保留原 `MappingSpectralLoss` 作为对照基线，
并新增两阶段可选训练损失。
两阶段均不改动模型结构、参数量、状态与ONNX部署图。

### 阶段 1：`HarmonicHybridLoss`（确定性谱与压噪一致损失）

实现在 `losses.py`，接口与 `MappingSpectralLoss` 完全一致，可直接传入 `train_step`。

- **分频段压缩复谱**：复模长相位旋转不变。0–1.5 kHz权重 `0.35`，1.5–4 kHz权重 `0.08`，4–8 kHz实掩码段默认 `0.0`。
- **压缩幅度与线性幅度**：压缩幅度采用平滑L1（`power_epsilon=1e-3`，`charbonnier_eps=2e-3`）。300–3500 Hz加权 `1.5` 倍，4–8 kHz加权 `1.3` 倍，防止高频清辅音权重稀释。新增线性幅度项（`lin_mag_weight=0.1`）。
- **防纯噪梯度劫持与高频护辅音**：纯噪零目标支持独立尺度 `pure_noise_scale`，消除极干净静音的千倍梯度劫持。真静音帧（`-45 dB`）过估加权 `1.4`，`>=2 kHz` 活跃语音欠估加权 `1.35`，`<2 kHz` 保持对称（`1.0`）。
- **真静音帧Top-K聚焦**：仅在真静音/纯噪帧取前 `3%` 最大漏噪加权（`leak_topk_weight=0.12`）。采用有界渐近线性惩罚（`leak_cap=1.0`），防止极端批次梯度尖峰。
- **一阶时频差分（$\Delta_f + \Delta_t$）**：权重 `0.1`，对齐干净目标差分。抑制点状跳变，收紧谐波峰谷与语音起止边界。
- **0–4 kHz相位导数（GD + IF）**：仅在分频段活跃点算单位复向量差分。按有效语音样本数归一化，抗 `2π` 包裹且无奇点。
- **多分辨率STFT与SC**：通过 `spec_to_waveform` 重合成波形。在 `{256, 512, 1024, 2048}` 四组窗长计算压缩幅度（`0.6`）与线性 Spectral Convergence（`0.15`）。

```python
from shared_tf_enhancer_v7_hybridmap.losses import HarmonicHybridLoss, HarmonicHybridLossConfig
from shared_tf_enhancer_v7_hybridmap.training import train_step

criterion = HarmonicHybridLoss(HarmonicHybridLossConfig(center=False))
stats = train_step(model, optimizer, criterion, inputs, target)
```
上面代码直接替换 `MappingSpectralLoss`，沿用相同数据与裁长契约。

### 阶段 2：`HarmonicGANLoss`（训练期判别器微调）

实现在 `discriminators.py`，配套单步函数为 `training.py` 中的 `train_step_gan`。

- 包含多周期波形判别器（MPD，周期 `2, 3, 5, 7, 11`）与多分辨率谱判别器（MRD，窗长 `512, 1024, 2048`）。
- 支持 Hinge（默认）与 LSGAN 对抗损失加特征匹配损失（默认 `adv_weight=0.05`，`fm_weight=2.0`）。
- **两级防拟声门控**：
  1. 句子级门控：目标波形 RMS 低于 `silence_rms_threshold` 的纯噪声或静音样本跳过对抗与特征匹配更新。
  2. 帧级对抗门控（`frame_level_adv_gating=True`）：对对抗分支施加采样级包络与内缩 `2` 帧的 logit 门控。该门控阻断大感受野梯度倒灌进停顿区与语音边缘。特征匹配（`l_fm`）保留全段计算，对齐干净静音特征。
- 建议先用阶段 1 训到收敛并压净漏噪，再载入权重切入阶段 2 微调。

```python
from shared_tf_enhancer_v7_hybridmap.discriminators import HarmonicGANLoss, HarmonicGANConfig
from shared_tf_enhancer_v7_hybridmap.training import train_step_gan

gan_loss = HarmonicGANLoss(HarmonicGANConfig(center=False)).to(device)
opt_d = torch.optim.AdamW(gan_loss.parameters(), lr=2e-4, betas=(0.5, 0.99))
stats = train_step_gan(model, optimizer, criterion, gan_loss, opt_d, inputs, target)
```
上面代码在单步内先更新判别器再更新生成器，全静音批次自动跳过判别器更新。

### 文献依据

[Braun与Tashev的损失研究](https://www.microsoft.com/en-us/research/uploads/prod/2020/10/Braun-Tashev2020_Chapter_DataAugmentationAndLossNormali.pdf)
采用0.3幅度压缩及复谱/幅度混合损失。
文献也讨论了目标语音电平归一化。
本包的平滑公式与RMS回退是工程选择。
本包不声称逐行复现文献。

[TF-GridNet原论文](https://zqwang7.github.io/publications/TASLP2023_TF-GridNet.pdf)
给出复谱mapping与mask对照。
原论文也讨论波形加幅度损失。
本包首轮不用多说话人混合约束。

## 接入训练脚本

```python
import torch
from shared_tf_enhancer_v7_hybridmap.model import (
    SharedTFEnhancerV7HybridMap, load_config,
)
from shared_tf_enhancer_v7_hybridmap.losses import MappingSpectralLoss
from shared_tf_enhancer_v7_hybridmap.training import train_step

model = SharedTFEnhancerV7HybridMap(load_config()).to(device)
criterion = MappingSpectralLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

# inputs与target来自现有真实训练数据加载器。
stats = train_step(model, optimizer, criterion, inputs, target)
```

建议先裁2–4秒片段。
建议梯度范数上限从5开始。
这些数值尚未经过本项目训练验证。
不要跨随机样本传递GRU状态。

损失支持 `lengths=[B]`，长度单位为帧。
但训练模式BN仍会统计补零帧。
示例 `train_step` 因此拒绝补零批次。
训练时裁成相同有效长度。
验证时用eval模式，损失可屏蔽padding。

旧的L_N或L_fid如果依赖增益G，就不能直接复用。
不要通过输出除参考谱强行构造低频增益。
该比值会在参考谱接近零时失稳。
先用本包输出谱监督建立对照。

纯噪声样本使用零目标。
耳语样本使用真实目标，不设置输出floor。
目标中的谐波缺失会直接限制监督质量。
如果stage-1已经抹除谐波，目标仍须保留谐波。
参考与目标须使用同一帧对齐和STFT定义。

## 对照与验证

V6 mask与V7须用同一批数据及同一输出谱损失。
输入增益、target、裁剪长度与训练步数须相同。
否则不能把差异全部归因于mapping。

检查低频谱损失、STOI、PESQ与试听。
另查低SNR谐波恢复、耳语损伤、静音与伪谐波。
不要只看总损失或谐波条纹是否增加。

本包CPU测试只验证代码行为。
随机初始化ONNX只供编译预审。
CPU测试与随机图不代表音质、QAT或芯片性能通过。

## 导出与checkpoint

```bash
python -m shared_tf_enhancer_v7_hybridmap.export_onnx
python -m unittest shared_tf_enhancer_v7_hybridmap.test_model shared_tf_enhancer_v7_hybridmap.test_mapping shared_tf_enhancer_v7_hybridmap.test_losses -v
```

导出器默认保留原生 ONNX `GRU` 算子（`seq_len=1, batch=160`，不拆开门控），并默认开启 `opt1/2/3` 图精简（ERB 零转置、折叠残差 `0.5` 缩放、`freq` 支路 `Gemm` 化）与置空未消费的 `GRU` `output[0]`。
如果需要回退旧版手展开 GRU 门，就传 `--unfold-gru`；如果需要关闭 `opt2/3`，就传 `--no-opt`。
导出器默认使用固定随机初始化。
如果要导出训练权重，就传 `--checkpoint`。
checkpoint须包含三个字段：

- `architecture`：字符串 `V7HybridMap`。
- `config`：`dataclasses.asdict(model.config)`。
- `model`：未折叠模型的 `state_dict()`。

导出器拒绝缺少架构标记的旧mask checkpoint。
不能把V6输出头权重直接解释为mapping头。
导出器先切到eval，再折叠BN。
导出器比较31帧连续状态输出与整段输出。

资源审计沿用V6的算术规则并补齐原生 GRU 计费。
指令/task预留也沿用旧图，尚未按新图重算。
最终资源结论需要供应商编译报告。
高频mask的限制仍存在。
全带mapping需要另建高频复谱解码器。

## 本次验证结果

可训练参数为291,011。
BN折叠后参数为286,403。
随机初始化单帧图（默认原生 GRU + `opt1/2/3`）包含136个节点（`4` 个原生 `GRU`、`8` 个 `Gemm`、`1` 个 `Mul`、`0` 个零散 `Sigmoid/Tanh`）。
31帧连续状态导出误差为1.19e-7。

V7的16项原CPU测试通过（含原生 GRU+`opt1/2/3`、原生 GRU 与 `unfold_gru=True` 三路径等价校验）。
V7新增18项谐波损失与判别器CPU测试通过（`test_losses.py`）。
V6的22项回归测试通过。

CPU数值测试使用固定随机种子。
测试没有使用用户音频。

规划总内存为897,588 B。
距离1,000,000 B预算还剩102,412 B。
该数字包含旧图319,028 B指令/task预留。
该数字不是芯片编译后的内存占用。
