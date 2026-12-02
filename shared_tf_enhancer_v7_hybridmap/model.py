"""低频复谱mapping、高频mask。训练整段，部署单帧。"""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import json
import argparse
import torch
from torch import nn, Tensor
from torch.nn import functional as F
import yaml
from .erb import ERBTransform


@dataclass(frozen=True)
class Config:
    num_mics: int = 2
    reference_mic: int = 0
    num_freqs: int = 160
    low_bins: int = 128
    high_bands: int = 32
    initial_gain: float = 0.3  # 仅为高频mask头的初始增益
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int = 160
    channel_hidden: int = 192
    pattern: str = "ABCD"
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int = 6_000_000_000  # 观察阈值，非硬件上限
    max_memory_bytes: int = 1_000_000
    instruction_task_reserve_bytes: int = 319028   # 用户工具在本图(209 task)上估算，见 config.yaml
    # 部署计费沿用已确认的INT8权重与DSP状态归属。
    # weight_bytes_per_element: 2=FP16 权重；1=INT8 权重（需配 dequant 表）。
    # dequant_bytes_per_output_channel: INT8 逐通道反量化表，每输出通道字节数。
    # bias_bytes_per_element: bias 不随权重量化，供应商口径为 FP32。
    # state_storage: GRU 状态的持久存储归属，三态。
    #   "npu_reserved"      最保守：NPU 侧为 8 份状态各留持久缓冲（+81,920 B）
    #   "dsp_owned"         状态存在 DSP 侧，NPU 每帧 DMA 进出；持久缓冲不计入
    #                       NPU 预算，计算期的工作副本已在活跃张量峰值里
    #   "on_chip_resident"  状态常驻 NPU 片上 ping-pong；不占 DDR 预留，
    #                       但必须验证片上共存峰值（审计会报出）
    weight_bytes_per_element: int = 1    # INT8（用户 2026-10-29 确认走 QAT）
    dequant_bytes_per_output_channel: int = 8
    bias_bytes_per_element: int = 4      # bias 不随权重量化
    state_storage: str = "dsp_owned"     # 用户 2026-10-29 确认：状态在 DSP 端存取
    other_runtime_reserve_bytes: int = 0

    def __post_init__(self):
        if self.num_mics not in (2, 3) or not 0 <= self.reference_mic < self.num_mics:
            raise ValueError("输入必须为 2/3 路，参考通道须有效")
        if self.low_bins != 128 or type(self.high_bands) is not int or self.high_bands < 2 or self.num_freqs != self.low_bins+self.high_bands:
            raise ValueError("固定低频128点；num_freqs 必须等于128+high_bands")
        # freq 支路 transpose 后 num_freqs 是通道轴，不是 16 的倍数就会被填充：
        # F=152 会按 160 计费，白付 8 个通道。low_bins=128 已是 8x16，
        # 故要求 high_bands 为 16 的倍数。放宽前请先确认预算口径。
        if self.num_freqs % 16:
            raise ValueError("num_freqs 必须是 16 的倍数（freq 支路把它当通道轴）")
        if not 0 < self.initial_gain <= 1:
            raise ValueError("高频initial_gain须落在(0,1]")
        for name in ("dim", "hidden_dim", "freq_rank", "channel_hidden"):
            value = getattr(self, name)
            if type(value) is not int or value < 16 or value % 16:
                raise ValueError(f"{name} 必须是正的 16 倍数")
        if not self.pattern or any(k not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for k in self.pattern):
            raise ValueError("pattern 必须是非空大写字母串")
        if self.sample_rate != 16000 or self.hop_length != 160:
            raise ValueError("本版预算固定在 16 kHz / hop=160；其他帧率需单独评估")
        if not 0 < self.residual_scale <= 1 or self.norm_eps <= 0:
            raise ValueError("残差缩放或归一化参数错误")
        for name in ("max_flops_per_second", "max_memory_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数")
        # 两项预留允许为 0：口径以供应商/用户工具的实测为准，不强加余量。
        for name in ("instruction_task_reserve_bytes", "other_runtime_reserve_bytes",
                     "dequant_bytes_per_output_channel"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} 必须为非负整数")
        for name in ("weight_bytes_per_element", "bias_bytes_per_element"):
            if getattr(self, name) not in (1, 2, 4):
                raise ValueError(f"{name} 只支持 1/2/4 字节")
        if self.state_storage not in ("npu_reserved", "dsp_owned", "on_chip_resident"):
            raise ValueError("state_storage 必须是 npu_reserved / dsp_owned / on_chip_resident")


def load_config(path=None):
    path = Path(path) if path else Path(__file__).with_name("config.yaml")
    with path.open(encoding="utf-8") as f:
        return Config(**yaml.safe_load(f))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.scale = c.residual_scale
        self.freq = nn.Sequential(nn.Conv2d(c.num_freqs, c.freq_rank, 1),
            nn.BatchNorm2d(c.freq_rank, eps=c.norm_eps), nn.ReLU(),
            nn.Conv2d(c.freq_rank, c.num_freqs, 1), nn.BatchNorm2d(c.num_freqs, eps=c.norm_eps))
        self.channel = nn.Sequential(nn.Conv2d(c.dim, c.channel_hidden, 1),
            nn.BatchNorm2d(c.channel_hidden, eps=c.norm_eps), nn.ReLU(),
            nn.Conv2d(c.channel_hidden, c.dim, 1), nn.BatchNorm2d(c.dim, eps=c.norm_eps))
        # 用 BatchNorm2d 而非 LayerNorm：平台规格明确「警惕不能融合的归一化」。
        # LayerNorm 依赖当前激活的运行时 mean/var/rsqrt 归约，无法折叠，且落在
        # 并行度低的 vec 单元上。BN 在推理期是逐通道常量仿射，可被 fold_bn
        # 吸收进 GRU 的输入投影 -> 交付图里零归一化算子。
        # 代价不可声称等价：LayerNorm 提供逐 (频点,帧) 的电平不变性，固定统计的
        # BN 不提供。必须做电平鲁棒性验证，见 README。
        self.time_norm = nn.BatchNorm2d(c.dim, eps=c.norm_eps)
        self.gru = nn.GRU(c.dim, c.hidden_dim, batch_first=True)
        self.proj = nn.Conv2d(c.hidden_dim, c.dim, 1)

    def spatial(self, z):
        # z 为 B,C,F,T；频率路径仍有轴转换，留给编译器做静态布局。
        z = z + self.scale * self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        return z + self.scale * self.channel(z)

    def forward(self, z, h):
        z = self.spatial(z)
        b, d, f, t = z.shape
        v = self.time_norm(z)
        v, h = self.gru(v.permute(0,2,3,1).reshape(b*f, t, d), h[..., 0].permute(0, 2, 1).reshape(1,b*f,-1))
        v = v.reshape(b,f,t,-1).permute(0,3,1,2)
        h = h[0].reshape(b,f,-1).permute(0,2,1).unsqueeze(-1)
        return z + self.scale * self.proj(v), h

    def frame(self, z, h):
        """静态单帧 GRU 门展开，数学上与 nn.GRU 逐位等价（见 test_model）。

        这里只把 GRU 的【两个矩阵投影】写成 1×1 卷积（weight_ih / weight_hh），
        门的非线性【原样保留】为显式算子：2 个 sigmoid + 1 个 tanh，
        加上门控的逐元素乘加。不存在"用卷积等价非线性"这种事——
        等价靠的是如实复现 PyTorch 的 GRU 公式：
            r = σ(W_ir·x + b_ir + W_hr·h + b_hr)
            z = σ(W_iz·x + b_iz + W_hz·h + b_hz)
            n = tanh(W_in·x + b_in + r⊙(W_hn·h + b_hn))
            h'= (1-z)⊙n + z⊙h
        换成 nn.GRU seq_len=1 的形式，这些非线性数量完全相同（每块 2 sigmoid +
        1 tanh，共 2·depth + depth 个），差别只在投影放在哪、状态要不要转布局。

        BN 作用在 B,C,F,T 上，与 conv2d 的布局一致，省掉了 LayerNorm 版本
        原本需要的两次 permute/contiguous。
        """
        z = self.spatial(z)
        v = self.time_norm(z)
        gx = F.conv2d(v, self.gru.weight_ih_l0[:, :, None, None], self.gru.bias_ih_l0)
        gh = F.conv2d(h, self.gru.weight_hh_l0[:, :, None, None], self.gru.bias_hh_l0)
        sizes = [self.gru.hidden_size] * 3
        xr, xz, xn = gx.split(sizes, 1)
        hr, hz, hn = gh.split(sizes, 1)
        r, gate = torch.sigmoid(xr+hr), torch.sigmoid(xz+hz)
        candidate = torch.tanh(xn+r*hn)
        new_h = (1-gate)*candidate + gate*h
        return z + self.scale*self.proj(new_h), new_h


    def frame_native_gru(self, z, h0, use_freq_gemm=False):
        """单帧原生 nn.GRU 路径（seq_len=1, batch=F），不拆开 GRU 算子。

        h0 形状为 [1, F, hidden_dim]，与 ONNX GRU 原生布局一致。
        use_freq_gemm=True 时将 freq 支路 1×1 Conv 改写为零转置 2D Gemm（opt3），
        消除每块 2 次 freq Transpose。
        """
        if use_freq_gemm:
            _, d, f, _ = z.shape
            c1, c2 = self.freq[0], self.freq[3]
            zf = z.reshape(d, f)
            zf = F.relu(F.linear(zf, c1.weight[:, :, 0, 0], c1.bias))
            zf = F.linear(zf, c2.weight[:, :, 0, 0], c2.bias).reshape(1, d, f, 1)
            z = z + zf if self.scale == 1.0 else z + self.scale * zf
            zc = self.channel(z)
            z = z + zc if self.scale == 1.0 else z + self.scale * zc
        else:
            z = self.spatial(z)
        v = self.time_norm(z)
        _, d, f, _ = v.shape
        x_in = v.reshape(1, d, f).transpose(1, 2)  # [seq=1, batch=F, C]
        prev_bf = self.gru.batch_first
        self.gru.batch_first = False
        try:
            _, hn = self.gru(x_in, h0)
        finally:
            self.gru.batch_first = prev_bf
        new_h = hn.transpose(1, 2).reshape(1, self.gru.hidden_size, f, 1)
        zp = self.proj(new_h)
        return (z + zp if self.scale == 1.0 else z + self.scale * zp), new_h


class SharedTFEnhancerV7HybridMap(nn.Module):
    """训练接口 x=[B,M,2,256,T]；输出增强谱 [B,2,256,T] 与单一状态张量。"""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        self.erb = ERBTransform(output_freqs=c.num_freqs,low_bins=c.low_bins)
        # 只沿频率聚合；时间依赖完全交给 GRU，消除两份卷积历史缓存。
        self.encoder = nn.Conv2d(2*c.num_mics, c.dim, (3,1), padding=(1,0))
        self.blocks = nn.ModuleDict({k: Block(c) for k in dict.fromkeys(c.pattern)})
        self.low_head = nn.Conv2d(c.dim, 2, (3,1), padding=(1,0))
        self.high_head = nn.Conv2d(c.dim, 1, (3,1), padding=(1,0))
        # 低频头预测谱值，bias为0。高频头的bias仍为初始增益。
        # 两个头均用小随机权重，让首步梯度可以进入主干。
        nn.init.normal_(self.low_head.weight, std=1e-3)
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.low_head.bias[0] = 0.0   # 低频目标谱实部
            self.low_head.bias[1] = 0.0              # 低频目标谱虚部
            self.high_head.bias.fill_(c.initial_gain)

    def expand_high_gain(self, band_gain):
        # 按非负且每行和为1的 synthesis 矩阵插值：带内增益是凸组合，
        # 常增益展开后逐 bin 精确等于该增益（高频抑制可达性的来源）。
        if band_gain.shape[-1] == 1:
            lead, bands = band_gain.shape[:-2], band_gain.shape[-2]
            return F.linear(band_gain.reshape(-1, bands), self.erb.synthesis_matrix).reshape(*lead, -1, 1)
        return F.linear(band_gain.transpose(-1,-2),self.erb.synthesis_matrix).transpose(-1,-2)

    def output_spectrum(self, z, ref):
        """低频直接预测复谱。高频保留线性实增益。"""
        low = self.config.low_bins
        low_spectrum = self.low_head(z[:, :, :low])
        band_gain = self.high_head(z[:, :, low:])
        high_gain = self.expand_high_gain(band_gain)
        output = torch.cat((low_spectrum, ref[:, :, low:] * high_gain), dim=2)
        return output, {"low_spectrum": low_spectrum, "high_gain": high_gain}

    @torch.no_grad()
    def output_stats(self, aux):
        """低频统计谱幅度。高频统计增益。两者单位不同。"""
        low = torch.linalg.vector_norm(aux["low_spectrum"], dim=1)
        high = aux["high_gain"].abs()
        return {"低频谱幅度max": low.max().item(),
                "低频谱幅度mean": low.mean().item(),
                "高频增益绝对值max": high.max().item(),
                "高频增益绝对值mean": high.mean().item()}

    def initial_state(self, batch_size=1):
        """单一状态张量 [B, hidden_dim*depth, F, 1]，训练与部署共用同一表示。

        沿通道轴拼接 depth 份状态：部署侧每帧只需 1 次状态入 + 1 次状态出的
        DMA（原先 depth 份独立张量是 depth 入 + depth 出）；
        hidden_dim*depth 为 16 的倍数时通道轴仍对齐。
        """
        c = self.config
        return self.encoder.weight.new_zeros(
            batch_size, c.hidden_dim*len(c.pattern), c.num_freqs, 1)

    def split_state(self, state):
        """拆成 depth 份 [B,H,F,1]；ONNX 里是一个等分 Split。"""
        return torch.split(state, self.config.hidden_dim, dim=1)

    def forward(self, x, states=None, return_aux=False):
        c = self.config
        if x.ndim != 5 or tuple(x.shape[1:4]) != (c.num_mics,2,256) or x.shape[-1] < 1:
            raise ValueError("输入必须是 B,M,2,256,T，T 非空")
        if not x.is_floating_point():
            raise ValueError("输入应是浮点实虚分量张量")
        b, _, _, _, t = x.shape
        state = self.initial_state(b) if states is None else states
        expected = (b, c.hidden_dim*len(c.pattern), c.num_freqs, 1)
        if not isinstance(state, Tensor) or tuple(state.shape) != expected \
                or state.dtype != x.dtype or state.device != x.device:
            raise ValueError(f"状态必须是单一张量 {expected}，且与输入同 dtype/device")
        ref = x[:, c.reference_mic]
        z = self.encoder(self.erb.encode(x.reshape(b,2*c.num_mics,256,t)))
        out_states = []
        for key, part in zip(c.pattern, self.split_state(state)):
            z, part = self.blocks[key](z,part)
            out_states.append(part)
        y, aux = self.output_spectrum(z,ref)
        next_state = torch.cat(out_states, dim=1)
        return (y,next_state,aux) if return_aux else (y,next_state)

    def forward_spec_ri(self, spec_ri, states=None, return_aux=False):
        """兼容用户训练布局 B,M,257,T,2；丢弃 DC，保留 Nyquist。"""
        if spec_ri.ndim != 5 or spec_ri.shape[2] != 257 or spec_ri.shape[-1] != 2:
            raise ValueError("输入必须是 B,M,257,T,2")
        return self(spec_ri[:,:,1:,:,:].permute(0,1,4,2,3), states, return_aux=return_aux)


class FrameExport(nn.Module):
    """固定 B=1/T=1 的部署图；x=[1,2M,256,1]，通道排列 re0,im0,re1,im1。

    状态为【单一张量】 [1,H*depth,F,1]：每帧只需 1 次状态入 + 1 次状态出的 DMA，
    整图共 2 入 2 出 = 4 次传输。
    默认 unfold_gru=False：保留原生 ONNX GRU 算子（seq_len=1, batch=F），
    避免拆开 GRU 破坏芯片后端融合加速；use_freq_gemm=True 时启用 opt3 零转置 Gemm。
    """
    def __init__(self, model, unfold_gru=False, use_freq_gemm=False):
        super().__init__()
        if model.training or any(isinstance(m,nn.BatchNorm2d) for m in model.modules()):
            raise ValueError("部署适配器仅接受 eval 且已折叠 BN 的模型")
        self.model = model
        self.unfold_gru = bool(unfold_gru)
        self.use_freq_gemm = bool(use_freq_gemm)

    def forward(self, x, state):
        m = self.model
        c = m.config
        # 唯一与训练路径不同的地方：输入布局是扁平通道 [1,2M,256,1]，
        # 参考麦按 (re,im) 成对切片。ERB、Block、输出头、状态拆分合并
        # 全部复用训练期实现。
        ref = x[:, 2*c.reference_mic:2*c.reference_mic+2]
        z = m.encoder(m.erb.encode(x))
        out = []
        if self.unfold_gru:
            for key, part in zip(c.pattern, m.split_state(state)):
                z, part = m.blocks[key].frame(z,part)
                out.append(part)
        else:
            # 一次批量转置把全部 depth 份状态转为 [depth, F, H]，避免每块单独转置 state
            depth = len(c.pattern)
            h_list = state.reshape(depth, c.hidden_dim, c.num_freqs).transpose(1, 2).split(1, dim=0)
            for key, h0 in zip(c.pattern, h_list):
                z, part = m.blocks[key].frame_native_gru(z, h0, use_freq_gemm=self.use_freq_gemm)
                out.append(part)
        y, _ = m.output_spectrum(z,ref)
        return y, torch.cat(out, dim=1)



def fold_bn(model, fold_scale=False):
    """把所有 BN 折进相邻的线性算子，使交付图里不剩任何归一化算子。

    freq/channel 支路的 BN 紧跟卷积，向前折叠。
    time_norm 的 BN 前面是残差加法、无法向前折；但推理期它是逐通道仿射
    y = a·x + b，可向后吸收进 GRU 的输入投影：
        W_ih(a·x + b) + b_ih = (W_ih·a)·x + (b_ih + W_ih·b)
    fold_scale=True 时同时将残差系数 residual_scale (0.5) 吸收进末层卷积（opt2），
    消除部署图中的 12 个残差 Mul 节点。
    """
    if model.training:
        raise ValueError("BN 折叠前必须 eval")
    result = copy.deepcopy(model)
    for block in result.blocks.values():
        for seq in (block.freq, block.channel):
            for i in range(len(seq)-1):
                if isinstance(seq[i],nn.Conv2d) and isinstance(seq[i+1],nn.BatchNorm2d):
                    seq[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(seq[i],seq[i+1])
                    seq[i+1] = nn.Identity()
        bn = block.time_norm
        if isinstance(bn, nn.BatchNorm2d):
            scale = bn.weight/torch.sqrt(bn.running_var+bn.eps)
            shift = bn.bias-scale*bn.running_mean
            with torch.no_grad():
                weight = block.gru.weight_ih_l0          # [3H, C]
                block.gru.bias_ih_l0 += weight@shift     # 必须在缩放 weight 之前
                weight.mul_(scale)
            block.time_norm = nn.Identity()
        if fold_scale and block.scale != 1.0:
            s = block.scale
            with torch.no_grad():
                for conv in (block.freq[3], block.channel[3], block.proj):
                    conv.weight.mul_(s)
                    if conv.bias is not None:
                        conv.bias.mul_(s)
            block.scale = 1.0
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="构建 V7HybridMap 推荐配置")
    p.add_argument("--config")
    args = p.parse_args()
    m = SharedTFEnhancerV7HybridMap(load_config(args.config)).eval()
    print(json.dumps({"配置":asdict(m.config),"唯一训练参数":sum(p.numel() for p in m.parameters()),
        "折叠后参数":sum(p.numel() for p in fold_bn(m).parameters()),
        "状态元素":m.initial_state().numel()},ensure_ascii=False,indent=2))
