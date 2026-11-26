"""训练整段、部署单帧。频率轴无递归；部署状态为独立张量。"""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import json
import math
import argparse
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from .erb import ERBTransform


@dataclass(frozen=True)
class Config:
    num_mics: int = 2
    reference_mic: int = 0
    num_freqs: int = 152
    low_bins: int = 128
    high_bands: int = 24
    mask_floor: float = 0.05
    low_mask_ceiling: float = 2.0
    high_mask_ceiling: float = 1.0
    initial_gain: float = 0.95
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int = 16
    channel_hidden: int = 32
    pattern: str = "AA"
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int = 1_000_000_000
    max_memory_bytes: int = 1_000_000
    instruction_task_reserve_bytes: int = 393216
    other_runtime_reserve_bytes: int = 131072

    def __post_init__(self):
        if self.num_mics not in (2, 3) or not 0 <= self.reference_mic < self.num_mics:
            raise ValueError("输入必须为 2/3 路，参考通道须有效")
        if self.low_bins != 128 or type(self.high_bands) is not int or self.high_bands < 2 or self.num_freqs != self.low_bins+self.high_bands:
            raise ValueError("固定低频128点；num_freqs 必须等于128+high_bands")
        if not 0 <= self.mask_floor < self.initial_gain < min(self.low_mask_ceiling, self.high_mask_ceiling):
            raise ValueError("要求 0 <= mask_floor < initial_gain < 两个掩码上界")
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
        for name in ("max_flops_per_second", "max_memory_bytes", "instruction_task_reserve_bytes", "other_runtime_reserve_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数")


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
        self.time_norm = nn.LayerNorm(c.dim, eps=c.norm_eps)
        self.gru = nn.GRU(c.dim, c.hidden_dim, batch_first=True)
        self.proj = nn.Conv2d(c.hidden_dim, c.dim, 1)

    def spatial(self, z):
        # z 为 B,C,F,T；频率路径仍有轴转换，留给编译器做静态布局。
        z = z + self.scale * self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        return z + self.scale * self.channel(z)

    def forward(self, z, h):
        z = self.spatial(z)
        b, d, f, t = z.shape
        v = self.time_norm(z.permute(0, 2, 3, 1))
        v, h = self.gru(v.reshape(b*f, t, d), h[..., 0].permute(0, 2, 1).reshape(1,b*f,-1))
        v = v.reshape(b,f,t,-1).permute(0,3,1,2)
        h = h[0].reshape(b,f,-1).permute(0,2,1).unsqueeze(-1)
        return z + self.scale * self.proj(v), h

    def frame(self, z, h):
        # 静态单帧门展开：常量卷积权重、对齐通道切分，无 GRU/Loop/stack。
        z = self.spatial(z)
        v = self.time_norm(z.permute(0,2,3,1).contiguous()).permute(0,3,1,2).contiguous()
        gx = F.conv2d(v, self.gru.weight_ih_l0[:, :, None, None], self.gru.bias_ih_l0)
        gh = F.conv2d(h, self.gru.weight_hh_l0[:, :, None, None], self.gru.bias_hh_l0)
        sizes = [self.gru.hidden_size] * 3
        xr, xz, xn = gx.split(sizes, 1)
        hr, hz, hn = gh.split(sizes, 1)
        r, gate = torch.sigmoid(xr+hr), torch.sigmoid(xz+hz)
        candidate = torch.tanh(xn+r*hn)
        new_h = (1-gate)*candidate + gate*h
        return z + self.scale*self.proj(new_h), new_h


class SharedTFEnhancerV5Mask(nn.Module):
    """训练接口 x=[B,M,2,256,T]；输出增强谱 [B,2,256,T] 与状态 tuple。"""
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
        # 非零小权重允许首步反向进入主干，增益初始接近0.95而非大幅抑制。
        nn.init.normal_(self.low_head.weight, std=1e-3)
        nn.init.normal_(self.high_head.weight, std=1e-3)
        def gain_bias(ceiling):
            q = (c.initial_gain-c.mask_floor)/(ceiling-c.mask_floor)
            return math.log(q/(1-q))
        with torch.no_grad():
            self.low_head.bias[0] = gain_bias(c.low_mask_ceiling)
            self.low_head.bias[1] = 0
            self.high_head.bias.fill_(gain_bias(c.high_mask_ceiling))

    def low_mask(self, logits):
        # 双通道分别控制幅度和相位。t=2*sigmoid(v)-1，theta=4*atan(t)。
        # 以下恒等式不需要实际 atan/sqrt/sin/cos；分母始终在[1,2]。
        q = torch.sigmoid(logits)
        gain = self.config.mask_floor+(self.config.low_mask_ceiling-self.config.mask_floor)*q[:,:1]
        t = 2*q[:,1:2]-1
        tt = t*t
        reciprocal = 1/(1+tt)
        cosine_half = (1-tt)*reciprocal
        sine_half = 2*t*reciprocal
        real = gain*(cosine_half*cosine_half-sine_half*sine_half)
        imag = gain*(2*cosine_half*sine_half)
        return real,imag

    def expand_high_gain(self, band_gain):
        # 在高频ERB带上先施加边界，再按非负且每行和为1的矩阵插值。
        return F.linear(band_gain.transpose(-1,-2),self.erb.synthesis_matrix).transpose(-1,-2)

    def mask_output(self, z, ref):
        low = self.config.low_bins
        mr,mi = self.low_mask(self.low_head(z[:,:,:low]))
        high = self.config.mask_floor+(self.config.high_mask_ceiling-self.config.mask_floor)*torch.sigmoid(self.high_head(z[:,:,low:]))
        high = self.expand_high_gain(high)
        rr,ri = ref[:,:1,:low],ref[:,1:2,:low]
        out_low = torch.cat((rr*mr-ri*mi,rr*mi+ri*mr),dim=1)
        output = torch.cat((out_low,ref[:,:,low:]*high),dim=2)
        # 诊断/损失可直接取得复掩码；默认ONNX只输出增强谱和状态。
        mask = torch.cat((torch.cat((mr,high),dim=2),torch.cat((mi,high*0),dim=2)),dim=1)
        return output,mask

    def initial_state(self, batch_size=1):
        return tuple(self.encoder.weight.new_zeros(batch_size,self.config.hidden_dim,self.config.num_freqs,1)
                     for _ in self.config.pattern)

    def forward(self, x, states=None, return_mask=False):
        c = self.config
        if x.ndim != 5 or tuple(x.shape[1:4]) != (c.num_mics,2,256) or x.shape[-1] < 1:
            raise ValueError("输入必须是 B,M,2,256,T，T 非空")
        if not x.is_floating_point():
            raise ValueError("输入应是浮点实虚分量张量")
        b, _, _, _, t = x.shape
        states = self.initial_state(b) if states is None else states
        if len(states) != len(c.pattern):
            raise ValueError("状态数量必须等于有效深度")
        for state in states:
            if tuple(state.shape) != (b,c.hidden_dim,c.num_freqs,1) or state.dtype != x.dtype or state.device != x.device:
                raise ValueError("状态 shape、dtype 或 device 不匹配")
        ref = x[:, c.reference_mic]
        z = self.encoder(self.erb.encode(x.reshape(b,2*c.num_mics,256,t)))
        out_states = []
        for key, state in zip(c.pattern, states):
            z, state = self.blocks[key](z,state)
            out_states.append(state)
        y, mask = self.mask_output(z,ref)
        return (y,tuple(out_states),mask) if return_mask else (y,tuple(out_states))

    def forward_spec_ri(self, spec_ri, states=None, return_mask=False):
        """兼容用户训练布局 B,M,257,T,2；丢弃 DC，保留 Nyquist。"""
        if spec_ri.ndim != 5 or spec_ri.shape[2] != 257 or spec_ri.shape[-1] != 2:
            raise ValueError("输入必须是 B,M,257,T,2")
        return self(spec_ri[:,:,1:,:,:].permute(0,1,4,2,3), states, return_mask=return_mask)


class FrameExport(nn.Module):
    """固定 B=1/T=1 的部署图；x=[1,2M,256,1]，通道排列 re0,im0,re1,im1。

    状态均为 [1,H,F,1]，作为单独输入输出，无 NPU 内 stack。
    """
    def __init__(self, model):
        super().__init__()
        if model.training or any(isinstance(m,nn.BatchNorm2d) for m in model.modules()):
            raise ValueError("部署适配器仅接受 eval 且已折叠 BN 的模型")
        self.model = model

    def forward(self, x, *states):
        m = self.model
        ref = x[:, 2*m.config.reference_mic:2*m.config.reference_mic+2]
        c = m.config
        high = F.linear(x[:,:,c.low_bins:,:].reshape(2*c.num_mics,256-c.low_bins),m.erb.analysis_matrix)
        compressed = torch.cat((x[:,:,:c.low_bins,:],high.reshape(1,2*c.num_mics,c.high_bands,1)),dim=2)
        z = m.encoder(compressed)
        out = []
        for key, state in zip(m.config.pattern, states):
            z, state = m.blocks[key].frame(z,state)
            out.append(state)
        y, _ = m.mask_output(z,ref)
        return (y, *out)



def fold_bn(model):
    if model.training:
        raise ValueError("BN 折叠前必须 eval")
    result = copy.deepcopy(model)
    for block in result.blocks.values():
        for seq in (block.freq, block.channel):
            for i in range(len(seq)-1):
                if isinstance(seq[i],nn.Conv2d) and isinstance(seq[i+1],nn.BatchNorm2d):
                    seq[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(seq[i],seq[i+1])
                    seq[i+1] = nn.Identity()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="构建 V5Mask 推荐配置")
    p.add_argument("--config")
    args = p.parse_args()
    m = SharedTFEnhancerV5Mask(load_config(args.config)).eval()
    print(json.dumps({"配置":asdict(m.config),"唯一训练参数":sum(p.numel() for p in m.parameters()),
        "折叠后参数":sum(p.numel() for p in fold_bn(m).parameters()),
        "状态元素":sum(s.numel() for s in m.initial_state())},ensure_ascii=False,indent=2))
