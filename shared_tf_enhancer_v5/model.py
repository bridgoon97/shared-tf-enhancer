"""训练整段、部署单帧。频率轴无递归；部署状态为独立张量。"""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import json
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
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int = 160
    channel_hidden: int = 32
    pattern: str = "AB"
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int | None = None
    max_memory_bytes: int = 1_000_000
    instruction_task_reserve_bytes: int = 393216
    other_runtime_reserve_bytes: int = 131072

    def __post_init__(self):
        if self.num_mics not in (2, 3) or not 0 <= self.reference_mic < self.num_mics:
            raise ValueError("输入必须为 2/3 路，参考通道须有效")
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
        if self.max_flops_per_second is not None and (type(self.max_flops_per_second) is not int or self.max_flops_per_second <= 0):
            raise ValueError("可选计算预算必须是正整数或 null")
        for name in ("max_memory_bytes", "instruction_task_reserve_bytes", "other_runtime_reserve_bytes"):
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
        self.freq = nn.Sequential(nn.Conv2d(128, c.freq_rank, 1),
            nn.BatchNorm2d(c.freq_rank, eps=c.norm_eps), nn.ReLU(),
            nn.Conv2d(c.freq_rank, 128, 1), nn.BatchNorm2d(128, eps=c.norm_eps))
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


class SharedTFEnhancerV5(nn.Module):
    """训练接口 x=[B,M,2,256,T]；输出增强谱 [B,2,256,T] 与状态 tuple。"""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        self.erb = ERBTransform()
        # 只沿频率聚合；时间依赖完全交给 GRU，消除两份卷积历史缓存。
        self.encoder = nn.Conv2d(2*c.num_mics, c.dim, (3,1), padding=(1,0))
        self.blocks = nn.ModuleDict({k: Block(c) for k in dict.fromkeys(c.pattern)})
        self.decoder = nn.Conv2d(c.dim, 2, (3,1), padding=(1,0))

    def initial_state(self, batch_size=1):
        return tuple(self.encoder.weight.new_zeros(batch_size,self.config.hidden_dim,128,1)
                     for _ in self.config.pattern)

    def forward(self, x, states=None):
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
            if tuple(state.shape) != (b,c.hidden_dim,128,1) or state.dtype != x.dtype or state.device != x.device:
                raise ValueError("状态 shape、dtype 或 device 不匹配")
        ref = x[:, c.reference_mic]
        z = self.encoder(self.erb.encode(x.reshape(b,2*c.num_mics,256,t)))
        out_states = []
        for key, state in zip(c.pattern, states):
            z, state = self.blocks[key](z,state)
            out_states.append(state)
        return ref+self.erb.decode(self.decoder(z)), tuple(out_states)

    def forward_spec_ri(self, spec_ri, states=None):
        """兼容用户训练布局 B,M,257,T,2；丢弃 DC，保留 Nyquist。"""
        if spec_ri.ndim != 5 or spec_ri.shape[2] != 257 or spec_ri.shape[-1] != 2:
            raise ValueError("输入必须是 B,M,257,T,2")
        return self(spec_ri[:,:,1:,:,:].permute(0,1,4,2,3), states)


class FrameExport(nn.Module):
    """固定 B=1/T=1 的部署图；x=[1,2M,256,1]，通道排列 re0,im0,re1,im1。

    状态均为 [1,H,128,1]，作为单独输入输出，无 NPU 内 stack。
    """
    def __init__(self, model):
        super().__init__()
        if model.training or any(isinstance(m,nn.BatchNorm2d) for m in model.modules()):
            raise ValueError("部署适配器仅接受 eval 且已折叠 BN 的模型")
        self.model = model

    def forward(self, x, *states):
        m = self.model
        ref = x[:, 2*m.config.reference_mic:2*m.config.reference_mic+2]
        # 固定单帧时把实虚/麦通道合并为矩阵行，避免为每路 1×192
        # 单独执行一次带 M 方向填充的 matmul；训练 ERB 数学不变。
        high = F.linear(x[:,:,64:,:].reshape(2*m.config.num_mics,192),m.erb.analysis_matrix)
        compressed = torch.cat((x[:,:,:64,:],high.reshape(1,2*m.config.num_mics,64,1)),dim=2)
        z = m.encoder(compressed)
        out = []
        for key, state in zip(m.config.pattern, states):
            z, state = m.blocks[key].frame(z,state)
            out.append(state)
        decoded = m.decoder(z)
        high = F.linear(decoded[:,:,64:,:].reshape(2,64),m.erb.synthesis_matrix)
        correction = torch.cat((decoded[:,:,:64,:],high.reshape(1,2,192,1)),dim=2)
        return (ref+correction, *out)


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
    p = argparse.ArgumentParser(description="构建 V5 推荐配置")
    p.add_argument("--config")
    args = p.parse_args()
    m = SharedTFEnhancerV5(load_config(args.config)).eval()
    print(json.dumps({"配置":asdict(m.config),"唯一训练参数":sum(p.numel() for p in m.parameters()),
        "折叠后参数":sum(p.numel() for p in fold_bn(m).parameters()),
        "状态元素":sum(s.numel() for s in m.initial_state())},ensure_ascii=False,indent=2))
