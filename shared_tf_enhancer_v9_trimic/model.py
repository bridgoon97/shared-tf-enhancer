"""V9 TriMic：3路联合输入 [FF, FB, VPU] + 4-8 kHz 双麦复数加权融合。训练整段，部署单帧。"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import copy
import json
import torch
from torch import nn, Tensor
from torch.nn import functional as F
import yaml
from .erb import ERBTransform


@dataclass(frozen=True)
class Config:
    num_mics: int = 3
    reference_mic: int = 0
    high_fusion_mode: str = "dual_complex"  # dual_complex | single_real
    high_mic_indices: tuple = (0, 1)  # 通道顺序固定 [FF=0, FB=1, VPU=2]
    num_freqs: int = 160
    low_bins: int = 128
    high_bands: int = 32
    initial_gain: float = 0.3  # 高频融合头在主参考麦实部的初始增益
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int = 224
    channel_hidden: int = 192
    pattern: str = "ABCD"
    # 0-based 块索引：默认在 B(1) 与 D(3) 后各插一个纯 Conv 全带联合混合器。
    global_after_blocks: tuple = (1, 3)
    global_proj_dim: int = 16
    global_dim: int = 64
    global_hidden: int = 128
    low_head_freq_rank: int = 192
    low_head_kernel: int = 5
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int = 6_000_000_000
    max_memory_bytes: int = 2_000_000
    instruction_task_reserve_bytes: int = 319028
    weight_bytes_per_element: int = 1
    dequant_bytes_per_output_channel: int = 8
    bias_bytes_per_element: int = 4
    state_storage: str = "dsp_owned"
    other_runtime_reserve_bytes: int = 0

    def __post_init__(self):
        if isinstance(self.global_after_blocks, list):
            object.__setattr__(self, "global_after_blocks", tuple(self.global_after_blocks))
        if isinstance(self.high_mic_indices, list):
            object.__setattr__(self, "high_mic_indices", tuple(self.high_mic_indices))
        if self.num_mics not in (2, 3) or not 0 <= self.reference_mic < self.num_mics:
            raise ValueError("输入必须为 2/3 路，参考通道须有效")
        if self.high_fusion_mode not in ("dual_complex", "single_real"):
            raise ValueError("high_fusion_mode 必须是 dual_complex 或 single_real")
        if self.high_fusion_mode == "dual_complex":
            if (
                len(self.high_mic_indices) != 2
                or any(type(i) is not int or not 0 <= i < self.num_mics for i in self.high_mic_indices)
                or self.high_mic_indices[0] == self.high_mic_indices[1]
            ):
                raise ValueError("dual_complex 模式须提供两个互异且合法的 high_mic_indices")
        if (
            self.low_bins != 128
            or type(self.high_bands) is not int
            or self.high_bands < 2
            or self.num_freqs != self.low_bins + self.high_bands
        ):
            raise ValueError("固定低频 128 点；num_freqs 必须等于 128+high_bands")
        if self.num_freqs % 16:
            raise ValueError("num_freqs 必须是 16 的倍数")
        if not 0 < self.initial_gain <= 1:
            raise ValueError("高频 initial_gain 须落在 (0,1]")
        for name in (
            "dim", "hidden_dim", "freq_rank", "channel_hidden",
            "global_proj_dim", "global_dim", "global_hidden", "low_head_freq_rank",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 16 or value % 16:
                raise ValueError(f"{name} 必须是正的 16 倍数")
        if type(self.low_head_kernel) is not int or self.low_head_kernel < 1 or self.low_head_kernel % 2 == 0:
            raise ValueError("low_head_kernel 必须是正奇数")
        if not self.pattern or any(k not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for k in self.pattern):
            raise ValueError("pattern 必须是非空大写字母串")
        if any(type(i) is not int or i < 0 or i >= len(self.pattern) for i in self.global_after_blocks):
            raise ValueError("global_after_blocks 索引越界")
        if len(set(self.global_after_blocks)) != len(self.global_after_blocks):
            raise ValueError("global_after_blocks 不允许重复索引")
        if self.sample_rate != 16000 or self.hop_length != 160:
            raise ValueError("本版预算固定在 16 kHz / hop=160")
        if not 0 < self.residual_scale <= 1 or self.norm_eps <= 0:
            raise ValueError("残差缩放或归一化参数错误")
        for name in ("max_flops_per_second", "max_memory_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数")
        for name in (
            "instruction_task_reserve_bytes", "other_runtime_reserve_bytes",
            "dequant_bytes_per_output_channel",
        ):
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
        data = yaml.safe_load(f)
    for key in ("global_after_blocks", "high_mic_indices"):
        if key in data and isinstance(data[key], list):
            data[key] = tuple(data[key])
    return Config(**data)


class Block(nn.Module):
    """时频块：频率 MLP -> 通道 MLP -> 逐频时间 GRU。"""

    def __init__(self, c):
        super().__init__()
        self.scale = c.residual_scale
        self.freq = nn.Sequential(
            nn.Conv2d(c.num_freqs, c.freq_rank, 1),
            nn.BatchNorm2d(c.freq_rank, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.freq_rank, c.num_freqs, 1),
            nn.BatchNorm2d(c.num_freqs, eps=c.norm_eps),
        )
        self.channel = nn.Sequential(
            nn.Conv2d(c.dim, c.channel_hidden, 1),
            nn.BatchNorm2d(c.channel_hidden, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.channel_hidden, c.dim, 1),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
        )
        self.time_norm = nn.BatchNorm2d(c.dim, eps=c.norm_eps)
        self.gru = nn.GRU(c.dim, c.hidden_dim, batch_first=True)
        self.proj = nn.Conv2d(c.hidden_dim, c.dim, 1)

    def spatial(self, z):
        z = z + self.scale * self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        return z + self.scale * self.channel(z)

    def forward(self, z, h):
        z = self.spatial(z)
        b, d, f, t = z.shape
        v = self.time_norm(z)
        v, h = self.gru(
            v.permute(0, 2, 3, 1).reshape(b * f, t, d),
            h[..., 0].permute(0, 2, 1).reshape(1, b * f, -1),
        )
        v = v.reshape(b, f, t, -1).permute(0, 3, 1, 2)
        h = h[0].reshape(b, f, -1).permute(0, 2, 1).unsqueeze(-1)
        return z + self.scale * self.proj(v), h

    def frame(self, z, h):
        """单帧静态 GRU 展开，与 nn.GRU 逐步等价，零 seq_len>1 循环。"""
        z = self.spatial(z)
        v = self.time_norm(z)
        gx = F.conv2d(v, self.gru.weight_ih_l0[:, :, None, None], self.gru.bias_ih_l0)
        gh = F.conv2d(h, self.gru.weight_hh_l0[:, :, None, None], self.gru.bias_hh_l0)
        sizes = [self.gru.hidden_size] * 3
        xr, xz, xn = gx.split(sizes, 1)
        hr, hz, hn = gh.split(sizes, 1)
        r, gate = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
        candidate = torch.tanh(xn + r * hn)
        new_h = (1 - gate) * candidate + gate * h
        return z + self.scale * self.proj(new_h), new_h


class GlobalConvMixer(nn.Module):
    """纯 1x1 Conv 全带通道x频率联合混合器（r=1，零 GRU，零新增状态）。"""

    def __init__(self, c):
        super().__init__()
        self.scale = c.residual_scale
        self.proj_dim = c.global_proj_dim
        self.flat_dim = c.global_proj_dim * c.num_freqs
        self.proj_in = nn.Sequential(
            nn.Conv2d(c.dim, c.global_proj_dim, 1),
            nn.BatchNorm2d(c.global_proj_dim, eps=c.norm_eps),
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(self.flat_dim, c.global_dim, 1),
            nn.BatchNorm2d(c.global_dim, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.global_dim, c.global_hidden, 1),
            nn.BatchNorm2d(c.global_hidden, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.global_hidden, c.global_dim, 1),
            nn.BatchNorm2d(c.global_dim, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.global_dim, self.flat_dim, 1),
            nn.BatchNorm2d(self.flat_dim, eps=c.norm_eps),
        )
        self.proj_out = nn.Sequential(
            nn.Conv2d(c.global_proj_dim, c.dim, 1),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
        )
        nn.init.normal_(self.proj_out[0].weight, std=1e-2)
        with torch.no_grad():
            self.proj_out[0].bias.zero_()

    def forward(self, z):
        b, _, f, t = z.shape
        g = self.proj_in(z)
        g = g.reshape(b, self.flat_dim, 1, t)
        g = self.mlp(g)
        g = g.reshape(b, self.proj_dim, f, t)
        return z + self.scale * self.proj_out(g)


class LowFreqHarmonicHead(nn.Module):
    """0–4 kHz（低 128 点）专属谐波精修与复谱输出头。"""

    def __init__(self, c):
        super().__init__()
        self.scale = c.residual_scale
        self.freq_refine = nn.Sequential(
            nn.Conv2d(c.low_bins, c.low_head_freq_rank, 1),
            nn.BatchNorm2d(c.low_head_freq_rank, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.low_head_freq_rank, c.low_bins, 1),
            nn.BatchNorm2d(c.low_bins, eps=c.norm_eps),
        )
        pad = c.low_head_kernel // 2
        self.local_conv = nn.Sequential(
            nn.Conv2d(c.dim, c.dim, (c.low_head_kernel, 1), padding=(pad, 0)),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
            nn.ReLU(),
        )
        self.out = nn.Conv2d(c.dim, 2, (3, 1), padding=(1, 0))
        nn.init.normal_(self.out.weight, std=1e-3)
        with torch.no_grad():
            self.out.bias.zero_()

    def forward(self, z_low):
        z_low = z_low + self.scale * self.freq_refine(
            z_low.transpose(1, 2).contiguous()
        ).transpose(1, 2).contiguous()
        z_low = z_low + self.scale * self.local_conv(z_low)
        return self.out(z_low)


class SharedTFEnhancerV9TriMic(nn.Module):
    """训练接口 x=[B,M,2,256,T]（默认 M=3: [FF, FB, VPU]）；输出增强谱 [B,2,256,T] 与单一状态张量。"""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        self.erb = ERBTransform(output_freqs=c.num_freqs, low_bins=c.low_bins)
        self.encoder = nn.Conv2d(2 * c.num_mics, c.dim, (3, 1), padding=(1, 0))
        self.blocks = nn.ModuleDict({k: Block(c) for k in dict.fromkeys(c.pattern)})
        self.global_mixers = nn.ModuleDict({str(i): GlobalConvMixer(c) for i in c.global_after_blocks})
        self.low_head = LowFreqHarmonicHead(c)
        high_out_channels = 4 if c.high_fusion_mode == "dual_complex" else 1
        self.high_head = nn.Conv2d(c.dim, high_out_channels, (3, 1), padding=(1, 0))
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.high_head.bias.zero_()
            if c.high_fusion_mode == "dual_complex":
                # 初始锚定主参考麦实部增益，副麦初始为 0，保证训练初期平滑过渡且双路均有非零梯度。
                if c.reference_mic == c.high_mic_indices[1]:
                    self.high_head.bias[2].fill_(c.initial_gain)
                else:
                    self.high_head.bias[0].fill_(c.initial_gain)
            else:
                self.high_head.bias.fill_(c.initial_gain)

    def expand_high_gain(self, band_gain):
        return F.linear(band_gain.transpose(-1, -2), self.erb.synthesis_matrix).transpose(-1, -2)

    def output_spectrum(self, z, high_refs):
        """生成 0-4 kHz 直接复谱映射与 4-8 kHz 融合谱。

        dual_complex 模式：high_refs=(x_ff, x_fb)，执行
            Y_high = M_ff * X_ff + M_fb * X_fb
        使用纯实数 4D 乘加实现复数乘法，兼容端侧 NPU 静态图导出。
        """
        c = self.config
        low = c.low_bins
        low_spectrum = self.low_head(z[:, :, :low])
        band_gain = self.high_head(z[:, :, low:])
        high_gain = self.expand_high_gain(band_gain)
        if c.high_fusion_mode == "dual_complex":
            x0, x1 = high_refs
            x0_r, x0_i = x0[:, :, low:].split(1, dim=1)
            x1_r, x1_i = x1[:, :, low:].split(1, dim=1)
            m0_r, m0_i, m1_r, m1_i = high_gain.split(1, dim=1)
            y_r = (m0_r * x0_r - m0_i * x0_i) + (m1_r * x1_r - m1_i * x1_i)
            y_i = (m0_r * x0_i + m0_i * x0_r) + (m1_r * x1_i + m1_i * x1_r)
            high_spectrum = torch.cat((y_r, y_i), dim=1)
        else:
            ref = high_refs[0]
            high_spectrum = ref[:, :, low:] * high_gain
        output = torch.cat((low_spectrum, high_spectrum), dim=2)
        return output, {"low_spectrum": low_spectrum, "high_gain": high_gain}

    @torch.no_grad()
    def output_stats(self, aux):
        low = torch.linalg.vector_norm(aux["low_spectrum"], dim=1)
        hg = aux["high_gain"]
        if self.config.high_fusion_mode == "dual_complex":
            m0 = torch.sqrt(hg[:, 0].square() + hg[:, 1].square())
            m1 = torch.sqrt(hg[:, 2].square() + hg[:, 3].square())
            return {
                "低频谱幅度max": low.max().item(),
                "低频谱幅度mean": low.mean().item(),
                "高频FF复增益模max": m0.max().item(),
                "高频FF复增益模mean": m0.mean().item(),
                "高频FB复增益模max": m1.max().item(),
                "高频FB复增益模mean": m1.mean().item(),
            }
        high = hg.abs()
        return {
            "低频谱幅度max": low.max().item(),
            "低频谱幅度mean": low.mean().item(),
            "高频增益绝对值max": high.max().item(),
            "高频增益绝对值mean": high.mean().item(),
        }

    def initial_state(self, batch_size=1):
        c = self.config
        return self.encoder.weight.new_zeros(
            batch_size, c.hidden_dim * len(c.pattern), c.num_freqs, 1
        )

    def split_state(self, state):
        return torch.split(state, self.config.hidden_dim, dim=1)

    def forward(self, x, states=None, return_aux=False):
        c = self.config
        if x.ndim != 5 or tuple(x.shape[1:4]) != (c.num_mics, 2, 256) or x.shape[-1] < 1:
            raise ValueError("输入必须是 B,M,2,256,T，T 非空")
        if not x.is_floating_point():
            raise ValueError("输入应是浮点实虚分量张量")
        b, _, _, _, t = x.shape
        state = self.initial_state(b) if states is None else states
        expected = (b, c.hidden_dim * len(c.pattern), c.num_freqs, 1)
        if (
            not isinstance(state, Tensor)
            or tuple(state.shape) != expected
            or state.dtype != x.dtype
            or state.device != x.device
        ):
            raise ValueError(f"状态必须是单一张量 {expected}，且与输入同 dtype/device")
        if c.high_fusion_mode == "dual_complex":
            i0, i1 = c.high_mic_indices
            high_refs = (x[:, i0], x[:, i1])
        else:
            high_refs = (x[:, c.reference_mic],)
        z = self.encoder(self.erb.encode(x.reshape(b, 2 * c.num_mics, 256, t)))
        out_states = []
        for idx, (key, part) in enumerate(zip(c.pattern, self.split_state(state))):
            z, part = self.blocks[key](z, part)
            out_states.append(part)
            tag = str(idx)
            if tag in self.global_mixers:
                z = self.global_mixers[tag](z)
        y, aux = self.output_spectrum(z, high_refs)
        next_state = torch.cat(out_states, dim=1)
        return (y, next_state, aux) if return_aux else (y, next_state)

    def forward_spec_ri(self, spec_ri, states=None, return_aux=False):
        """兼容训练布局 B,M,257,T,2；丢弃 DC，保留 Nyquist。"""
        if spec_ri.ndim != 5 or spec_ri.shape[2] != 257 or spec_ri.shape[-1] != 2:
            raise ValueError("输入必须是 B,M,257,T,2")
        return self(spec_ri[:, :, 1:, :, :].permute(0, 1, 4, 2, 3), states, return_aux=return_aux)


class FrameExport(nn.Module):
    """固定 B=1/T=1 单帧部署图；2 入 2 出，沿用单一张量状态接口。"""

    def __init__(self, model):
        super().__init__()
        if model.training or any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
            raise ValueError("部署适配器仅接受 eval 且已折叠 BN 的模型")
        self.model = model

    def forward(self, x, state):
        m = self.model
        c = m.config
        if c.high_fusion_mode == "dual_complex":
            i0, i1 = c.high_mic_indices
            high_refs = (
                x[:, 2 * i0 : 2 * i0 + 2],
                x[:, 2 * i1 : 2 * i1 + 2],
            )
        else:
            r = c.reference_mic
            high_refs = (x[:, 2 * r : 2 * r + 2],)
        z = m.encoder(m.erb.encode(x))
        out = []
        for idx, (key, part) in enumerate(zip(c.pattern, m.split_state(state))):
            z, part = m.blocks[key].frame(z, part)
            out.append(part)
            tag = str(idx)
            if tag in m.global_mixers:
                z = m.global_mixers[tag](z)
        y, _ = m.output_spectrum(z, high_refs)
        return y, torch.cat(out, dim=1)


def _fuse_sequential_conv_bn(seq):
    for i in range(len(seq) - 1):
        if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
            seq[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(seq[i], seq[i + 1])
            seq[i + 1] = nn.Identity()


def fold_bn(model):
    """折叠全网所有 BN（含 Block、GlobalConvMixer、LowFreqHarmonicHead），使交付图零归一化算子。"""
    if model.training:
        raise ValueError("BN 折叠前必须 eval")
    result = copy.deepcopy(model)
    for block in result.blocks.values():
        _fuse_sequential_conv_bn(block.freq)
        _fuse_sequential_conv_bn(block.channel)
        bn = block.time_norm
        if isinstance(bn, nn.BatchNorm2d):
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shift = bn.bias - scale * bn.running_mean
            with torch.no_grad():
                weight = block.gru.weight_ih_l0
                block.gru.bias_ih_l0 += weight @ shift
                weight.mul_(scale)
            block.time_norm = nn.Identity()
    for mixer in result.global_mixers.values():
        _fuse_sequential_conv_bn(mixer.proj_in)
        _fuse_sequential_conv_bn(mixer.mlp)
        _fuse_sequential_conv_bn(mixer.proj_out)
    _fuse_sequential_conv_bn(result.low_head.freq_refine)
    _fuse_sequential_conv_bn(result.low_head.local_conv)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="构建 V9TriMic 默认配置")
    p.add_argument("--config")
    args = p.parse_args()
    m = SharedTFEnhancerV9TriMic(load_config(args.config)).eval()
    print(
        json.dumps(
            {
                "配置": asdict(m.config),
                "唯一训练参数": sum(p.numel() for p in m.parameters()),
                "折叠后参数": sum(p.numel() for p in fold_bn(m).parameters()),
                "状态元素": m.initial_state().numel(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
