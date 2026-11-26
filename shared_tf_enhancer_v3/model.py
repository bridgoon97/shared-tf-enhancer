"""多麦频率 MLP + 时间递归增强器；频率轴不执行递归。"""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Dict
import argparse
import json

import torch
from torch import Tensor, nn
from torch.nn import functional as F
import yaml
try:
    from .erb import ERBTransform
except ImportError:
    from erb import ERBTransform


@dataclass(frozen=True)
class ModelConfig:
    num_mics: int = 3
    input_freqs: int = 256
    num_freqs: int = 128
    erb_enabled: bool = True
    erb_low_bins: int = 64
    sample_rate: int = 16000
    n_fft: int = 512
    reference_mic: int = 0
    dim: int = 64
    hidden_dim: int = 64
    freq_rank: int = 32
    channel_expansion: int = 2
    local_kernel: int = 3
    encoder_kernel_freq: int = 3
    encoder_kernel_time: int = 3
    decoder_kernel_freq: int = 3
    decoder_kernel_time: int = 3
    pattern: str = "ABAB"
    temporal_cell: str = "gru"
    temporal_backend: str = "native"
    output_mode: str = "residual"
    residual_scale: float = 0.5
    norm_eps: float = 1e-5

    def __post_init__(self):
        if self.num_mics not in (2, 3):
            raise ValueError("num_mics 必须为 2 或 3")
        for name in ("input_freqs", "num_freqs", "dim", "hidden_dim", "freq_rank", "channel_expansion", "sample_rate", "n_fft"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        if type(self.erb_enabled) is not bool:
            raise ValueError("erb_enabled 必须为布尔值")
        if not self.erb_enabled and self.input_freqs != self.num_freqs:
            raise ValueError("关闭 ERB 时 input_freqs 必须等于 num_freqs")
        if not 0 <= self.reference_mic < self.num_mics:
            raise ValueError("reference_mic 越界")
        for name in ("encoder_kernel_freq", "encoder_kernel_time", "decoder_kernel_freq", "decoder_kernel_time"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0 or (name.endswith("freq") and value % 2 == 0):
                raise ValueError(f"{name} 必须为正整数，频率核必须为奇数")
        if type(self.local_kernel) is not int or self.local_kernel < 0 or (
            self.local_kernel != 0 and self.local_kernel % 2 == 0
        ):
            raise ValueError("local_kernel 必须为 0（关闭）或正奇数")
        if not self.pattern or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for c in self.pattern):
            raise ValueError("pattern 必须是非空大写字母串，例如 A、AAAA、ABAB、ABCD")
        if self.temporal_cell not in ("gru", "lstm"):
            raise ValueError("temporal_cell 必须为 gru/lstm")
        if self.temporal_backend not in ("native", "basic"):
            raise ValueError("temporal_backend 必须为 native/basic")
        if self.output_mode not in ("residual", "mapping"):
            raise ValueError("output_mode 必须为 residual/mapping")
        if self.norm_eps <= 0 or not 0 < self.residual_scale <= 1:
            raise ValueError("norm_eps 必须为正，residual_scale 必须位于 (0, 1]")


def load_config(path, preset=None, experiment=None, overrides=None):
    """优先级：defaults < preset < experiment < overrides（YAML）< 调用参数。"""
    with open(path, encoding="utf-8") as f:
        document = yaml.safe_load(f)
    allowed = {"defaults", "presets", "experiments", "selection", "overrides"}
    if not isinstance(document, dict) or set(document) - allowed:
        raise ValueError("YAML 顶层字段错误")
    selection = document.get("selection", {})
    if set(selection) - {"preset", "experiment"}:
        raise ValueError("selection 字段错误")
    preset = preset or selection.get("preset")
    experiment = experiment or selection.get("experiment")
    values = dict(document.get("defaults", {}))
    for group, name in (("presets", preset), ("experiments", experiment)):
        if name is not None:
            if name not in document.get(group, {}):
                raise ValueError(f"未知 {group}: {name}")
            values.update(document[group][name])
    values.update(document.get("overrides") or {})
    values.update(overrides or {})
    return ModelConfig(**values)


class Temporal(nn.Module):
    """跨时间递归，BF 是并行 batch；两种后端使用完全相同的参数格式。"""
    def __init__(self, cfg):
        super().__init__()
        self.cell = cfg.temporal_cell
        self.backend = cfg.temporal_backend
        constructor = nn.GRU if self.cell == "gru" else nn.LSTM
        self.rnn = constructor(cfg.dim, cfg.hidden_dim, batch_first=True)
        self.proj = nn.Linear(cfg.hidden_dim, cfg.dim)

    def forward(self, x, state):
        # x: B,T,F,D；state: S,B,F,H，S=1(GRU) 或 2(LSTM)。
        b, t, f, d = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b * f, t, d)
        h = state[0].reshape(b * f, -1)
        c = state[1].reshape(b * f, -1) if self.cell == "lstm" else None
        if self.backend == "native":
            initial = h.unsqueeze(0) if c is None else (h.unsqueeze(0), c.unsqueeze(0))
            out, final = self.rnn(seq, initial)
            if self.cell == "gru":
                h = final[0]
            else:
                h, c = final[0][0], final[1][0]
        else:
            outputs = []
            # 仅时间轴循环。单帧部署时此循环只有一次；所有频点同时计算。
            for frame in seq.unbind(dim=1):
                gx = F.linear(frame, self.rnn.weight_ih_l0, self.rnn.bias_ih_l0)
                gh = F.linear(h, self.rnn.weight_hh_l0, self.rnn.bias_hh_l0)
                if self.cell == "gru":
                    xr, xz, xn = gx.chunk(3, dim=-1)
                    hr, hz, hn = gh.chunk(3, dim=-1)
                    r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
                    n = torch.tanh(xn + r * hn)
                    h = (1 - z) * n + z * h
                else:
                    i, gate_f, g, o = (gx + gh).chunk(4, dim=-1)
                    c = torch.sigmoid(gate_f) * c + torch.sigmoid(i) * torch.tanh(g)
                    h = torch.sigmoid(o) * torch.tanh(c)
                outputs.append(h)
            out = torch.stack(outputs, dim=1)
        states = [h.reshape(b, f, -1)]
        if c is not None:
            states.append(c.reshape(b, f, -1))
        out = self.proj(out).reshape(b, f, t, d).permute(0, 2, 1, 3)
        return out, torch.stack(states)


class SharedBlock(nn.Module):
    """折中版本：普通瓶颈卷积 + BN；保留全频交互与时间 LN/GRU。"""
    def __init__(self, cfg):
        super().__init__()
        d, e = cfg.dim, cfg.dim * cfg.channel_expansion
        # 中间通道至少 16，并向上对齐到 16。
        bottleneck = max(16, ((d // 2 + 15) // 16) * 16)
        self.scale = cfg.residual_scale
        self.local = nn.Sequential(
            nn.Conv2d(d, bottleneck, 1), nn.BatchNorm2d(bottleneck, eps=cfg.norm_eps), nn.ReLU(),
            nn.Conv2d(bottleneck, bottleneck, (cfg.local_kernel, 1), padding=(cfg.local_kernel // 2, 0)),
            nn.BatchNorm2d(bottleneck, eps=cfg.norm_eps), nn.ReLU(),
            nn.Conv2d(bottleneck, d, 1), nn.BatchNorm2d(d, eps=cfg.norm_eps)
        ) if cfg.local_kernel else None
        # 频率为 Conv 的 C 轴；仍需一次往返布局转换，不声称可免费消除。
        self.freq_mlp = nn.Sequential(
            nn.Conv2d(cfg.num_freqs, cfg.freq_rank, 1),
            nn.BatchNorm2d(cfg.freq_rank, eps=cfg.norm_eps), nn.ReLU(),
            nn.Conv2d(cfg.freq_rank, cfg.num_freqs, 1),
            nn.BatchNorm2d(cfg.num_freqs, eps=cfg.norm_eps))
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(d, e, 1), nn.BatchNorm2d(e, eps=cfg.norm_eps), nn.ReLU(),
            nn.Conv2d(e, d, 1), nn.BatchNorm2d(d, eps=cfg.norm_eps))
        self.time_norm = nn.LayerNorm(d, eps=cfg.norm_eps)
        self.temporal = Temporal(cfg)

    def forward(self, x, state):
        z = x.permute(0, 3, 2, 1)  # B,D,F,T
        v = z if self.local is None else z + self.local(z)
        z = z + self.scale * self.freq_mlp(v.transpose(1, 2)).transpose(1, 2)
        z = z + self.scale * self.channel_mlp(z)
        x = z.permute(0, 3, 2, 1)
        v, state = self.temporal(self.time_norm(x), state)
        return x + self.scale * v, state


class CausalConv2d(nn.Conv2d):
    """B,C,F,T 卷积：频率对称补零，时间只读取当前与历史帧。"""
    def __init__(self, in_channels, out_channels, kernel_freq, kernel_time):
        super().__init__(in_channels, out_channels, (kernel_freq, kernel_time),
                         padding=(kernel_freq // 2, 0))
        self.history = kernel_time - 1

    def forward(self, x, cache):
        joined = torch.cat((cache, x), dim=-1)
        y = super().forward(joined)
        # clone 避免持有整个 chunk 的底层存储；保持训练梯度连接。
        cache = joined[..., -self.history:].clone() if self.history else joined[..., :0].clone()
        return y, cache


class SharedTFEnhancer(nn.Module):
    """输入 B,M,2,F,T，输出 B,2,F,T；实虚分量顺序为 real、imag。

    state 包含 recurrent、encoder、decoder 三个张量；不在模块内部缓存。
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.erb = ERBTransform(cfg.input_freqs, cfg.num_freqs, cfg.erb_low_bins,
                                cfg.sample_rate, cfg.n_fft) if cfg.erb_enabled else None
        self.encoder = CausalConv2d(2 * cfg.num_mics, cfg.dim,
                                    cfg.encoder_kernel_freq, cfg.encoder_kernel_time)
        self.blocks = nn.ModuleDict({key: SharedBlock(cfg) for key in dict.fromkeys(cfg.pattern)})
        self.decoder = CausalConv2d(cfg.dim, 2, cfg.decoder_kernel_freq, cfg.decoder_kernel_time)

    def initial_state(self, batch_size, *, device=None, dtype=None):
        weight = self.encoder.weight
        c = self.config
        options = dict(device=weight.device if device is None else device,
                       dtype=weight.dtype if dtype is None else dtype)
        return {"recurrent": torch.zeros(len(c.pattern), 1 if c.temporal_cell == "gru" else 2,
                                         batch_size, c.num_freqs, c.hidden_dim, **options),
                "encoder": torch.zeros(batch_size, 2 * c.num_mics, c.num_freqs,
                                       self.encoder.history, **options),
                "decoder": torch.zeros(batch_size, c.dim, c.num_freqs,
                                       self.decoder.history, **options)}

    def forward(self, x: Tensor, state: Optional[Dict[str, Tensor]] = None):
        c = self.config
        if x.ndim != 5 or x.shape[1:4] != (c.num_mics, 2, c.input_freqs) or x.shape[-1] < 1:
            raise ValueError("输入必须是非空 B,M,2,F,T，M/F 与配置一致")
        if not x.is_floating_point():
            raise ValueError("输入必须是浮点实虚分量张量，不能直接输入 complex")
        reference = x[:, c.reference_mic]
        if self.erb is not None:
            x = self.erb.encode(x)
        b, _, _, f, t = x.shape
        if state is None:
            state = self.initial_state(b, device=x.device, dtype=x.dtype)
        expected = {"recurrent": (len(c.pattern), 1 if c.temporal_cell == "gru" else 2, b, f, c.hidden_dim),
                    "encoder": (b, 2 * c.num_mics, f, self.encoder.history),
                    "decoder": (b, c.dim, f, self.decoder.history)}
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("state 必须包含 recurrent、encoder、decoder 三个张量")
        for key, shape in expected.items():
            value = state[key]
            if not isinstance(value, Tensor) or tuple(value.shape) != shape or value.device != x.device or value.dtype != x.dtype:
                raise ValueError(f"state[{key}] 必须为 {shape} 且与输入 device/dtype 一致")
        z, encoder_cache = self.encoder(x.reshape(b, 2 * c.num_mics, f, t), state["encoder"])
        z = z.permute(0, 3, 2, 1)
        states = []
        for depth, key in enumerate(c.pattern):
            z, next_state = self.blocks[key](z, state["recurrent"][depth])
            states.append(next_state)
        y, decoder_cache = self.decoder(z.permute(0, 3, 2, 1), state["decoder"])
        if self.erb is not None:
            y = self.erb.decode(y)
        if c.output_mode == "residual":
            y = y + reference
        return y, {"recurrent": torch.stack(states), "encoder": encoder_cache, "decoder": decoder_cache}

    def forward_frame(self, x, state=None):
        """单帧接口：输入 B,M,2,F，输出 B,2,F；可用于固定 shape 导出。"""
        if x.ndim != 4:
            raise ValueError("单帧输入必须为 B,M,2,F")
        y, state = self(x.unsqueeze(-1), state)
        return y.squeeze(-1), state

    def parameter_report(self):
        count = lambda module: sum(p.numel() for p in module.parameters())
        per_block = {key: count(value) for key, value in self.blocks.items()}
        outer = count(self.encoder) + count(self.decoder)
        c = self.config
        state_elements = len(c.pattern) * (1 if c.temporal_cell == "gru" else 2) * c.num_freqs * c.hidden_dim
        cache_elements = c.num_freqs * (2 * c.num_mics * self.encoder.history + c.dim * self.decoder.history)
        return {"unique_parameters": count(self), "block_parameters": per_block,
                "fixed_buffer_elements": sum(b.numel() for b in self.buffers()),
                "unshared_equivalent_parameters": outer + sum(per_block[k] for k in c.pattern),
                "depth": len(c.pattern), "recurrent_state_elements_per_sample": state_elements,
                "conv_cache_elements_per_sample": cache_elements,
                "state_elements_per_sample": state_elements + cache_elements,
                "state_fp16_KiB_per_sample": (state_elements + cache_elements) * 2 / 1024}


def main():
    parser = argparse.ArgumentParser(description="构建模型、统计参数并运行随机前向")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--preset")
    parser.add_argument("--experiment")
    parser.add_argument("--all-presets", action="store_true")
    args = parser.parse_args()
    names = [args.preset]
    if args.all_presets:
        with open(args.config, encoding="utf-8") as f:
            names = list(yaml.safe_load(f)["presets"])
    torch.set_num_threads(1)
    for name in names:
        cfg = load_config(args.config, name, args.experiment)
        model = SharedTFEnhancer(cfg).eval()
        with torch.no_grad():
            out, state = model(torch.randn(1, cfg.num_mics, 2, cfg.input_freqs, 3))
        print(json.dumps({"preset": name, "config": asdict(cfg), **model.parameter_report(),
                          "输出形状": list(out.shape), "状态形状": {k: list(v.shape) for k, v in state.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
