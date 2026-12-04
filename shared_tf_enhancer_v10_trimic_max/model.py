"""V10 TriMic-Max：~1.8 MB / ~10 ms 上限模型。

融合四项核心设计：
1. 输入与输出 100% 沿用 V9 TriMic：3 路联合输入 [FF, FB, VPU] + 4–8 kHz 双麦复数加权融合（支持 single_real 消融）。
2. 因果时间卷积 k_t=3（看 t-2, t-1, t，零前视）：默认覆盖 encoder、low_head 与 high_head，
   并支持通过 channel_time_kernel=3 将主干块内 channel[0] 也切换为因果 k_t=3。
3. 低复用扩容：令 dim=hidden_dim=32 去 proj 过渡层，将 ~1.1M 参数投入宽 freq MLP、双点 GlobalConvMixer 与 LowFreqHarmonicHead。
4. 芯片友好默认导出：原生 ONNX GRU（seq_len=1, batch=160，不拆开）+ 置空未用 GRU_Y + opt1/2/3（ERB 零转置、折 scale、freq Gemm）。
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import copy
import json
import math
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
    initial_gain: float = 0.3
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int = 256
    channel_hidden: int = 160
    pattern: str = "ABC"
    use_time_proj: bool = False  # dim == hidden_dim 时默认去 proj，省瘦卷积转格式税
    global_after_blocks: tuple = (0, 2)
    global_proj_dim: int = 16
    global_dim: int = 64
    global_hidden: int = 128
    low_head_freq_rank: int = 256
    low_head_kernel: int = 3
    low_df_order: int = 0          # 0 为纯复谱 Mapping；>0（如 3）启用 0–4 kHz 因果多帧复数 Deep Filter + Mapping 残差
    low_df_mic_indices: tuple = (0, 1)  # low_df_order > 0 时参与低频 Deep Filter 的麦克风通道索引
    encoder_time_kernel: int = 3   # 因果时间核：1 或 3（看 t-2, t-1, t）
    high_encoder_time_kernel: int | None = None  # None 时与 encoder 共享全带；与 encoder_time_kernel 不同时按 4 kHz 拆分为独立低/高频入口
    channel_time_kernel: int = 1   # 块内 channel[0] 因果时间核：1 或 3
    head_time_kernel: int = 3      # low_head.local_conv 因果时间核（也作 high_head 默认值）：1 或 3
    high_head_time_kernel: int | None = None  # None 时沿用 head_time_kernel；可独立为 high_head 设为 3
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int = 6_000_000_000
    max_memory_bytes: int = 1_850_000
    instruction_task_reserve_bytes: int = 319028
    weight_bytes_per_element: int = 1
    dequant_bytes_per_output_channel: int = 8
    bias_bytes_per_element: int = 4
    state_storage: str = "dsp_owned"
    other_runtime_reserve_bytes: int = 0

    def __post_init__(self):
        if isinstance(self.high_mic_indices, list):
            object.__setattr__(self, "high_mic_indices", tuple(self.high_mic_indices))
        if isinstance(self.low_df_mic_indices, list):
            object.__setattr__(self, "low_df_mic_indices", tuple(self.low_df_mic_indices))
        if isinstance(self.global_after_blocks, list):
            object.__setattr__(self, "global_after_blocks", tuple(self.global_after_blocks))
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
        if not self.use_time_proj and self.dim != self.hidden_dim:
            raise ValueError("use_time_proj=False 时要求 dim == hidden_dim")
        if type(self.low_head_kernel) is not int or self.low_head_kernel < 1 or self.low_head_kernel % 2 == 0:
            raise ValueError("low_head_kernel 必须是正奇数")
        if type(self.low_df_order) is not int or self.low_df_order < 0:
            raise ValueError("low_df_order 必须是非负整数")
        if self.low_df_order > 0:
            if (
                len(self.low_df_mic_indices) < 1
                or any(type(i) is not int or not 0 <= i < self.num_mics for i in self.low_df_mic_indices)
                or len(set(self.low_df_mic_indices)) != len(self.low_df_mic_indices)
            ):
                raise ValueError("low_df_order > 0 时须提供非空、互异且合法的 low_df_mic_indices")
        for kt_name in ("encoder_time_kernel", "channel_time_kernel", "head_time_kernel"):
            kt = getattr(self, kt_name)
            if type(kt) is not int or kt < 1:
                raise ValueError(f"{kt_name} 必须是正整数")
        if self.high_encoder_time_kernel is not None:
            if type(self.high_encoder_time_kernel) is not int or self.high_encoder_time_kernel < 1:
                raise ValueError("high_encoder_time_kernel 必须是正整数或 None")
        if self.high_head_time_kernel is not None:
            if type(self.high_head_time_kernel) is not int or self.high_head_time_kernel < 1:
                raise ValueError("high_head_time_kernel 必须是正整数或 None")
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
    for k in ("high_mic_indices", "low_df_mic_indices", "global_after_blocks"):
        if k in data and isinstance(data[k], list):
            data[k] = tuple(data[k])
    return Config(**data)


def _causal_concat_and_next_cache(u: Tensor, cache_flat: Tensor | None, kt: int) -> tuple[Tensor, Tensor | None]:
    """将扁平历史缓存 [B, (kt-1)*C, F, 1] 与当前输入 [B, C, F, T] 拼接为严格因果窗口 [B, C, F, T+kt-1]。

    返回 (win, next_cache_flat)，其中 next_cache_flat 形状恒为 [B, (kt-1)*C, F, 1]。
    """
    if kt <= 1:
        return u, None
    c = u.shape[1]
    hist_frames = torch.split(cache_flat, c, dim=1)  # (kt - 1) 份 [B, C, F, 1]，按 [t-(kt-1), ..., t-1] 排序
    win = torch.cat((*hist_frames, u), dim=-1)
    # 取最后 kt-1 帧拼回通道轴，保证 T=1 与 T>1 严格流式等价
    next_frames = []
    for offset in range(kt - 1, 0, -1):
        if offset == 1:
            next_frames.append(win[..., -1:])
        else:
            next_frames.append(win[..., -offset : -offset + 1])
    return win, torch.cat(next_frames, dim=1)


def _causal_concat_frame(u: Tensor, cache_flat: Tensor | None, kt: int) -> tuple[Tensor, Tensor | None]:
    """T=1 静态单帧导出专用因果拼接，避免负索引 Slice 产生的复杂形状图。"""
    if kt <= 1:
        return u, None
    c = u.shape[1]
    hist_frames = torch.split(cache_flat, c, dim=1)
    win = torch.cat((*hist_frames, u), dim=-1)  # [1, C, F, kt]
    next_frames = list(hist_frames[1:]) + [u]
    return win, torch.cat(next_frames, dim=1)


class Block(nn.Module):
    """V10 时频块：频率 MLP -> 通道 MLP（可选因果 k_t=3）-> 逐频原生时间 GRU（可选去 proj）。"""

    def __init__(self, c: Config):
        super().__init__()
        self.scale = c.residual_scale
        self.ch_kt = c.channel_time_kernel
        self.use_time_proj = c.use_time_proj
        self.freq = nn.Sequential(
            nn.Conv2d(c.num_freqs, c.freq_rank, 1),
            nn.BatchNorm2d(c.freq_rank, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.freq_rank, c.num_freqs, 1),
            nn.BatchNorm2d(c.num_freqs, eps=c.norm_eps),
        )
        self.channel = nn.Sequential(
            nn.Conv2d(c.dim, c.channel_hidden, (1, c.channel_time_kernel)),
            nn.BatchNorm2d(c.channel_hidden, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.channel_hidden, c.dim, 1),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
        )
        self.time_norm = nn.BatchNorm2d(c.dim, eps=c.norm_eps)
        self.gru = nn.GRU(c.dim, c.hidden_dim, batch_first=True)
        self.proj = nn.Conv2d(c.hidden_dim, c.dim, 1) if c.use_time_proj else None

    def forward(self, z: Tensor, h: Tensor, ch_cache: Tensor | None = None):
        z = z + self.scale * self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        ch_in, next_ch_cache = _causal_concat_and_next_cache(z, ch_cache, self.ch_kt)
        z = z + self.scale * self.channel(ch_in)
        b, d, f, t = z.shape
        v = self.time_norm(z)
        v, h = self.gru(
            v.permute(0, 2, 3, 1).reshape(b * f, t, d),
            h[..., 0].permute(0, 2, 1).reshape(1, b * f, -1),
        )
        v = v.reshape(b, f, t, -1).permute(0, 3, 1, 2)
        h = h[0].reshape(b, f, -1).permute(0, 2, 1).unsqueeze(-1)
        if self.proj is not None:
            z = z + self.scale * self.proj(v)
        else:
            z = z + v
        return z, h, next_ch_cache

    def frame_native_gru(self, z: Tensor, h0: Tensor, ch_cache: Tensor | None = None, use_freq_gemm: bool = True):
        """单帧静态前向：原生 ONNX GRU（seq_len=1, batch=F）+ 可选 opt3 freq Gemm + 因果 ch_cache。"""
        if use_freq_gemm:
            _, d, f, _ = z.shape
            c1, c2 = self.freq[0], self.freq[3]
            zf = z.reshape(d, f)
            zf = F.relu(F.linear(zf, c1.weight[:, :, 0, 0], c1.bias))
            zf = F.linear(zf, c2.weight[:, :, 0, 0], c2.bias).reshape(1, d, f, 1)
            z = z + zf if self.scale == 1.0 else z + self.scale * zf
        else:
            zf = self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            z = z + zf if self.scale == 1.0 else z + self.scale * zf
        ch_in, next_ch_cache = _causal_concat_frame(z, ch_cache, self.ch_kt)
        zc = self.channel(ch_in)
        z = z + zc if self.scale == 1.0 else z + self.scale * zc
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
        if self.proj is not None:
            zp = self.proj(new_h)
            z = z + zp if self.scale == 1.0 else z + self.scale * zp
        else:
            z = z + new_h
        return z, new_h, next_ch_cache


class GlobalConvMixer(nn.Module):
    """纯 1x1 Conv 全带通道x频率联合混合器（r=1，零 GRU，零新增状态，全部 BN 可折叠）。"""

    def __init__(self, c: Config):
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

    def forward(self, z: Tensor) -> Tensor:
        b, _, f, t = z.shape
        g = self.proj_in(z)
        g = g.reshape(b, self.flat_dim, 1, t)
        g = self.mlp(g)
        g = g.reshape(b, self.proj_dim, f, t)
        out = self.proj_out(g)
        return z + out if self.scale == 1.0 else z + self.scale * out


class LowFreqHarmonicHead(nn.Module):
    """0–4 kHz（低 128 点）专属谐波精修与复谱输出头，支持因果 k_t=3 局部时频卷积。"""

    def __init__(self, c: Config):
        super().__init__()
        self.scale = c.residual_scale
        self.kt = c.head_time_kernel
        self.freq_refine = nn.Sequential(
            nn.Conv2d(c.low_bins, c.low_head_freq_rank, 1),
            nn.BatchNorm2d(c.low_head_freq_rank, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.low_head_freq_rank, c.low_bins, 1),
            nn.BatchNorm2d(c.low_bins, eps=c.norm_eps),
        )
        pad_f = c.low_head_kernel // 2
        self.local_conv = nn.Sequential(
            nn.Conv2d(c.dim, c.dim, (c.low_head_kernel, c.head_time_kernel), padding=(pad_f, 0)),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
            nn.ReLU(),
        )
        self.df_order = c.low_df_order
        self.df_num_mics = len(c.low_df_mic_indices) if c.low_df_order > 0 else 0
        self.df_taps = self.df_order * self.df_num_mics
        out_channels = 2 * self.df_taps + 2
        self.out = nn.Conv2d(c.dim, out_channels, (3, 1), padding=(1, 0))
        nn.init.normal_(self.out.weight, std=1e-3)
        with torch.no_grad():
            self.out.bias.zero_()
            if c.low_df_order > 0:
                # 当前帧默认优先给 FB(1) 实部抽头温和初值（若无 FB 则取参考麦或首路），便于稳健起步
                if 1 in c.low_df_mic_indices:
                    init_mic_pos = c.low_df_mic_indices.index(1)
                elif c.reference_mic in c.low_df_mic_indices:
                    init_mic_pos = c.low_df_mic_indices.index(c.reference_mic)
                else:
                    init_mic_pos = 0
                cur_tap_idx = (c.low_df_order - 1) * self.df_num_mics + init_mic_pos
                self.out.bias[cur_tap_idx].fill_(c.initial_gain)

    def forward(self, z_low: Tensor, cache_low: Tensor | None = None, use_freq_gemm: bool = False, single_frame: bool = False):
        if use_freq_gemm:
            _, d, f, _ = z_low.shape
            c1, c2 = self.freq_refine[0], self.freq_refine[3]
            zf = z_low.reshape(d, f)
            zf = F.relu(F.linear(zf, c1.weight[:, :, 0, 0], c1.bias))
            zf = F.linear(zf, c2.weight[:, :, 0, 0], c2.bias).reshape(1, d, f, 1)
            z_low = z_low + zf if self.scale == 1.0 else z_low + self.scale * zf
        else:
            zf = self.freq_refine(z_low.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            z_low = z_low + zf if self.scale == 1.0 else z_low + self.scale * zf
        if single_frame:
            lc_in, next_cache = _causal_concat_frame(z_low, cache_low, self.kt)
        else:
            lc_in, next_cache = _causal_concat_and_next_cache(z_low, cache_low, self.kt)
        zc = self.local_conv(lc_in)
        z_low = z_low + zc if self.scale == 1.0 else z_low + self.scale * zc
        return self.out(z_low), next_cache


class SharedTFEnhancerV10TriMicMax(nn.Module):
    """V10 TriMic-Max：输入 [B,M,2,256,T]（默认 [FF, FB, VPU]），输出 [B,2,256,T] 与单一状态张量。

    单一状态张量沿通道轴按固定段拼接，高度统一为 num_freqs=160：
      [GRU states (depth*H) | encoder cache ((kt_enc-1)*2M) | block ch caches (depth*(kt_ch-1)*C) | head cache ((kt_head-1)*C)]
    其中 head cache 在频轴上拼接 low_head(128) 与 high_head(32)，恰好无浪费填满 160 频点。
    """

    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        self.erb = ERBTransform(output_freqs=c.num_freqs, low_bins=c.low_bins)
        self.high_encoder_kt = (
            c.high_encoder_time_kernel if c.high_encoder_time_kernel is not None else c.encoder_time_kernel
        )
        self.split_encoder = self.high_encoder_kt != c.encoder_time_kernel
        self.encoder = nn.Conv2d(2 * c.num_mics, c.dim, (3, c.encoder_time_kernel), padding=(1, 0))
        self.high_encoder = (
            nn.Conv2d(2 * c.num_mics, c.dim, (3, self.high_encoder_kt), padding=(1, 0))
            if self.split_encoder
            else None
        )
        self.blocks = nn.ModuleDict({k: Block(c) for k in dict.fromkeys(c.pattern)})
        self.global_mixers = nn.ModuleDict({str(i): GlobalConvMixer(c) for i in c.global_after_blocks})
        self.low_head = LowFreqHarmonicHead(c)
        self.high_head_kt = c.high_head_time_kernel if c.high_head_time_kernel is not None else c.head_time_kernel
        high_out_channels = 4 if c.high_fusion_mode == "dual_complex" else 1
        self.high_head = nn.Conv2d(c.dim, high_out_channels, (3, self.high_head_kt), padding=(1, 0))
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.high_head.bias.zero_()
            if c.high_fusion_mode == "dual_complex":
                if c.reference_mic == c.high_mic_indices[1]:
                    self.high_head.bias[2].fill_(c.initial_gain)
                else:
                    self.high_head.bias[0].fill_(c.initial_gain)
            else:
                self.high_head.bias.fill_(c.initial_gain)

    def _use_compact_high_enc_cache(self) -> bool:
        c = self.config
        return (
            self.split_encoder
            and c.encoder_time_kernel == 1
            and self.high_encoder_kt > 1
            and (c.num_freqs % c.high_bands == 0)
        )

    def _use_compact_high_cache(self) -> bool:
        c = self.config
        return c.head_time_kernel == 1 and self.high_head_kt > 1 and (c.num_freqs % c.high_bands == 0)

    def state_layout(self) -> dict[str, int]:
        """返回单一状态张量中各逻辑段的通道数。"""
        c = self.config
        depth = len(c.pattern)
        if self._use_compact_high_enc_cache():
            need_enc = (self.high_encoder_kt - 1) * (2 * c.num_mics)
            enc_ch = math.ceil(need_enc * c.high_bands / c.num_freqs)
        else:
            enc_ch = (max(c.encoder_time_kernel, self.high_encoder_kt) - 1) * (2 * c.num_mics)
        if self._use_compact_high_cache():
            need_ch = (self.high_head_kt - 1) * c.dim
            head_ch = math.ceil(need_ch * c.high_bands / c.num_freqs)
        else:
            head_ch = (max(c.head_time_kernel, self.high_head_kt) - 1) * c.dim
        layout = {
            "gru": depth * c.hidden_dim,
            "encoder": enc_ch,
            "channel": depth * (c.channel_time_kernel - 1) * c.dim,
            "head": head_ch,
        }
        if c.low_df_order > 1:
            layout["low_df"] = (c.low_df_order - 1) * (2 * len(c.low_df_mic_indices))
        return layout

    def total_state_channels(self) -> int:
        return sum(self.state_layout().values())

    def initial_state(self, batch_size: int = 1) -> Tensor:
        c = self.config
        return self.encoder.weight.new_zeros(batch_size, self.total_state_channels(), c.num_freqs, 1)

    def split_state_dict(self, state: Tensor) -> dict[str, Tensor | None]:
        layout = self.state_layout()
        sizes = [v for v in layout.values() if v > 0]
        names = [k for k, v in layout.items() if v > 0]
        parts = torch.split(state, sizes, dim=1) if len(sizes) > 1 else (state,)
        return dict(zip(names, parts))

    def split_state_sections(self, state: Tensor):
        mapping = self.split_state_dict(state)
        return (
            mapping.get("gru"),
            mapping.get("encoder"),
            mapping.get("channel"),
            mapping.get("head"),
        )

    def encode_features(self, erb_x: Tensor, enc_cache: Tensor | None = None, single_frame: bool = False):
        c = self.config
        concat_fn = _causal_concat_frame if single_frame else _causal_concat_and_next_cache
        if not self.split_encoder:
            enc_in, next_enc_cache = concat_fn(erb_x, enc_cache, c.encoder_time_kernel)
            return self.encoder(enc_in), next_enc_cache

        low = c.low_bins
        in_ch = 2 * c.num_mics
        low_ch = (c.encoder_time_kernel - 1) * in_ch
        high_ch = (self.high_encoder_kt - 1) * in_ch
        compact = self._use_compact_high_enc_cache()
        if enc_cache is None:
            cache_low, cache_high = None, None
        elif compact:
            b = enc_cache.shape[0]
            ratio = c.num_freqs // c.high_bands
            cache_low = None
            cache_high = enc_cache.reshape(b, enc_cache.shape[1] * ratio, c.high_bands, 1)[:, :high_ch, :, :]
        else:
            cache_low = enc_cache[:, :low_ch, :low, :] if low_ch > 0 else None
            cache_high = enc_cache[:, :high_ch, low:, :] if high_ch > 0 else None

        in_low, next_low = concat_fn(erb_x[:, :, :low, :], cache_low, c.encoder_time_kernel)
        in_high, next_high = concat_fn(erb_x[:, :, low:, :], cache_high, self.high_encoder_kt)
        z = torch.cat((self.encoder(in_low), self.high_encoder(in_high)), dim=2)

        if compact:
            b = next_high.shape[0]
            ratio = c.num_freqs // c.high_bands
            packed_ch = self.state_layout()["encoder"]
            pad_ch = packed_ch * ratio - high_ch
            if pad_ch > 0:
                pad = next_high.new_zeros(b, pad_ch, c.high_bands, 1)
                packed = torch.cat((next_high, pad), dim=1)
            else:
                packed = next_high
            next_enc_cache = packed.reshape(b, packed_ch, c.num_freqs, 1)
        elif next_low is not None and next_high is not None:
            enc_ch = self.state_layout()["encoder"]
            b = next_low.shape[0]
            if next_low.shape[1] < enc_ch:
                next_low = torch.cat((next_low, next_low.new_zeros(b, enc_ch - next_low.shape[1], low, 1)), dim=1)
            if next_high.shape[1] < enc_ch:
                next_high = torch.cat(
                    (next_high, next_high.new_zeros(b, enc_ch - next_high.shape[1], c.high_bands, 1)), dim=1
                )
            next_enc_cache = torch.cat((next_low, next_high), dim=2)
        elif next_low is not None:
            b = next_low.shape[0]
            next_enc_cache = torch.cat((next_low, next_low.new_zeros(b, next_low.shape[1], c.high_bands, 1)), dim=2)
        elif next_high is not None:
            b = next_high.shape[0]
            next_enc_cache = torch.cat((next_high.new_zeros(b, next_high.shape[1], low, 1), next_high), dim=2)
        else:
            next_enc_cache = None
        return z, next_enc_cache

    def expand_high_gain(self, band_gain: Tensor) -> Tensor:
        if band_gain.shape[-1] == 1:
            lead, bands = band_gain.shape[:-2], band_gain.shape[-2]
            return F.linear(band_gain.reshape(-1, bands), self.erb.synthesis_matrix).reshape(*lead, -1, 1)
        return F.linear(band_gain.transpose(-1, -2), self.erb.synthesis_matrix).transpose(-1, -2)

    def _apply_low_deep_filter(
        self,
        low_params: Tensor,
        low_df_x: Tensor,
        low_df_cache: Tensor | None,
        single_frame: bool = False,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """0–4 kHz 因果多帧复数 Deep Filter + Mapping 残差（纯 Split/Mul/Sub/Add，零 ReduceSum/Pad）。"""
        c = self.config
        order = c.low_df_order
        m_df = len(c.low_df_mic_indices)
        k_taps = order * m_df
        low = c.low_bins
        b, _, _, t = low_params.shape
        concat_fn = _causal_concat_frame if single_frame else _causal_concat_and_next_cache

        cache_128 = low_df_cache[:, :, :low, :] if low_df_cache is not None else None
        win, next_cache_128 = concat_fn(low_df_x, cache_128, order)
        win_re, win_im = torch.split(win, m_df, dim=1)  # 各 [B, M_df, 128, T + order - 1]
        if single_frame:
            x_re = win_re.permute(0, 3, 1, 2).reshape(b, k_taps, low, 1)
            x_im = win_im.permute(0, 3, 1, 2).reshape(b, k_taps, low, 1)
        else:
            x_re = torch.cat([win_re[..., idx : idx + t] for idx in range(order)], dim=1)
            x_im = torch.cat([win_im[..., idx : idx + t] for idx in range(order)], dim=1)

        w_re, w_im, r_map = torch.split(low_params, [k_taps, k_taps, 2], dim=1)
        t_re = w_re * x_re - w_im * x_im
        t_im = w_re * x_im + w_im * x_re
        taps_ri = torch.cat((t_re, t_im), dim=2)  # [B, K, 256, T]
        parts = torch.split(taps_ri, 1, dim=1)
        acc = parts[0]
        for p in parts[1:]:
            acc = acc + p
        df_out = acc.reshape(b, 2, low, t)
        low_spectrum = df_out + r_map

        if next_cache_128 is not None:
            pad_hi = next_cache_128.new_zeros(b, next_cache_128.shape[1], c.high_bands, 1)
            next_df_cache = torch.cat((next_cache_128, pad_hi), dim=2)
        else:
            next_df_cache = None
        return low_spectrum, next_df_cache, r_map

    def output_spectrum(
        self,
        z: Tensor,
        high_refs: tuple[Tensor, ...],
        head_cache: Tensor | None = None,
        use_freq_gemm: bool = False,
        single_frame: bool = False,
        low_df_x: Tensor | None = None,
        low_df_cache: Tensor | None = None,
    ):
        c = self.config
        low = c.low_bins
        low_ch = (c.head_time_kernel - 1) * c.dim
        high_ch = (self.high_head_kt - 1) * c.dim
        compact_high = self._use_compact_high_cache()
        if head_cache is None:
            cache_low, cache_high = None, None
        elif compact_high:
            b = head_cache.shape[0]
            ratio = c.num_freqs // c.high_bands
            cache_low = None
            cache_high = head_cache.reshape(b, head_cache.shape[1] * ratio, c.high_bands, 1)[:, :high_ch, :, :]
        else:
            cache_low = head_cache[:, :low_ch, :low, :] if low_ch > 0 else None
            cache_high = head_cache[:, :high_ch, low:, :] if high_ch > 0 else None

        low_raw, next_cache_low = self.low_head(
            z[:, :, :low], cache_low, use_freq_gemm=use_freq_gemm, single_frame=single_frame
        )
        if c.low_df_order > 0:
            low_spectrum, next_df_cache, low_df_residual = self._apply_low_deep_filter(
                low_raw, low_df_x, low_df_cache, single_frame=single_frame
            )
        else:
            low_spectrum, next_df_cache, low_df_residual = low_raw, None, None
        if single_frame:
            hh_in, next_cache_high = _causal_concat_frame(z[:, :, low:], cache_high, self.high_head_kt)
        else:
            hh_in, next_cache_high = _causal_concat_and_next_cache(z[:, :, low:], cache_high, self.high_head_kt)
        band_gain = self.high_head(hh_in)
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

        if compact_high:
            b = next_cache_high.shape[0]
            ratio = c.num_freqs // c.high_bands
            packed_ch = self.state_layout()["head"]
            pad_ch = packed_ch * ratio - high_ch
            if pad_ch > 0:
                pad = next_cache_high.new_zeros(b, pad_ch, c.high_bands, 1)
                packed = torch.cat((next_cache_high, pad), dim=1)
            else:
                packed = next_cache_high
            next_head_cache = packed.reshape(b, packed_ch, c.num_freqs, 1)
        elif next_cache_low is not None and next_cache_high is not None:
            head_ch = self.state_layout()["head"]
            b = next_cache_low.shape[0]
            if next_cache_low.shape[1] < head_ch:
                next_cache_low = torch.cat(
                    (next_cache_low, next_cache_low.new_zeros(b, head_ch - next_cache_low.shape[1], low, 1)), dim=1
                )
            if next_cache_high.shape[1] < head_ch:
                next_cache_high = torch.cat(
                    (next_cache_high, next_cache_high.new_zeros(b, head_ch - next_cache_high.shape[1], c.high_bands, 1)),
                    dim=1,
                )
            next_head_cache = torch.cat((next_cache_low, next_cache_high), dim=2)
        elif next_cache_low is not None:
            b = next_cache_low.shape[0]
            pad_hi = next_cache_low.new_zeros(b, next_cache_low.shape[1], c.high_bands, 1)
            next_head_cache = torch.cat((next_cache_low, pad_hi), dim=2)
        elif next_cache_high is not None:
            b = next_cache_high.shape[0]
            pad_lo = next_cache_high.new_zeros(b, next_cache_high.shape[1], low, 1)
            next_head_cache = torch.cat((pad_lo, next_cache_high), dim=2)
        else:
            next_head_cache = None
        aux = {"low_spectrum": low_spectrum, "high_gain": high_gain}
        if low_df_residual is not None:
            aux["low_df_residual"] = low_df_residual
        return output, next_head_cache, next_df_cache, aux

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

    def forward(self, x: Tensor, states: Tensor | None = None, return_aux: bool = False):
        c = self.config
        if x.ndim != 5 or tuple(x.shape[1:4]) != (c.num_mics, 2, 256) or x.shape[-1] < 1:
            raise ValueError("输入必须是 B,M,2,256,T，T 非空")
        if not x.is_floating_point():
            raise ValueError("输入应是浮点实虚分量张量")
        b, _, _, _, t = x.shape
        state = self.initial_state(b) if states is None else states
        expected = (b, self.total_state_channels(), c.num_freqs, 1)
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

        state_map = self.split_state_dict(state)
        gru_state = state_map.get("gru")
        enc_cache = state_map.get("encoder")
        ch_cache_all = state_map.get("channel")
        head_cache = state_map.get("head")
        low_df_cache = state_map.get("low_df")
        if c.low_df_order > 0:
            low = c.low_bins
            df_re = torch.cat([x[:, i, 0:1, :low, :] for i in c.low_df_mic_indices], dim=1)
            df_im = torch.cat([x[:, i, 1:2, :low, :] for i in c.low_df_mic_indices], dim=1)
            low_df_x = torch.cat((df_re, df_im), dim=1)
        else:
            low_df_x = None
        erb_x = self.erb.encode(x.reshape(b, 2 * c.num_mics, 256, t))
        z, next_enc_cache = self.encode_features(erb_x, enc_cache, single_frame=False)

        gru_parts = torch.split(gru_state, c.hidden_dim, dim=1)
        if ch_cache_all is not None:
            per_blk_ch = (c.channel_time_kernel - 1) * c.dim
            ch_parts = torch.split(ch_cache_all, per_blk_ch, dim=1)
        else:
            ch_parts = [None] * len(c.pattern)

        out_gru, out_ch = [], []
        for idx, (key, h_part, ch_part) in enumerate(zip(c.pattern, gru_parts, ch_parts)):
            z, h_next, ch_next = self.blocks[key](z, h_part, ch_part)
            out_gru.append(h_next)
            if ch_next is not None:
                out_ch.append(ch_next)
            tag = str(idx)
            if tag in self.global_mixers:
                z = self.global_mixers[tag](z)

        y, next_head_cache, next_df_cache, aux = self.output_spectrum(
            z, high_refs, head_cache, low_df_x=low_df_x, low_df_cache=low_df_cache
        )
        next_parts = [torch.cat(out_gru, dim=1)]
        if next_enc_cache is not None:
            next_parts.append(next_enc_cache)
        if out_ch:
            next_parts.append(torch.cat(out_ch, dim=1))
        if next_head_cache is not None:
            next_parts.append(next_head_cache)
        if next_df_cache is not None:
            next_parts.append(next_df_cache)
        next_state = torch.cat(next_parts, dim=1)
        return (y, next_state, aux) if return_aux else (y, next_state)

    def forward_spec_ri(self, spec_ri: Tensor, states: Tensor | None = None, return_aux: bool = False):
        """兼容训练布局 B,M,257,T,2；丢弃 DC，保留 Nyquist。"""
        if spec_ri.ndim != 5 or spec_ri.shape[2] != 257 or spec_ri.shape[-1] != 2:
            raise ValueError("输入必须是 B,M,257,T,2")
        return self(spec_ri[:, :, 1:, :, :].permute(0, 1, 4, 2, 3), states, return_aux=return_aux)


class FrameExport(nn.Module):
    """固定 B=1/T=1 单帧部署图：2 入 2 出，默认原生 GRU + opt1/2/3（零转置 Gemm）。"""

    def __init__(self, model: SharedTFEnhancerV10TriMicMax, use_freq_gemm: bool = True):
        super().__init__()
        if model.training or any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
            raise ValueError("部署适配器仅接受 eval 且已折叠 BN 的模型")
        self.model = model
        self.use_freq_gemm = bool(use_freq_gemm)

    def forward(self, x: Tensor, state: Tensor):
        m = self.model
        c = m.config
        if c.high_fusion_mode == "dual_complex":
            i0, i1 = c.high_mic_indices
            high_refs = (x[:, 2 * i0 : 2 * i0 + 2], x[:, 2 * i1 : 2 * i1 + 2])
        else:
            r = c.reference_mic
            high_refs = (x[:, 2 * r : 2 * r + 2],)

        state_map = m.split_state_dict(state)
        gru_state = state_map.get("gru")
        enc_cache = state_map.get("encoder")
        ch_cache_all = state_map.get("channel")
        head_cache = state_map.get("head")
        low_df_cache = state_map.get("low_df")
        if c.low_df_order > 0:
            low = c.low_bins
            df_re = torch.cat([x[:, 2 * i : 2 * i + 1, :low, :] for i in c.low_df_mic_indices], dim=1)
            df_im = torch.cat([x[:, 2 * i + 1 : 2 * i + 2, :low, :] for i in c.low_df_mic_indices], dim=1)
            low_df_x = torch.cat((df_re, df_im), dim=1)
        else:
            low_df_x = None
        erb_x = m.erb.encode(x)
        z, next_enc_cache = m.encode_features(erb_x, enc_cache, single_frame=True)

        depth = len(c.pattern)
        h_list = gru_state.reshape(depth, c.hidden_dim, c.num_freqs).transpose(1, 2).split(1, dim=0)
        if ch_cache_all is not None:
            per_blk_ch = (c.channel_time_kernel - 1) * c.dim
            ch_parts = torch.split(ch_cache_all, per_blk_ch, dim=1)
        else:
            ch_parts = [None] * depth

        out_gru, out_ch = [], []
        for idx, (key, h0, ch_part) in enumerate(zip(c.pattern, h_list, ch_parts)):
            z, h_next, ch_next = m.blocks[key].frame_native_gru(
                z, h0, ch_part, use_freq_gemm=self.use_freq_gemm
            )
            out_gru.append(h_next)
            if ch_next is not None:
                out_ch.append(ch_next)
            tag = str(idx)
            if tag in m.global_mixers:
                z = m.global_mixers[tag](z)

        y, next_head_cache, next_df_cache, _ = m.output_spectrum(
            z,
            high_refs,
            head_cache,
            use_freq_gemm=self.use_freq_gemm,
            single_frame=True,
            low_df_x=low_df_x,
            low_df_cache=low_df_cache,
        )
        next_parts = [torch.cat(out_gru, dim=1)]
        if next_enc_cache is not None:
            next_parts.append(next_enc_cache)
        if out_ch:
            next_parts.append(torch.cat(out_ch, dim=1))
        if next_head_cache is not None:
            next_parts.append(next_head_cache)
        if next_df_cache is not None:
            next_parts.append(next_df_cache)
        return y, torch.cat(next_parts, dim=1)


def _fuse_seq_conv_bn(seq: nn.Sequential) -> None:
    for i in range(len(seq) - 1):
        if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
            seq[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(seq[i], seq[i + 1])
            seq[i + 1] = nn.Identity()


def _scale_conv(conv: nn.Conv2d, s: float) -> None:
    with torch.no_grad():
        conv.weight.mul_(s)
        if conv.bias is not None:
            conv.bias.mul_(s)


def fold_bn(model: SharedTFEnhancerV10TriMicMax, fold_scale: bool = False) -> SharedTFEnhancerV10TriMicMax:
    """折叠全网所有 BN；fold_scale=True 时同步折叠全部 residual_scale（opt2），实现零残差 Mul。"""
    if model.training:
        raise ValueError("BN 折叠前必须 eval")
    result = copy.deepcopy(model)
    for block in result.blocks.values():
        _fuse_seq_conv_bn(block.freq)
        _fuse_seq_conv_bn(block.channel)
        bn = block.time_norm
        if isinstance(bn, nn.BatchNorm2d):
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shift = bn.bias - scale * bn.running_mean
            with torch.no_grad():
                weight = block.gru.weight_ih_l0
                block.gru.bias_ih_l0 += weight @ shift
                weight.mul_(scale)
            block.time_norm = nn.Identity()
        if fold_scale and block.scale != 1.0:
            s = block.scale
            _scale_conv(block.freq[3], s)
            _scale_conv(block.channel[3], s)
            if block.proj is not None:
                _scale_conv(block.proj, s)
            block.scale = 1.0
    for mixer in result.global_mixers.values():
        _fuse_seq_conv_bn(mixer.proj_in)
        _fuse_seq_conv_bn(mixer.mlp)
        _fuse_seq_conv_bn(mixer.proj_out)
        if fold_scale and mixer.scale != 1.0:
            _scale_conv(mixer.proj_out[0], mixer.scale)
            mixer.scale = 1.0
    lh = result.low_head
    _fuse_seq_conv_bn(lh.freq_refine)
    _fuse_seq_conv_bn(lh.local_conv)
    if fold_scale and lh.scale != 1.0:
        _scale_conv(lh.freq_refine[3], lh.scale)
        _scale_conv(lh.local_conv[0], lh.scale)
        lh.scale = 1.0
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="构建 V10TriMicMax 默认配置")
    p.add_argument("--config")
    args = p.parse_args()
    m = SharedTFEnhancerV10TriMicMax(load_config(args.config)).eval()
    print(
        json.dumps(
            {
                "配置": asdict(m.config),
                "唯一训练参数": sum(x.numel() for x in m.parameters()),
                "折叠后参数": sum(x.numel() for x in fold_bn(m).parameters()),
                "状态分段通道": m.state_layout(),
                "总状态通道": m.total_state_channels(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
