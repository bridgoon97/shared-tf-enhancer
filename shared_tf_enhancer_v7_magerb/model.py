"""V7MagERB：0–4 kHz 复谱 mapping + 4–8 kHz 幅度 ERB 输入，支持高频实数 mask 与高频幅度 mapping 双模式。

输入契约（与 DSP 前端对齐，NPU 图内零 Sqrt / Div）：
- low_spec:       [B, 2*M, 128, T]  — 0–4 kHz 各麦复谱 [re0, im0, re1, im1, ...]
- high_mag:       [B, K,   128, T]  — 4–8 kHz 气导麦（mag_mic_indices）逐 bin 非负幅值
- high_ref_phase: [B, 2,   128, T]  — 4–8 kHz 参考麦（reference_mic）单位相位 [cos, sin]

输出契约（两种高频模式共用同一重合成公式 Y_high = A_high * high_ref_phase）：
- high_output_mode == "mag_mask"：
    band_gain = high_head(z_high) -> high_gain = decode_high(band_gain)
    high_mag_out = ref_high_mag * high_gain（实增益直接拍在参考麦幅值上）
    high_spec = high_mag_out * high_ref_phase
- high_output_mode == "mag_map"：
    band_mag = ReLU(high_head(z_high)) -> high_mag_out = decode_high(band_mag)
    high_spec = high_mag_out * high_ref_phase（直接预测非负高频幅度 + 参考麦单位相位）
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


# DSP 经典定点幅值近似系数（alpha-max + beta-min，最大相对误差约 3.96%，零乘法溢出、零 Sqrt）
ALPHA_MAX_COEFF = 0.96043387010342
BETA_MIN_COEFF = 0.397824734759316


def compute_high_mag_and_phase(
    x_high_ri: Tensor,
    mag_mic_indices: tuple[int, ...],
    reference_mic: int,
    mode: str = "exact",
    eps: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """在图外/DSP 侧由 4–8 kHz 复谱 [B, M, 2, 128, T] 计算气导麦幅值与参考麦单位相位。

    参数：
        x_high_ri: [B, M, 2, F_high, T] 复谱实虚分量。
        mag_mic_indices: 需算幅值的气导麦索引（如 2ch 用 (0,)，3ch 用 (0, 1)）。
        reference_mic: 参考麦索引（须包含在 mag_mic_indices 内）。
        mode: "exact" 使用精确 sqrt；"alpha_beta" 使用 DSP 定点近似幅值。
    返回：
        high_mag:       [B, K, F_high, T] 非负幅值。
        high_ref_phase: [B, 2, F_high, T] 参考麦单位相位 [cos, sin]（零输入处精确返回 0）。
    """
    if x_high_ri.ndim != 5 or x_high_ri.shape[2] != 2:
        raise ValueError("x_high_ri 形状必须为 [B, M, 2, F_high, T]")
    if len(mag_mic_indices) < 1 or reference_mic not in mag_mic_indices:
        raise ValueError("mag_mic_indices 须非空且包含 reference_mic")
    sel = x_high_ri[:, list(mag_mic_indices)]  # [B, K, 2, F_high, T]
    re, im = sel[:, :, 0], sel[:, :, 1]
    if mode == "exact":
        denom_all = torch.sqrt(re.square() + im.square() + eps)
        high_mag = denom_all - math.sqrt(eps)
    elif mode == "alpha_beta":
        abs_re, abs_im = re.abs(), im.abs()
        hi = torch.maximum(abs_re, abs_im)
        lo = torch.minimum(abs_re, abs_im)
        high_mag = ALPHA_MAX_COEFF * hi + BETA_MIN_COEFF * lo
    else:
        raise ValueError(f"不支持的幅值计算模式: {mode}，仅支持 'exact' 或 'alpha_beta'")

    ref_ri = x_high_ri[:, reference_mic]  # [B, 2, F_high, T]
    ref_denom = torch.sqrt(ref_ri[:, 0].square() + ref_ri[:, 1].square() + eps).unsqueeze(1)
    high_ref_phase = ref_ri / ref_denom
    return high_mag, high_ref_phase


def split_spec_to_inputs(
    x_ri: Tensor,
    mag_mic_indices: tuple[int, ...],
    reference_mic: int,
    low_bins: int = 128,
    mode: str = "exact",
    eps: float = 1e-12,
) -> tuple[Tensor, Tensor, Tensor]:
    """将完整复谱 [B, M, 2, 256, T] 转为模型三段分频输入 (low_spec, high_mag, high_ref_phase)。"""
    if x_ri.ndim != 5 or x_ri.shape[2] != 2 or x_ri.shape[3] != 256:
        raise ValueError("x_ri 形状必须为 [B, M, 2, 256, T]")
    b, m, _, _, frames = x_ri.shape
    low_spec = x_ri[:, :, :, :low_bins, :].reshape(b, 2 * m, low_bins, frames)
    high_mag, high_ref_phase = compute_high_mag_and_phase(
        x_ri[:, :, :, low_bins:, :],
        mag_mic_indices=mag_mic_indices,
        reference_mic=reference_mic,
        mode=mode,
        eps=eps,
    )
    return low_spec, high_mag, high_ref_phase


@dataclass(frozen=True)
class Config:
    num_mics: int = 2
    reference_mic: int = 0
    mag_mic_indices: tuple[int, ...] = (0,)
    high_output_mode: str = "mag_mask"  # "mag_mask" 或 "mag_map"
    crossover_hz: int = 4000            # 支持 4000 (low_bins=128) 或 5000 (low_bins=160)
    low_bins: int | None = None         # None 时由 crossover_hz 自动推导：4000->128，5000->160
    high_bands: int | None = None       # None 时自动推导：4000->32，5000->16（可显式设 16/32）
    num_freqs: int | None = None        # None 时自动推导为 low_bins + high_bands
    initial_gain: float = 0.3  # mag_mask 为初始增益(0.3)；mag_map 为初始小正幅度偏置(如 0.05)
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int | None = None        # None 时自动对齐 num_freqs
    channel_hidden: int = 192
    pattern: str = "ABCD"
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int = 6_000_000_000
    max_memory_bytes: int = 1_000_000
    instruction_task_reserve_bytes: int = 319028
    weight_bytes_per_element: int = 1
    dequant_bytes_per_output_channel: int = 8
    bias_bytes_per_element: int = 4
    state_storage: str = "dsp_owned"
    other_runtime_reserve_bytes: int = 0

    @property
    def num_mag_mics(self) -> int:
        return len(self.mag_mic_indices)

    @property
    def ref_mag_pos(self) -> int:
        return self.mag_mic_indices.index(self.reference_mic)

    @property
    def high_bins(self) -> int:
        return 256 - self.low_bins

    def __post_init__(self):
        if self.num_mics not in (2, 3) or not 0 <= self.reference_mic < self.num_mics:
            raise ValueError("输入必须为 2/3 路，参考通道须有效")
        if isinstance(self.mag_mic_indices, list):
            object.__setattr__(self, "mag_mic_indices", tuple(self.mag_mic_indices))
        if (
            not isinstance(self.mag_mic_indices, tuple)
            or len(self.mag_mic_indices) < 1
            or any(type(i) is not int or not 0 <= i < self.num_mics for i in self.mag_mic_indices)
            or len(set(self.mag_mic_indices)) != len(self.mag_mic_indices)
        ):
            raise ValueError("mag_mic_indices 须为非空、无重复的有效通道索引元组")
        if self.reference_mic not in self.mag_mic_indices:
            raise ValueError("reference_mic 必须包含在 mag_mic_indices 中（高频重构依赖参考麦幅值）")
        if self.high_output_mode not in ("mag_mask", "mag_map"):
            raise ValueError("high_output_mode 仅支持 'mag_mask' 或 'mag_map'")
        if self.sample_rate != 16000 or self.hop_length != 160:
            raise ValueError("本版预算固定在 16 kHz / hop=160；其他帧率需单独评估")
        crossover_defaults = {
            4000: (128, 32),
            5000: (160, 16),
        }
        if type(self.crossover_hz) is not int or self.crossover_hz not in crossover_defaults:
            raise ValueError("crossover_hz 仅支持 4000（4 kHz）或 5000（5 kHz）")
        expected_low, default_high_bands = crossover_defaults[self.crossover_hz]
        if self.low_bins is None:
            object.__setattr__(self, "low_bins", expected_low)
        elif self.low_bins != expected_low:
            raise ValueError(
                f"crossover_hz={self.crossover_hz} 对应 low_bins={expected_low}，收到 {self.low_bins}"
            )
        if self.high_bands is None:
            object.__setattr__(self, "high_bands", default_high_bands)
        if type(self.high_bands) is not int or self.high_bands < 2 or self.high_bands >= 256 - self.low_bins:
            raise ValueError(f"high_bands 须在 [2, {256 - self.low_bins - 1}] 内")
        if self.num_freqs is None:
            object.__setattr__(self, "num_freqs", self.low_bins + self.high_bands)
        elif self.num_freqs != self.low_bins + self.high_bands:
            raise ValueError("num_freqs 必须等于 low_bins + high_bands")
        if self.num_freqs % 16:
            raise ValueError("num_freqs 必须是 16 的倍数（freq 支路把它当通道轴）")
        if self.freq_rank is None:
            object.__setattr__(self, "freq_rank", self.num_freqs)
        if not 0 <= self.initial_gain <= 1:
            raise ValueError("高频 initial_gain 须落在 [0, 1]")
        if self.high_output_mode == "mag_mask" and self.initial_gain <= 0:
            raise ValueError("mag_mask 模式下 initial_gain 须为正")
        for name in ("dim", "hidden_dim", "freq_rank", "channel_hidden"):
            value = getattr(self, name)
            if type(value) is not int or value < 16 or value % 16:
                raise ValueError(f"{name} 必须是正的 16 倍数")
        if not self.pattern or any(k not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for k in self.pattern):
            raise ValueError("pattern 必须是非空大写字母串")
        if not 0 < self.residual_scale <= 1 or self.norm_eps <= 0:
            raise ValueError("残差缩放或归一化参数错误")
        for name in ("max_flops_per_second", "max_memory_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数")
        for name in (
            "instruction_task_reserve_bytes",
            "other_runtime_reserve_bytes",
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
        return Config(**yaml.safe_load(f))


class Block(nn.Module):
    def __init__(self, c: Config):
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

    def frame_native_gru(self, z, h0, use_freq_gemm=False):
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
        x_in = v.reshape(1, d, f).transpose(1, 2)
        prev_bf = self.gru.batch_first
        self.gru.batch_first = False
        try:
            _, hn = self.gru(x_in, h0)
        finally:
            self.gru.batch_first = prev_bf
        new_h = hn.transpose(1, 2).reshape(1, self.gru.hidden_size, f, 1)
        zp = self.proj(new_h)
        return (z + zp if self.scale == 1.0 else z + self.scale * zp), new_h


class SharedTFEnhancerV7MagERB(nn.Module):
    """V7MagERB：0–4 kHz 复谱输入与复谱 mapping，4–8 kHz 幅度 ERB 输入与双模式高频头。

    支持两种调用形式：
    1. 分频三输入（与 DSP 部署完全一致，NPU 侧零 Sqrt/Div）：
       forward(low_spec, high_mag=high_mag, high_ref_phase=high_ref_phase, states=...)
       - low_spec:       [B, 2*M, 128, T]
       - high_mag:       [B, K,   128, T]
       - high_ref_phase: [B, 2,   128, T]
    2. 兼容现有 5D 复谱训练管线：
       forward(x_ri, states=..., mag_mode="exact"|"alpha_beta")
       - x_ri: [B, M, 2, 256, T]（入口自动切分 0–4 kHz 复谱并算 4–8 kHz 幅值与单位相位）
    """

    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        self.erb = ERBTransform(output_freqs=c.num_freqs, low_bins=c.low_bins)
        # 0–4 kHz 仅接收复谱 [re, im]（2M 通道）；4–8 kHz 仅接收经 ERB 压缩的气导麦幅值（K 通道）
        self.low_encoder = nn.Conv2d(2 * c.num_mics, c.dim, (3, 1), padding=(1, 0))
        self.high_encoder = nn.Conv2d(c.num_mag_mics, c.dim, (3, 1), padding=(1, 0))
        self.blocks = nn.ModuleDict({k: Block(c) for k in dict.fromkeys(c.pattern)})
        self.low_head = nn.Conv2d(c.dim, 2, (3, 1), padding=(1, 0))
        self.high_head = nn.Conv2d(c.dim, 1, (3, 1), padding=(1, 0))
        nn.init.normal_(self.low_head.weight, std=1e-3)
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.low_head.bias[0] = 0.0
            self.low_head.bias[1] = 0.0
            self.high_head.bias.fill_(c.initial_gain)

    def encode_split(self, low_spec: Tensor, high_mag: Tensor) -> Tensor:
        """从 0–4 kHz 复谱与 4–8 kHz 气导麦幅值编码主干特征 [B, dim, 160, T]。"""
        z_low = self.low_encoder(low_spec)
        high_erb = self.erb.encode_high(high_mag)
        z_high = self.high_encoder(high_erb)
        return torch.cat((z_low, z_high), dim=2)

    def decode_heads(self, z: Tensor, high_mag: Tensor):
        """输出低频复谱 [B, 2, 128, T] 与高频目标幅值 [B, 1, 128, T]（不含最终相位复乘）。"""
        c = self.config
        low = c.low_bins
        low_spectrum = self.low_head(z[:, :, :low])
        band_raw = self.high_head(z[:, :, low:])
        if c.high_output_mode == "mag_mask":
            high_gain = self.erb.decode_high(band_raw)
            ref_pos = c.ref_mag_pos
            ref_high_mag = high_mag[:, ref_pos : ref_pos + 1]
            high_mag_out = ref_high_mag * high_gain
            aux = {
                "low_spectrum": low_spectrum,
                "high_gain": high_gain,
                "high_mag_out": high_mag_out,
            }
        else:
            # mag_map：用 ReLU 约束非负，零 Exp/Log 算子且可精确压至 0.0 避免深抑制梯度消失
            band_mag = F.relu(band_raw)
            high_mag_out = self.erb.decode_high(band_mag)
            aux = {
                "low_spectrum": low_spectrum,
                "high_mag_out": high_mag_out,
            }
        return low_spectrum, high_mag_out, aux

    def output_spectrum(self, z: Tensor, high_mag: Tensor, high_ref_phase: Tensor):
        """组合低频复谱与高频（幅值 × 参考麦单位相位），输出完整复谱 [B, 2, 256, T]。"""
        low_spectrum, high_mag_out, aux = self.decode_heads(z, high_mag)
        high_spectrum = high_mag_out * high_ref_phase
        output = torch.cat((low_spectrum, high_spectrum), dim=2)
        return output, aux

    @torch.no_grad()
    def output_stats(self, aux):
        low = torch.linalg.vector_norm(aux["low_spectrum"], dim=1)
        hmag = aux["high_mag_out"].abs()
        stats = {
            "低频谱幅度max": low.max().item(),
            "低频谱幅度mean": low.mean().item(),
            "高频输出幅度max": hmag.max().item(),
            "高频输出幅度mean": hmag.mean().item(),
        }
        if "high_gain" in aux:
            hg = aux["high_gain"].abs()
            stats["高频增益绝对值max"] = hg.max().item()
            stats["高频增益绝对值mean"] = hg.mean().item()
        return stats

    def initial_state(self, batch_size: int = 1) -> Tensor:
        c = self.config
        return self.low_encoder.weight.new_zeros(
            batch_size, c.hidden_dim * len(c.pattern), c.num_freqs, 1
        )

    def split_state(self, state: Tensor):
        return torch.split(state, self.config.hidden_dim, dim=1)

    def _validate_split_inputs(self, low_spec: Tensor, high_mag: Tensor, high_ref_phase: Tensor):
        c = self.config
        high_bins = 256 - c.low_bins
        if low_spec.ndim != 4 or low_spec.shape[1] != 2 * c.num_mics or low_spec.shape[2] != c.low_bins or low_spec.shape[-1] < 1:
            raise ValueError(f"low_spec 须为 [B, {2 * c.num_mics}, {c.low_bins}, T]，收到 {tuple(low_spec.shape)}")
        b, _, _, frames = low_spec.shape
        if high_mag.ndim != 4 or tuple(high_mag.shape) != (b, c.num_mag_mics, high_bins, frames):
            raise ValueError(f"high_mag 须为 {(b, c.num_mag_mics, high_bins, frames)}，收到 {tuple(high_mag.shape)}")
        if high_ref_phase.ndim != 4 or tuple(high_ref_phase.shape) != (b, 2, high_bins, frames):
            raise ValueError(f"high_ref_phase 须为 {(b, 2, high_bins, frames)}，收到 {tuple(high_ref_phase.shape)}")
        if not (low_spec.is_floating_point() and high_mag.is_floating_point() and high_ref_phase.is_floating_point()):
            raise ValueError("分频输入均须为浮点张量")
        if high_mag.dtype != low_spec.dtype or high_ref_phase.dtype != low_spec.dtype:
            raise ValueError("分频输入 dtype 须一致")
        if high_mag.device != low_spec.device or high_ref_phase.device != low_spec.device:
            raise ValueError("分频输入 device 须一致")

    def forward(
        self,
        x: Tensor,
        states: Tensor | None = None,
        return_aux: bool = False,
        *,
        high_mag: Tensor | None = None,
        high_ref_phase: Tensor | None = None,
        mag_mode: str = "exact",
    ):
        c = self.config
        if x.ndim == 5:
            if high_mag is not None or high_ref_phase is not None:
                raise ValueError("传入 5D 复谱 [B, M, 2, 256, T] 时不应再传 high_mag 或 high_ref_phase")
            if tuple(x.shape[1:4]) != (c.num_mics, 2, 256) or x.shape[-1] < 1:
                raise ValueError(f"5D 输入须为 [B, {c.num_mics}, 2, 256, T] 且 T 非空")
            if not x.is_floating_point():
                raise ValueError("输入应是浮点张量")
            low_spec, high_mag, high_ref_phase = split_spec_to_inputs(
                x,
                mag_mic_indices=c.mag_mic_indices,
                reference_mic=c.reference_mic,
                low_bins=c.low_bins,
                mode=mag_mode,
            )
        elif x.ndim == 4:
            if high_mag is None or high_ref_phase is None:
                raise ValueError("传入 4D low_spec 时必须同时传入 high_mag 与 high_ref_phase")
            low_spec = x
            self._validate_split_inputs(low_spec, high_mag, high_ref_phase)
        else:
            raise ValueError("输入须为 5D [B, M, 2, 256, T] 或 4D low_spec + high_mag + high_ref_phase")

        b = low_spec.shape[0]
        state = self.initial_state(b) if states is None else states
        expected = (b, c.hidden_dim * len(c.pattern), c.num_freqs, 1)
        if (
            not isinstance(state, Tensor)
            or tuple(state.shape) != expected
            or state.dtype != low_spec.dtype
            or state.device != low_spec.device
        ):
            raise ValueError(f"状态必须是单一张量 {expected}，且与输入同 dtype/device")

        z = self.encode_split(low_spec, high_mag)
        out_states = []
        for key, part in zip(c.pattern, self.split_state(state)):
            z, part = self.blocks[key](z, part)
            out_states.append(part)
        y, aux = self.output_spectrum(z, high_mag, high_ref_phase)
        next_state = torch.cat(out_states, dim=1)
        return (y, next_state, aux) if return_aux else (y, next_state)

    def forward_spec_ri(
        self,
        spec_ri: Tensor,
        states: Tensor | None = None,
        return_aux: bool = False,
        mag_mode: str = "exact",
    ):
        """兼容用户训练布局 [B, M, 257, T, 2]；丢弃 DC，保留 Nyquist。"""
        if spec_ri.ndim != 5 or spec_ri.shape[2] != 257 or spec_ri.shape[-1] != 2:
            raise ValueError("输入必须是 [B, M, 257, T, 2]")
        x_ri = spec_ri[:, :, 1:, :, :].permute(0, 1, 4, 2, 3)
        return self(x_ri, states=states, return_aux=return_aux, mag_mode=mag_mode)


class FrameExport(nn.Module):
    """固定 B=1/T=1 的单帧部署图（NPU 图内零 Sqrt / Div）。

    两种部署落点：
    - output_high_mag_only=False（默认）：
        输入 (low_spec, high_mag, high_ref_phase, state) -> 输出 (enh_frame[1,2,256,1], state_next)。
        端到端输出完整复谱，适合 ORT 31 帧验证与直接接 iSTFT。
    - output_high_mag_only=True（极致省搬运，相位复乘留在 DSP）：
        输入 (low_spec, high_mag, state) -> 输出 (low_spec_out[1,2,128,1], high_mag_out[1,1,128,1], state_next)。
        DSP 无需传 high_ref_phase 进 NPU，拿到 high_mag_out 后直接与本地单位相位相乘。
    """

    def __init__(
        self,
        model: SharedTFEnhancerV7MagERB,
        unfold_gru: bool = False,
        use_freq_gemm: bool = False,
        output_high_mag_only: bool = False,
    ):
        super().__init__()
        if model.training or any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
            raise ValueError("部署适配器仅接受 eval 且已折叠 BN 的模型")
        self.model = model
        self.unfold_gru = bool(unfold_gru)
        self.use_freq_gemm = bool(use_freq_gemm)
        self.output_high_mag_only = bool(output_high_mag_only)

    def _run_backbone(self, low_spec: Tensor, high_mag: Tensor, state: Tensor):
        m = self.model
        c = m.config
        z = m.encode_split(low_spec, high_mag)
        out = []
        if self.unfold_gru:
            for key, part in zip(c.pattern, m.split_state(state)):
                z, part = m.blocks[key].frame(z, part)
                out.append(part)
        else:
            depth = len(c.pattern)
            h_list = state.reshape(depth, c.hidden_dim, c.num_freqs).transpose(1, 2).split(1, dim=0)
            for key, h0 in zip(c.pattern, h_list):
                z, part = m.blocks[key].frame_native_gru(z, h0, use_freq_gemm=self.use_freq_gemm)
                out.append(part)
        return z, torch.cat(out, dim=1)

    def forward(self, low_spec: Tensor, high_mag: Tensor, arg2: Tensor, arg3: Tensor | None = None):
        m = self.model
        if self.output_high_mag_only:
            if arg3 is not None:
                raise ValueError("output_high_mag_only=True 时仅接受 (low_spec, high_mag, state)")
            state = arg2
            z, next_state = self._run_backbone(low_spec, high_mag, state)
            low_spectrum, high_mag_out, _ = m.decode_heads(z, high_mag)
            return low_spectrum, high_mag_out, next_state
        if arg3 is None:
            raise ValueError("默认模式须传入 (low_spec, high_mag, high_ref_phase, state)")
        high_ref_phase, state = arg2, arg3
        z, next_state = self._run_backbone(low_spec, high_mag, state)
        y, _ = m.output_spectrum(z, high_mag, high_ref_phase)
        return y, next_state


def fold_bn(model: SharedTFEnhancerV7MagERB, fold_scale: bool = False):
    if model.training:
        raise ValueError("BN 折叠前必须 eval")
    result = copy.deepcopy(model)
    for block in result.blocks.values():
        for seq in (block.freq, block.channel):
            for i in range(len(seq) - 1):
                if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
                    seq[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(seq[i], seq[i + 1])
                    seq[i + 1] = nn.Identity()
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
            with torch.no_grad():
                for conv in (block.freq[3], block.channel[3], block.proj):
                    conv.weight.mul_(s)
                    if conv.bias is not None:
                        conv.bias.mul_(s)
            block.scale = 1.0
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="构建 V7MagERB 配置并打印参数摘要")
    p.add_argument("--config")
    args = p.parse_args()
    m = SharedTFEnhancerV7MagERB(load_config(args.config)).eval()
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
