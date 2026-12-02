"""生成 NPU 编译器微基准探针包（原生 GRU 版，P0/P0b/P1–P7）：单帧静态 ONNX、31 帧流式校验与静态资源审计。

默认所有含 GRU 的探针均保留原生 ONNX GRU 算子（seq_len=1, batch=F，不拆开），
仅 P0 保留旧版手展开 GRU 作为单变量 A/B 参照，量化拆开 GRU 带来的时延代价。
本脚本不改动 V7/V8 模型训练定义；所有探针均为随机初始化，仅用于硬件测速与 SRAM 核算。
"""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

# 自动定位包含 shared_tf_enhancer_v7_hybridmap 的仓库根目录（兼容本机交付目录与公开代码仓）
_HERE = Path(__file__).resolve()
_PROJECT_ROOT = None
for _cand in (_HERE.parents[2], _HERE.parents[3], Path.cwd()):
    if (_cand / "shared_tf_enhancer_v7_hybridmap").is_dir():
        _PROJECT_ROOT = _cand
        break
if _PROJECT_ROOT is None:
    raise RuntimeError("未找到 shared_tf_enhancer_v7_hybridmap 目录，请在项目根目录运行")
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from shared_tf_enhancer_v7_hybridmap import model as v7_mod
from shared_tf_enhancer_v8_convglobal import model as v8_mod

OUT_ROOT = _HERE.parents[1]
ONNX_DIR = OUT_ROOT / "onnx"


def align(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def elements(shape: list[int]) -> int:
    return math.prod(shape) if shape else 1


def _scale_conv_inplace(conv: nn.Conv2d, scale: float) -> None:
    with torch.no_grad():
        conv.weight.mul_(scale)
        if conv.bias is not None:
            conv.bias.mul_(scale)


def _run_native_gru(gru: nn.GRU, v: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """以 ONNX 原生布局 [seq=1, batch=F, C] 调用 nn.GRU，返回 [1, H, F, 1]。"""
    _, d, f, _ = v.shape
    x_in = v.reshape(1, d, f).transpose(1, 2)
    prev_bf = gru.batch_first
    gru.batch_first = False
    try:
        _, hn = gru(x_in, h0)
    finally:
        gru.batch_first = prev_bf
    return hn.transpose(1, 2).reshape(1, gru.hidden_size, f, 1)


# ---------------------------------------------------------------------------
# 通用折叠：BN + residual_scale (0.5) 全部折进末层 Conv2d
# ---------------------------------------------------------------------------
def fold_bn_and_scale_v7(model: v7_mod.SharedTFEnhancerV7HybridMap) -> v7_mod.SharedTFEnhancerV7HybridMap:
    folded = v7_mod.fold_bn(model)
    for block in folded.blocks.values():
        s = block.scale
        _scale_conv_inplace(block.freq[3], s)
        _scale_conv_inplace(block.channel[3], s)
        _scale_conv_inplace(block.proj, s)
        block.scale = 1.0
    return folded


class CleanNativeGRUV7Export(nn.Module):
    """原生 GRU + 折叠 12 个残差 *0.5 + 删 4 个 ERB 转置（零重训，与 P0/P0b 数学等价）。"""

    def __init__(self, folded_scaled_model: v7_mod.SharedTFEnhancerV7HybridMap):
        super().__init__()
        if folded_scaled_model.training or any(
            isinstance(m, nn.BatchNorm2d) for m in folded_scaled_model.modules()
        ):
            raise ValueError("CleanNativeGRUV7Export 仅接受 eval 且已折叠 BN 的模型")
        self.model = folded_scaled_model
        self.register_buffer("erb_analysis_t", folded_scaled_model.erb.analysis_matrix.t().contiguous())
        self.register_buffer("erb_synthesis_t", folded_scaled_model.erb.synthesis_matrix.t().contiguous())

    def _erb_encode_frame(self, x: torch.Tensor) -> torch.Tensor:
        low_bins = self.model.config.low_bins
        high_bands = self.model.config.high_bands
        c = x.shape[1]
        low = x[:, :, :low_bins, :]
        high = x[:, :, low_bins:, :].reshape(c, 256 - low_bins)
        out = torch.matmul(high, self.erb_analysis_t).reshape(1, c, high_bands, 1)
        return torch.cat((low, out), dim=2)

    def _expand_high_gain_frame(self, band_gain: torch.Tensor) -> torch.Tensor:
        low_bins = self.model.config.low_bins
        high_bands = self.model.config.high_bands
        g = band_gain.reshape(1, high_bands)
        return torch.matmul(g, self.erb_synthesis_t).reshape(1, 1, 256 - low_bins, 1)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        c = m.config
        ref = x[:, 2 * c.reference_mic : 2 * c.reference_mic + 2]
        z = m.encoder(self._erb_encode_frame(x))
        depth = len(c.pattern)
        h_list = state.reshape(depth, c.hidden_dim, c.num_freqs).transpose(1, 2).split(1, dim=0)
        out_states = []
        for key, h0 in zip(c.pattern, h_list):
            blk = m.blocks[key]
            z = z + blk.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            z = z + blk.channel(z)
            v = blk.time_norm(z)
            new_h = _run_native_gru(blk.gru, v, h0)
            z = z + blk.proj(new_h)
            out_states.append(new_h)
        low = c.low_bins
        low_spec = m.low_head(z[:, :, :low])
        band_gain = m.high_head(z[:, :, low:])
        high_gain = self._expand_high_gain_frame(band_gain)
        y = torch.cat((low_spec, ref[:, :, low:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


class NativeGRUV8Export(nn.Module):
    """V8 1.82M 方案 B 的原生 GRU 单帧导出器（与原 V8 权重逐位等价，不拆 GRU）。"""

    def __init__(self, folded_v8: v8_mod.SharedTFEnhancerV8ConvGlobal):
        super().__init__()
        self.model = folded_v8

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        c = m.config
        ref = x[:, 2 * c.reference_mic : 2 * c.reference_mic + 2]
        z = m.encoder(m.erb.encode(x))
        depth = len(c.pattern)
        h_list = state.reshape(depth, c.hidden_dim, c.num_freqs).transpose(1, 2).split(1, dim=0)
        out_states = []
        for idx, (key, h0) in enumerate(zip(c.pattern, h_list)):
            blk = m.blocks[key]
            z = blk.spatial(z)
            v = blk.time_norm(z)
            new_h = _run_native_gru(blk.gru, v, h0)
            z = z + blk.scale * blk.proj(new_h)
            out_states.append(new_h)
            tag = str(idx)
            if tag in m.global_mixers:
                z = m.global_mixers[tag](z)
        y, _ = m.output_spectrum(z, ref)
        return y, torch.cat(out_states, dim=1)


# ---------------------------------------------------------------------------
# P4: 浅宽零转置 MatMul 频率支路 + 原生 GRU（对照 P3）
# ---------------------------------------------------------------------------
class MatMulFreqBlock(nn.Module):
    """与 V7 Block 同参数量与同功能，freq 支路改 2D 右乘 MatMul，部署零 freq-Transpose。"""

    def __init__(self, c: v7_mod.Config):
        super().__init__()
        self.scale = c.residual_scale
        self.dim = c.dim
        self.num_freqs = c.num_freqs
        self.freq_rank = c.freq_rank
        self.freq1 = nn.Linear(c.num_freqs, c.freq_rank)
        self.freq_bn1 = nn.BatchNorm1d(c.freq_rank, eps=c.norm_eps)
        self.freq2 = nn.Linear(c.freq_rank, c.num_freqs)
        self.freq_bn2 = nn.BatchNorm1d(c.num_freqs, eps=c.norm_eps)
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

    def _freq_seq(self, z: torch.Tensor) -> torch.Tensor:
        b, d, f, t = z.shape
        x = z.permute(0, 3, 1, 2).reshape(b * t * d, f)
        x = self.freq1(x)
        if not isinstance(self.freq_bn1, nn.Identity):
            x = self.freq_bn1(x)
        x = F.relu(x)
        x = self.freq2(x)
        if not isinstance(self.freq_bn2, nn.Identity):
            x = self.freq_bn2(x)
        return x.reshape(b, t, d, f).permute(0, 2, 3, 1)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.scale * self._freq_seq(z)
        z = z + self.scale * self.channel(z)
        b, d, f, t = z.shape
        v = self.time_norm(z)
        v, h = self.gru(
            v.permute(0, 2, 3, 1).reshape(b * f, t, d),
            h[..., 0].permute(0, 2, 1).reshape(1, b * f, -1),
        )
        v = v.reshape(b, f, t, -1).permute(0, 3, 1, 2)
        h = h[0].reshape(b, f, -1).permute(0, 2, 1).unsqueeze(-1)
        return z + self.scale * self.proj(v), h


class ShallowMatMulEnhancer(nn.Module):
    def __init__(self, config: v7_mod.Config):
        super().__init__()
        self.config = config
        self.erb = v7_mod.ERBTransform(output_freqs=config.num_freqs, low_bins=config.low_bins)
        self.encoder = nn.Conv2d(2 * config.num_mics, config.dim, (3, 1), padding=(1, 0))
        self.blocks = nn.ModuleDict({k: MatMulFreqBlock(config) for k in dict.fromkeys(config.pattern)})
        self.low_head = nn.Conv2d(config.dim, 2, (3, 1), padding=(1, 0))
        self.high_head = nn.Conv2d(config.dim, 1, (3, 1), padding=(1, 0))
        nn.init.normal_(self.low_head.weight, std=1e-3)
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.low_head.bias.zero_()
            self.high_head.bias.fill_(config.initial_gain)

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        c = self.config
        return self.encoder.weight.new_zeros(batch_size, c.hidden_dim * len(c.pattern), c.num_freqs, 1)

    def forward(self, x: torch.Tensor, states: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        b, _, _, _, t = x.shape
        state = self.initial_state(b) if states is None else states
        ref = x[:, c.reference_mic]
        z = self.encoder(self.erb.encode(x.reshape(b, 2 * c.num_mics, 256, t)))
        out_states = []
        for key, part in zip(c.pattern, torch.split(state, c.hidden_dim, dim=1)):
            z, part = self.blocks[key](z, part)
            out_states.append(part)
        low = c.low_bins
        low_spec = self.low_head(z[:, :, :low])
        band_gain = self.high_head(z[:, :, low:])
        high_gain = F.linear(band_gain.transpose(-1, -2), self.erb.synthesis_matrix).transpose(-1, -2)
        y = torch.cat((low_spec, ref[:, :, low:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


def _fuse_linear_bn1d(linear: nn.Linear, bn: nn.BatchNorm1d) -> nn.Linear:
    fused = copy.deepcopy(linear)
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    shift = bn.bias - scale * bn.running_mean
    with torch.no_grad():
        fused.weight.mul_(scale[:, None])
        fused.bias.mul_(scale).add_(shift)
    return fused


def fold_matmul_model(model: ShallowMatMulEnhancer) -> ShallowMatMulEnhancer:
    folded = copy.deepcopy(model)
    for block in folded.blocks.values():
        s = block.scale
        block.freq1 = _fuse_linear_bn1d(block.freq1, block.freq_bn1)
        block.freq_bn1 = nn.Identity()
        block.freq2 = _fuse_linear_bn1d(block.freq2, block.freq_bn2)
        block.freq_bn2 = nn.Identity()
        with torch.no_grad():
            block.freq2.weight.mul_(s)
            block.freq2.bias.mul_(s)
        for i in range(len(block.channel) - 1):
            if isinstance(block.channel[i], nn.Conv2d) and isinstance(block.channel[i + 1], nn.BatchNorm2d):
                block.channel[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(block.channel[i], block.channel[i + 1])
                block.channel[i + 1] = nn.Identity()
        _scale_conv_inplace(block.channel[3], s)
        bn = block.time_norm
        if isinstance(bn, nn.BatchNorm2d):
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shift = bn.bias - scale * bn.running_mean
            with torch.no_grad():
                w = block.gru.weight_ih_l0
                block.gru.bias_ih_l0 += w @ shift
                w.mul_(scale)
            block.time_norm = nn.Identity()
        _scale_conv_inplace(block.proj, s)
        block.scale = 1.0
    return folded


class ShallowMatMulNativeGRUExport(nn.Module):
    """P4 单帧图：freq 支路零转置 2D MatMul + 原生 GRU（不拆开）。"""

    def __init__(self, folded_model: ShallowMatMulEnhancer):
        super().__init__()
        self.model = folded_model
        self.register_buffer("erb_analysis_t", folded_model.erb.analysis_matrix.t().contiguous())
        self.register_buffer("erb_synthesis_t", folded_model.erb.synthesis_matrix.t().contiguous())
        self.w1_t = nn.ParameterDict()
        self.b1 = nn.ParameterDict()
        self.w2_t = nn.ParameterDict()
        self.b2 = nn.ParameterDict()
        for k, blk in folded_model.blocks.items():
            self.w1_t[k] = nn.Parameter(blk.freq1.weight.t().contiguous(), requires_grad=False)
            self.b1[k] = nn.Parameter(blk.freq1.bias.detach().clone(), requires_grad=False)
            self.w2_t[k] = nn.Parameter(blk.freq2.weight.t().contiguous(), requires_grad=False)
            self.b2[k] = nn.Parameter(blk.freq2.bias.detach().clone(), requires_grad=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        c = m.config
        ref = x[:, 2 * c.reference_mic : 2 * c.reference_mic + 2]
        low_bins, high_bands = c.low_bins, c.high_bands
        enc_in = torch.cat(
            (
                x[:, :, :low_bins, :],
                torch.matmul(x[:, :, low_bins:, :].reshape(x.shape[1], 256 - low_bins), self.erb_analysis_t).reshape(
                    1, x.shape[1], high_bands, 1
                ),
            ),
            dim=2,
        )
        z = m.encoder(enc_in)
        depth = len(c.pattern)
        h_list = state.reshape(depth, c.hidden_dim, c.num_freqs).transpose(1, 2).split(1, dim=0)
        out_states = []
        for key, h0 in zip(c.pattern, h_list):
            blk = m.blocks[key]
            zf = z.reshape(c.dim, c.num_freqs)
            zf = F.relu(torch.matmul(zf, self.w1_t[key]) + self.b1[key])
            zf = (torch.matmul(zf, self.w2_t[key]) + self.b2[key]).reshape(1, c.dim, c.num_freqs, 1)
            z = z + zf
            z = z + blk.channel(z)
            new_h = _run_native_gru(blk.gru, z, h0)
            z = z + blk.proj(new_h)
            out_states.append(new_h)
        low_spec = m.low_head(z[:, :, :low_bins])
        band_gain = m.high_head(z[:, :, low_bins:])
        high_gain = torch.matmul(band_gain.reshape(1, high_bands), self.erb_synthesis_t).reshape(
            1, 1, 256 - low_bins, 1
        )
        y = torch.cat((low_spec, ref[:, :, low_bins:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


# ---------------------------------------------------------------------------
# P5: 纯 Cube 因果时间卷积变体（零 GRU / 零 Sigmoid / 零 Tanh，对照 P3）
# ---------------------------------------------------------------------------
class CausalTConvBlock(nn.Module):
    def __init__(self, c: v7_mod.Config, kt: int = 3):
        super().__init__()
        self.scale = c.residual_scale
        self.kt = kt
        self.dim = c.dim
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
        self.tconv = nn.Sequential(
            nn.Conv2d(c.dim, c.dim, (1, kt)),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
            nn.ReLU(),
            nn.Conv2d(c.dim, c.dim, 1),
            nn.BatchNorm2d(c.dim, eps=c.norm_eps),
        )

    def forward(self, z: torch.Tensor, hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.scale * self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        z = z + self.scale * self.channel(z)
        b, d, f, t = z.shape
        prevs = torch.split(hist, d, dim=1)
        win = torch.cat((*prevs, z), dim=-1)
        out = self.tconv(win)
        next_prevs = [
            win[..., -(self.kt - 1) + i : -(self.kt - 1) + i + 1] if i < self.kt - 2 else win[..., -1:]
            for i in range(self.kt - 1)
        ]
        return z + self.scale * out, torch.cat(next_prevs, dim=1)


class ShallowTConvEnhancer(nn.Module):
    def __init__(self, config: v7_mod.Config, kt: int = 3):
        super().__init__()
        self.config = config
        self.kt = kt
        self.state_ch_per_block = (kt - 1) * config.dim
        self.erb = v7_mod.ERBTransform(output_freqs=config.num_freqs, low_bins=config.low_bins)
        self.encoder = nn.Conv2d(2 * config.num_mics, config.dim, (3, 1), padding=(1, 0))
        self.blocks = nn.ModuleDict({k: CausalTConvBlock(config, kt=kt) for k in dict.fromkeys(config.pattern)})
        self.low_head = nn.Conv2d(config.dim, 2, (3, 1), padding=(1, 0))
        self.high_head = nn.Conv2d(config.dim, 1, (3, 1), padding=(1, 0))
        nn.init.normal_(self.low_head.weight, std=1e-3)
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.low_head.bias.zero_()
            self.high_head.bias.fill_(config.initial_gain)

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        c = self.config
        return self.encoder.weight.new_zeros(batch_size, self.state_ch_per_block * len(c.pattern), c.num_freqs, 1)

    def forward(self, x: torch.Tensor, states: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        b, _, _, _, t = x.shape
        state = self.initial_state(b) if states is None else states
        ref = x[:, c.reference_mic]
        z = self.encoder(self.erb.encode(x.reshape(b, 2 * c.num_mics, 256, t)))
        out_states = []
        for key, part in zip(c.pattern, torch.split(state, self.state_ch_per_block, dim=1)):
            z, part = self.blocks[key](z, part)
            out_states.append(part)
        low = c.low_bins
        low_spec = self.low_head(z[:, :, :low])
        band_gain = self.high_head(z[:, :, low:])
        high_gain = F.linear(band_gain.transpose(-1, -2), self.erb.synthesis_matrix).transpose(-1, -2)
        y = torch.cat((low_spec, ref[:, :, low:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


def fold_tconv_model(model: ShallowTConvEnhancer) -> ShallowTConvEnhancer:
    folded = copy.deepcopy(model)
    for block in folded.blocks.values():
        s = block.scale
        for seq in (block.freq, block.channel, block.tconv):
            for i in range(len(seq) - 1):
                if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
                    seq[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(seq[i], seq[i + 1])
                    seq[i + 1] = nn.Identity()
            _scale_conv_inplace(seq[3], s)
        block.scale = 1.0
    return folded


class ShallowTConvFrameExport(nn.Module):
    def __init__(self, folded_model: ShallowTConvEnhancer):
        super().__init__()
        self.model = folded_model
        self.register_buffer("erb_analysis_t", folded_model.erb.analysis_matrix.t().contiguous())
        self.register_buffer("erb_synthesis_t", folded_model.erb.synthesis_matrix.t().contiguous())

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        c = m.config
        ref = x[:, 2 * c.reference_mic : 2 * c.reference_mic + 2]
        low_bins, high_bands = c.low_bins, c.high_bands
        enc_in = torch.cat(
            (
                x[:, :, :low_bins, :],
                torch.matmul(x[:, :, low_bins:, :].reshape(x.shape[1], 256 - low_bins), self.erb_analysis_t).reshape(
                    1, x.shape[1], high_bands, 1
                ),
            ),
            dim=2,
        )
        z = m.encoder(enc_in)
        out_states = []
        for key, part in zip(c.pattern, torch.split(state, m.state_ch_per_block, dim=1)):
            blk = m.blocks[key]
            z = z + blk.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            z = z + blk.channel(z)
            prev2, prev1 = torch.split(part, c.dim, dim=1)
            win = torch.cat((prev2, prev1, z), dim=-1)
            out = blk.tconv(win)
            z = z + out
            out_states.append(torch.cat((prev1, win[:, :, :, 2:3]), dim=1))
        low_spec = m.low_head(z[:, :, :low_bins])
        band_gain = m.high_head(z[:, :, low_bins:])
        high_gain = torch.matmul(band_gain.reshape(1, high_bands), self.erb_synthesis_t).reshape(
            1, 1, 256 - low_bins, 1
        )
        y = torch.cat((low_spec, ref[:, :, low_bins:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


# ---------------------------------------------------------------------------
# 静态审计器（支持原生 GRU 与手展开 GRU 统一核算）
# ---------------------------------------------------------------------------
CUBE_OPS = {"Conv", "MatMul", "Gemm"}
VECTOR_OPS = {
    "Add", "Sub", "Mul", "Div", "Relu", "Sigmoid", "Tanh",
    "Sqrt", "ReduceMean", "ReduceSum", "LayerNormalization", "Reciprocal",
}
LAYOUT_OPS = {"Transpose", "Reshape", "Concat", "Slice", "Split", "Identity"}


def audit_onnx(path: Path, weight_bytes: int = 1, bias_bytes: int = 4, dequant_bytes_per_ch: int = 8) -> dict[str, Any]:
    raw_model = onnx.load(str(path))
    onnx.checker.check_model(raw_model)
    graph = onnx.shape_inference.infer_shapes(raw_model, strict_mode=True, data_prop=True).graph

    forbidden = {"Loop", "Scan", "SequenceConstruct", "SequenceAt", "BatchNormalization", "LayerNormalization"}
    op_set = {n.op_type for n in graph.node}
    bad = sorted(op_set & forbidden)
    if bad:
        raise AssertionError(f"{path.name} 包含禁止算子: {bad}")

    shapes: dict[str, list[int]] = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*graph.input, *graph.value_info, *graph.output]
    }
    constants: dict[str, np.ndarray] = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant":
            attr = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            constants[n.output[0]] = numpy_helper.to_array(attr["value"])
        elif n.op_type == "Identity" and n.input[0] in constants:
            constants[n.output[0]] = constants[n.input[0]]
    for name, arr in constants.items():
        shapes[name] = list(arr.shape)

    # 断言所有 GRU 节点 seq_len == 1
    for n in graph.node:
        if n.op_type in ("GRU", "LSTM", "RNN"):
            xs = shapes.get(n.input[0])
            if not xs or xs[0] != 1:
                raise AssertionError(f"{path.name} 的 {n.op_type} 节点 seq_len={xs}")

    used = {x for n in graph.node for x in [*n.input, *n.output] if x}
    missing = used - set(shapes)
    if missing:
        raise ValueError(f"{path.name} 未解析 shape: {sorted(missing)}")
    for name in used - constants.keys():
        if any(v <= 0 for v in shapes[name]):
            raise ValueError(f"{path.name} 存在非静态 shape: {name} -> {shapes[name]}")

    gru_y_outputs = {n.output[0] for n in graph.node if n.op_type == "GRU" and n.output and n.output[0]}

    def storage(name: str) -> int:
        shape = list(shapes[name])
        if name in gru_y_outputs:
            shape[-1] = align(shape[-1], 16)
        elif len(shape) == 4:
            shape[1] = align(shape[1], 16)
        elif len(shape) == 3:
            shape[-1] = align(shape[-1], 16)
        elif len(shape) == 2:
            shape = [align(v, 16) for v in shape]
        return align(max(1, elements(shape)) * 2, 512)

    filters = {x for n in graph.node if n.op_type in ("Conv", "MatMul") for x in n.input[1:2] if x in constants}
    filters.update(x for n in graph.node if n.op_type == "GRU" for x in n.input[1:3] if x in constants)
    gru_biases = {x for n in graph.node if n.op_type == "GRU" for x in n.input[3:4] if x in constants}

    unique_weights: dict[int, int] = {}
    for name, array in constants.items():
        key = id(array)
        if key in unique_weights:
            continue
        if array.dtype.kind != "f":
            per = array.dtype.itemsize
        elif name in gru_biases:
            per = bias_bytes
        elif name in filters or array.ndim > 1:
            per = weight_bytes
        else:
            per = bias_bytes
        unique_weights[key] = align(array.size * per + 32, 512)

    # 反量化表输出通道按唯一滤波器去重
    unique_filter_ids: set[int] = set()
    dequant_channels = 0
    for name in filters:
        key = id(constants[name])
        if key in unique_filter_ids:
            continue
        unique_filter_ids.add(key)
        s = shapes[name]
        if len(s) == 3:
            dequant_channels += s[0] * s[1]
        elif len(s) == 4:
            dequant_channels += s[0]
        else:
            dequant_channels += s[-1]
    dequant_bytes = align(dequant_channels * dequant_bytes_per_ch, 512) if dequant_bytes_per_ch else 0
    weights_total = sum(unique_weights.values()) + dequant_bytes

    expanded_read_bytes = 0
    for n in graph.node:
        if n.op_type in ("Conv", "MatMul"):
            for idx, inp in enumerate(n.input[1:], start=1):
                if inp in constants:
                    per = weight_bytes if idx == 1 else bias_bytes
                    expanded_read_bytes += constants[inp].size * per
        elif n.op_type == "GRU":
            for idx in (1, 2):
                if idx < len(n.input) and n.input[idx] in constants:
                    expanded_read_bytes += constants[n.input[idx]].size * weight_bytes
            if len(n.input) > 3 and n.input[3] in constants:
                expanded_read_bytes += constants[n.input[3]].size * bias_bytes

    flops: Counter[str] = Counter()
    copies = 0
    for n in graph.node:
        if all(o in constants for o in n.output):
            continue
        shape = shapes[n.output[0]]
        count = max(1, elements(shape))
        if n.op_type == "Conv":
            weight = shapes[n.input[1]]
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            if attrs.get("group", 1) != 1:
                raise ValueError("审计脚本仅支持普通卷积")
            batch, co, h, w = shape
            flops["Cube_Conv"] += 2 * batch * h * w * align(co, 16) * align(weight[1], 16) * math.prod(weight[2:])
        elif n.op_type == "MatMul":
            a, b = shapes[n.input[0]], shapes[n.input[1]]
            batch = elements(list(np.broadcast_shapes(tuple(a[:-2]), tuple(b[:-2]))))
            flops["Cube_MatMul"] += 2 * batch * a[-2] * align(a[-1], 16) * align(b[-1], 16)
        elif n.op_type == "GRU":
            xs, ws, rs = shapes[n.input[0]], shapes[n.input[1]], shapes[n.input[2]]
            seq, batch, in_dim = xs
            num_dir, h3, h_dim = rs
            flops["GRU_Proj"] += 2 * seq * batch * num_dir * align(h3, 16) * (align(in_dim, 16) + align(h_dim, 16))
            flops["GRU_Nonlinear"] += 3 * 20 * seq * batch * num_dir * h_dim
            flops["GRU_Eltwise"] += 8 * seq * batch * num_dir * h_dim
        elif n.op_type in ("Sigmoid", "Tanh"):
            flops["Vector_Nonlinear"] += 20 * count
        elif n.op_type in ("Add", "Sub", "Mul", "Div", "Relu", "Sqrt", "ReduceMean", "ReduceSum"):
            flops["Vector_Eltwise"] += max(count, max(elements(shapes[i]) for i in n.input if i))
        elif n.op_type in LAYOUT_OPS:
            copies += sum(storage(o) for o in n.output)
        else:
            raise ValueError(f"{path.name} 未覆盖算子: {n.op_type}")

    inputs = [v.name for v in graph.input if v.name not in constants]
    outputs = [v.name for v in graph.output]
    uses = Counter(i for n in graph.node for i in n.input if i and i not in constants)
    uses.update(outputs)
    live = {i: storage(i) for i in inputs}
    peak = sum(live.values())
    peak_node = "输入"
    for n in graph.node:
        for o in n.output:
            if o not in constants:
                live[o] = storage(o)
        size = sum(live.values())
        if size > peak:
            peak, peak_node = size, n.name
        for i in n.input:
            if i in uses:
                uses[i] -= 1
                if uses[i] == 0:
                    live.pop(i, None)
        for o in n.output:
            if uses[o] == 0:
                live.pop(o, None)

    state_names = {v for v in inputs + outputs if v.startswith("state")}
    state_bytes = sum(storage(v) for v in inputs + outputs if v in state_names)
    external_io = sum(storage(v) for v in inputs + outputs if v not in state_names)
    inst_reserve = 319028
    planned_total = weights_total + peak + external_io + inst_reserve

    op_counts = Counter(n.op_type for n in graph.node)
    total_nodes = len(graph.node)
    cube_nodes = sum(op_counts[k] for k in CUBE_OPS)
    gru_nodes = op_counts["GRU"]
    vector_nodes = sum(op_counts[k] for k in VECTOR_OPS)
    layout_nodes = sum(op_counts[k] for k in LAYOUT_OPS)
    const_nodes = op_counts["Constant"]
    flops_frame = sum(flops.values())

    return {
        "onnx文件": path.name,
        "onnx大小_KB": round(path.stat().st_size / 1024, 1),
        "输入shape": {v.name: shapes[v.name] for v in graph.input if v.name not in constants},
        "输出shape": {v.name: shapes[v.name] for v in graph.output},
        "总节点数": total_nodes,
        "Cube算子数": cube_nodes,
        "原生GRU节点数": gru_nodes,
        "Vector算子数": vector_nodes,
        "搬运重排算子数": layout_nodes,
        "Constant节点数": const_nodes,
        "关键算子": {
            "Conv": op_counts["Conv"],
            "MatMul": op_counts["MatMul"],
            "GRU": op_counts["GRU"],
            "Transpose": op_counts["Transpose"],
            "Sigmoid": op_counts["Sigmoid"],
            "Tanh": op_counts["Tanh"],
            "Mul": op_counts["Mul"],
            "Add": op_counts["Add"],
            "Sub": op_counts["Sub"],
            "Relu": op_counts["Relu"],
            "Split": op_counts["Split"],
            "Slice": op_counts["Slice"],
            "Concat": op_counts["Concat"],
            "Reshape": op_counts["Reshape"],
        },
        "FLOPs每帧": flops_frame,
        "FLOPs每秒_G": round(flops_frame * 100 / 1e9, 3),
        "唯一权重对齐字节_KB": round(weights_total / 1024, 1),
        "无缓存权重读取每帧_KB": round(expanded_read_bytes / 1024, 1),
        "活跃张量峰值_KB": round(peak / 1024, 1),
        "DSP状态双向载荷_KB": round(state_bytes / 1024, 1),
        "规划总内存含旧指令预留_MB": round(planned_total / 1_000_000, 3),
        "峰值节点": peak_node,
        "完整算子计数": dict(op_counts),
    }


def export_and_verify_31_frames(
    probe_id: str,
    filename: str,
    full_model: nn.Module,
    frame_model: nn.Module,
    num_mics: int = 2,
) -> tuple[Path, float, np.ndarray, np.ndarray]:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    path = ONNX_DIR / filename
    full_model.eval()
    frame_model.eval()
    init_state = full_model.initial_state(1)
    dummy_x = torch.randn(1, 2 * num_mics, 256, 1)
    torch.onnx.export(
        frame_model,
        (dummy_x, init_state),
        str(path),
        input_names=["spec_frame", "state"],
        output_names=["enh_frame", "state_next"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )

    torch.manual_seed(1009)
    sample = torch.randn(1, num_mics, 2, 256, 31)
    state0 = torch.randn_like(init_state) * 0.1
    with torch.no_grad():
        ref_y, ref_state = full_model(sample, state0)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    cur_state = state0.numpy()
    ys = []
    for t in range(sample.shape[-1]):
        frame = sample[..., t : t + 1].reshape(1, 2 * num_mics, 256, 1).numpy()
        y_t, cur_state = sess.run(None, {"spec_frame": frame, "state": cur_state})
        ys.append(y_t)
    actual_y = np.concatenate(ys, axis=-1)
    err_y = float(np.max(np.abs(actual_y - ref_y.numpy())))
    err_s = float(np.max(np.abs(cur_state - ref_state.numpy())))
    max_err = max(err_y, err_s)
    if max_err >= 1e-4:
        raise AssertionError(f"{probe_id} 31 帧流式校验误差过大: y={err_y:.3e}, state={err_s:.3e}")
    return path, max_err, actual_y, cur_state


def main() -> None:
    torch.set_num_threads(1)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 共享同一组随机初始化 V7 模型权重，用于 P0 / P0b / P1 严格等价三方对照
    torch.manual_seed(29)
    v7_cfg = v7_mod.load_config()
    v7_model = v7_mod.SharedTFEnhancerV7HybridMap(v7_cfg).eval()
    v7_folded = v7_mod.fold_bn(v7_model).eval()

    # P0: 旧版 V7 手展开 GRU（对照锚点）
    p0_path, p0_err, p0_y, p0_s = export_and_verify_31_frames(
        "P0", "P0_v7_unfold_gru.onnx", v7_model, v7_mod.FrameExport(v7_folded, unfold_gru=True)
    )
    p0_audit = audit_onnx(p0_path)
    p0_audit.update(
        {
            "编号": "P0",
            "名称": "V7 旧版(手拆GRU)",
            "唯一训练参数": sum(p.numel() for p in v7_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in v7_folded.parameters()),
            "31帧流式最大误差": p0_err,
        }
    )
    results.append(p0_audit)

    # P0b: V7 默认原生 GRU（不拆开，与 P0 同权重）
    p0b_path, p0b_err, p0b_y, p0b_s = export_and_verify_31_frames(
        "P0b", "P0b_v7_native_gru.onnx", v7_model, v7_mod.FrameExport(v7_folded, unfold_gru=False)
    )
    p0b_vs_p0 = float(max(np.max(np.abs(p0b_y - p0_y)), np.max(np.abs(p0b_s - p0_s))))
    if p0b_vs_p0 >= 1e-5:
        raise AssertionError(f"P0b 与 P0 同权重差异过大: {p0b_vs_p0:.3e}")
    p0b_audit = audit_onnx(p0b_path)
    p0b_audit.update(
        {
            "编号": "P0b",
            "名称": "V7 默认(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in v7_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in v7_folded.parameters()),
            "31帧流式最大误差": p0b_err,
            "与P0同权重最大差异": p0b_vs_p0,
        }
    )
    results.append(p0b_audit)

    # P1: V7 原生 GRU + 零重训图精简（折 12 个 *0.5 + 删 4 个 ERB 转置，与 P0 同权重）
    v7_clean_folded = fold_bn_and_scale_v7(v7_model).eval()
    p1_path, p1_err, p1_y, p1_s = export_and_verify_31_frames(
        "P1", "P1_v7_clean_native_gru.onnx", v7_model, CleanNativeGRUV7Export(v7_clean_folded)
    )
    p1_vs_p0 = float(max(np.max(np.abs(p1_y - p0_y)), np.max(np.abs(p1_s - p0_s))))
    if p1_vs_p0 >= 1e-5:
        raise AssertionError(f"P1 与 P0 同权重差异过大: {p1_vs_p0:.3e}")
    p1_audit = audit_onnx(p1_path)
    p1_audit.update(
        {
            "编号": "P1",
            "名称": "V7 零重训精简(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in v7_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in v7_clean_folded.parameters()),
            "31帧流式最大误差": p1_err,
            "与P0同权重最大差异": p1_vs_p0,
        }
    )
    results.append(p1_audit)

    # P2: V8 1.82M 方案 B（原生 GRU 版，同口径对照 P0b）
    torch.manual_seed(29)
    v8_cfg = v8_mod.load_config()
    v8_model = v8_mod.SharedTFEnhancerV8ConvGlobal(v8_cfg).eval()
    v8_folded = v8_mod.fold_bn(v8_model).eval()
    p2_path, p2_err, _, _ = export_and_verify_31_frames(
        "P2", "P2_v8_1p8m_native_gru.onnx", v8_model, NativeGRUV8Export(v8_folded)
    )
    p2_audit = audit_onnx(p2_path)
    p2_audit.update(
        {
            "编号": "P2",
            "名称": "V8 1.82M(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in v8_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in v8_folded.parameters()),
            "31帧流式最大误差": p2_err,
        }
    )
    results.append(p2_audit)

    # P3: 2 块浅宽 AB (dim=64, hidden=64, freq=160, ch=192) + 原生 GRU + 精简
    torch.manual_seed(29)
    p3_cfg = v7_mod.Config(
        pattern="AB", dim=64, hidden_dim=64, freq_rank=160, channel_hidden=192, max_memory_bytes=2_000_000
    )
    p3_model = v7_mod.SharedTFEnhancerV7HybridMap(p3_cfg).eval()
    p3_folded = fold_bn_and_scale_v7(p3_model).eval()
    p3_path, p3_err, _, _ = export_and_verify_31_frames(
        "P3", "P3_2blk_w64_conv_gru.onnx", p3_model, CleanNativeGRUV7Export(p3_folded)
    )
    p3_audit = audit_onnx(p3_path)
    p3_audit.update(
        {
            "编号": "P3",
            "名称": "2块浅宽Conv(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in p3_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in p3_folded.parameters()),
            "31帧流式最大误差": p3_err,
        }
    )
    results.append(p3_audit)

    # P4: 2 块浅宽 AB 零 freq-Transpose MatMul + 原生 GRU + 精简
    torch.manual_seed(29)
    p4_model = ShallowMatMulEnhancer(p3_cfg).eval()
    p4_folded = fold_matmul_model(p4_model).eval()
    p4_path, p4_err, _, _ = export_and_verify_31_frames(
        "P4", "P4_2blk_w64_matmul_gru.onnx", p4_model, ShallowMatMulNativeGRUExport(p4_folded)
    )
    p4_audit = audit_onnx(p4_path)
    p4_audit.update(
        {
            "编号": "P4",
            "名称": "2块浅宽MatMul(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in p4_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in p4_folded.parameters()),
            "31帧流式最大误差": p4_err,
        }
    )
    results.append(p4_audit)

    # P5: 2 块浅宽 AB 纯 Cube 因果卷积（零 GRU）
    torch.manual_seed(29)
    p5_model = ShallowTConvEnhancer(p3_cfg, kt=3).eval()
    p5_folded = fold_tconv_model(p5_model).eval()
    p5_path, p5_err, _, _ = export_and_verify_31_frames(
        "P5", "P5_2blk_w64_tconv.onnx", p5_model, ShallowTConvFrameExport(p5_folded)
    )
    p5_audit = audit_onnx(p5_path)
    p5_audit.update(
        {
            "编号": "P5",
            "名称": "2块浅宽(纯Cube因果卷积)",
            "唯一训练参数": sum(p.numel() for p in p5_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in p5_folded.parameters()),
            "31帧流式最大误差": p5_err,
        }
    )
    results.append(p5_audit)

    # P6: ABAB 权重复用宽版 (dim=48, hidden=48, freq=192, ch=192) + 原生 GRU + 精简
    torch.manual_seed(29)
    p6_cfg = v7_mod.Config(
        pattern="ABAB", dim=48, hidden_dim=48, freq_rank=192, channel_hidden=192, max_memory_bytes=2_000_000
    )
    p6_model = v7_mod.SharedTFEnhancerV7HybridMap(p6_cfg).eval()
    p6_folded = fold_bn_and_scale_v7(p6_model).eval()
    p6_path, p6_err, _, _ = export_and_verify_31_frames(
        "P6", "P6_abab_w48_gru.onnx", p6_model, CleanNativeGRUV7Export(p6_folded)
    )
    p6_audit = audit_onnx(p6_path)
    p6_audit.update(
        {
            "编号": "P6",
            "名称": "ABAB权重复用(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in p6_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in p6_folded.parameters()),
            "31帧流式最大误差": p6_err,
        }
    )
    results.append(p6_audit)

    # P7: AABB 连续复用宽版 + 原生 GRU + 精简
    torch.manual_seed(29)
    p7_cfg = v7_mod.Config(
        pattern="AABB", dim=48, hidden_dim=48, freq_rank=192, channel_hidden=192, max_memory_bytes=2_000_000
    )
    p7_model = v7_mod.SharedTFEnhancerV7HybridMap(p7_cfg).eval()
    p7_folded = fold_bn_and_scale_v7(p7_model).eval()
    p7_path, p7_err, _, _ = export_and_verify_31_frames(
        "P7", "P7_aabb_w48_gru.onnx", p7_model, CleanNativeGRUV7Export(p7_folded)
    )
    p7_audit = audit_onnx(p7_path)
    p7_audit.update(
        {
            "编号": "P7",
            "名称": "AABB连续复用(原生GRU)",
            "唯一训练参数": sum(p.numel() for p in p7_model.parameters()),
            "折叠后唯一参数": sum(p.numel() for p in p7_folded.parameters()),
            "31帧流式最大误差": p7_err,
        }
    )
    results.append(p7_audit)

    (OUT_ROOT / "审计明细.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = OUT_ROOT / "编译结果回填模板.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "编号",
                "ONNX文件名",
                "单帧总耗时_ms",
                "Cube耗时占比_%",
                "Vector耗时占比_%",
                "DMA搬运耗时占比_%",
                "实测总SRAM_KB",
                "实测指令SRAM_KB",
                "实测权重存储_KB",
                "是否权重复用(P6/P7)",
                "是否指令复用(P6/P7)",
                "有无CPU/DSP_fallback",
                "报错或备注",
            ]
        )
        for r in results:
            writer.writerow([r["编号"], r["onnx文件"], "", "", "", "", "", "", "", "", "", "", ""])

    for r in results:
        ko = r["关键算子"]
        print(
            f"{r['编号']:3s} | {r['onnx文件']:28s} | params={r['折叠后唯一参数']:7d} | "
            f"nodes={r['总节点数']:3d} (Cube={r['Cube算子数']:2d}, GRU={r['原生GRU节点数']:1d}, Vec={r['Vector算子数']:2d}, Lay={r['搬运重排算子数']:2d}) | "
            f"Tr={ko['Transpose']:2d} Sig={ko['Sigmoid']:1d} Tanh={ko['Tanh']:1d} Mul={ko['Mul']:2d} | "
            f"FLOPs={r['FLOPs每秒_G']:.2f}G/s | W_uniq={r['唯一权重对齐字节_KB']:6.1f}KB W_rd={r['无缓存权重读取每帧_KB']:6.1f}KB | "
            f"Peak={r['活跃张量峰值_KB']:5.1f}KB State={r['DSP状态双向载荷_KB']:5.1f}KB | err={r['31帧流式最大误差']:.2e}"
        )


if __name__ == "__main__":
    main()
