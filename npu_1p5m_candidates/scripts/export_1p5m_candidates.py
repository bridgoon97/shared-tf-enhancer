"""导出面向 1.5 MB / 6–7 ms 目标的闭环复测探针包（V7_opt、S2、S4）。

特点：
1. 全部采用原生 ONNX GRU（seq_len=1, batch=160），并自动置空未消费的 GRU output[0] (Y)。
2. 全部启用 opt1（ERB 单帧零转置）、opt2（折叠 0.5 残差缩放）与 opt3（freq 支路 Gemm）。
3. S2 与 S4 令 dim=hidden_dim=32 并移除 proj 过渡层，将 ~80% 权重精准投入低复用 GlobalConvMixer、
   宽 freq Gemm 与 0–4 kHz LowFreqHarmonicHead，守住 <= 1.50 MB 规划内存与 6–7 ms 预测耗时。
4. 全部通过 31 帧 ORT 连续流式等价校验（< 1e-5）及按 64 MHz 实测定律的逐节点周期预测。
"""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

_HERE = Path(__file__).resolve()
_PROJECT_ROOT = None
for _cand in (_HERE.parents[2], _HERE.parents[3], Path.cwd()):
    if (_cand / "shared_tf_enhancer_v7_hybridmap").is_dir():
        _PROJECT_ROOT = _cand
        break
if _PROJECT_ROOT is None:
    raise RuntimeError("未找到 shared_tf_enhancer_v7_hybridmap 目录")
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from shared_tf_enhancer_v7_hybridmap import model as v7_mod
from shared_tf_enhancer_v7_hybridmap.export_onnx import strip_unused_gru_y_outputs
from shared_tf_enhancer_v7_hybridmap.resource_audit import audit as v7_audit
from shared_tf_enhancer_v8_convglobal.model import GlobalConvMixer, LowFreqHarmonicHead

OUT_ROOT = _HERE.parents[1]
ONNX_DIR = OUT_ROOT / "onnx"


@dataclass(frozen=True)
class CandidateConfig:
    num_mics: int = 2
    reference_mic: int = 0
    num_freqs: int = 160
    low_bins: int = 128
    high_bands: int = 32
    initial_gain: float = 0.3
    dim: int = 32
    hidden_dim: int = 32
    freq_rank: int = 256
    channel_hidden: int = 160
    pattern: str = "AB"
    global_after_blocks: tuple[int, ...] = (0, 1)
    global_proj_dim: int = 16
    global_dim: int = 48
    global_hidden: int = 96
    low_head_freq_rank: int = 224
    low_head_kernel: int = 5
    residual_scale: float = 0.5
    sample_rate: int = 16000
    hop_length: int = 160
    norm_eps: float = 1e-5
    max_flops_per_second: int = 6_000_000_000
    max_memory_bytes: int = 1_500_000
    instruction_task_reserve_bytes: int = 319028
    weight_bytes_per_element: int = 1
    dequant_bytes_per_output_channel: int = 8
    bias_bytes_per_element: int = 4
    state_storage: str = "dsp_owned"
    other_runtime_reserve_bytes: int = 0


class NoProjBlock(nn.Module):
    """C == H 时去掉 proj 过渡层的时频块，直接由 GRU 输出进残差相加，消除瘦卷积转格式税。"""

    def __init__(self, c: CandidateConfig):
        super().__init__()
        if c.dim != c.hidden_dim:
            raise ValueError("NoProjBlock 要求 dim == hidden_dim")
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

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.scale * self.freq(z.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        z = z + self.scale * self.channel(z)
        b, d, f, t = z.shape
        v = self.time_norm(z)
        v, h = self.gru(
            v.permute(0, 2, 3, 1).reshape(b * f, t, d),
            h[..., 0].permute(0, 2, 1).reshape(1, b * f, -1),
        )
        v = v.reshape(b, f, t, -1).permute(0, 3, 1, 2)
        h = h[0].reshape(b, f, -1).permute(0, 2, 1).unsqueeze(-1)
        # 无 proj：残差直接加 GRU 输出（注：训练期保留 scale=1.0 以便部署零 Mul；此处用 1.0）
        return z + v, h


class LowReuse1p5MEnhancer(nn.Module):
    """面向 1.5 MB / 6–7 ms 的低复用扩容架构：少块窄主干（去 proj）+ GlobalConvMixer + 低频精修头。"""

    def __init__(self, config: CandidateConfig):
        super().__init__()
        self.config = config
        c = config
        self.erb = v7_mod.ERBTransform(output_freqs=c.num_freqs, low_bins=c.low_bins)
        self.encoder = nn.Conv2d(2 * c.num_mics, c.dim, (3, 1), padding=(1, 0))
        self.blocks = nn.ModuleDict({k: NoProjBlock(c) for k in dict.fromkeys(c.pattern)})
        self.global_mixers = nn.ModuleDict({str(i): GlobalConvMixer(c) for i in c.global_after_blocks})
        self.low_head = LowFreqHarmonicHead(c)
        self.high_head = nn.Conv2d(c.dim, 1, (3, 1), padding=(1, 0))
        nn.init.normal_(self.high_head.weight, std=1e-3)
        with torch.no_grad():
            self.high_head.bias.fill_(c.initial_gain)

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        c = self.config
        return self.encoder.weight.new_zeros(batch_size, c.hidden_dim * len(c.pattern), c.num_freqs, 1)

    def expand_high_gain(self, band_gain: torch.Tensor) -> torch.Tensor:
        if band_gain.shape[-1] == 1:
            lead, bands = band_gain.shape[:-2], band_gain.shape[-2]
            return F.linear(band_gain.reshape(-1, bands), self.erb.synthesis_matrix).reshape(*lead, -1, 1)
        return F.linear(band_gain.transpose(-1, -2), self.erb.synthesis_matrix).transpose(-1, -2)

    def forward(self, x: torch.Tensor, states: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        b, _, _, _, t = x.shape
        state = self.initial_state(b) if states is None else states
        ref = x[:, c.reference_mic]
        z = self.encoder(self.erb.encode(x.reshape(b, 2 * c.num_mics, 256, t)))
        out_states = []
        for idx, (key, part) in enumerate(zip(c.pattern, torch.split(state, c.hidden_dim, dim=1))):
            z, part = self.blocks[key](z, part)
            out_states.append(part)
            tag = str(idx)
            if tag in self.global_mixers:
                z = self.global_mixers[tag](z)
        low = c.low_bins
        low_spec = self.low_head(z[:, :, :low])
        high_gain = self.expand_high_gain(self.high_head(z[:, :, low:]))
        y = torch.cat((low_spec, ref[:, :, low:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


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


def fold_candidate_all(model: LowReuse1p5MEnhancer) -> LowReuse1p5MEnhancer:
    """折叠全网 BN 与全部 residual_scale (0.5)，做到部署图零归一化、零残差 Mul。"""
    res = copy.deepcopy(model)
    for blk in res.blocks.values():
        _fuse_seq_conv_bn(blk.freq)
        _fuse_seq_conv_bn(blk.channel)
        s = blk.scale
        _scale_conv(blk.freq[3], s)
        _scale_conv(blk.channel[3], s)
        blk.scale = 1.0
        bn = blk.time_norm
        if isinstance(bn, nn.BatchNorm2d):
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shift = bn.bias - scale * bn.running_mean
            with torch.no_grad():
                w = blk.gru.weight_ih_l0
                blk.gru.bias_ih_l0 += w @ shift
                w.mul_(scale)
            blk.time_norm = nn.Identity()
    for mixer in res.global_mixers.values():
        _fuse_seq_conv_bn(mixer.proj_in)
        _fuse_seq_conv_bn(mixer.mlp)
        _fuse_seq_conv_bn(mixer.proj_out)
        _scale_conv(mixer.proj_out[0], mixer.scale)
        mixer.scale = 1.0
    lh = res.low_head
    _fuse_seq_conv_bn(lh.freq_refine)
    _fuse_seq_conv_bn(lh.local_conv)
    _scale_conv(lh.freq_refine[3], lh.scale)
    _scale_conv(lh.local_conv[0], lh.scale)
    lh.scale = 1.0
    return res


class CandidateOptFrameExport(nn.Module):
    """单帧部署图：原生 GRU + opt1/2/3（freq 与 low_head.freq_refine 均走零转置 Gemm）。"""

    def __init__(self, folded: LowReuse1p5MEnhancer):
        super().__init__()
        self.model = folded

    @staticmethod
    def _freq_gemm(z: torch.Tensor, seq: nn.Sequential) -> torch.Tensor:
        _, d, f, _ = z.shape
        c1, c2 = seq[0], seq[3]
        zf = z.reshape(d, f)
        zf = F.relu(F.linear(zf, c1.weight[:, :, 0, 0], c1.bias))
        return F.linear(zf, c2.weight[:, :, 0, 0], c2.bias).reshape(1, d, f, 1)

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
            z = z + self._freq_gemm(z, blk.freq)
            z = z + blk.channel(z)
            _, d, f, _ = z.shape
            x_in = z.reshape(1, d, f).transpose(1, 2)
            prev_bf = blk.gru.batch_first
            blk.gru.batch_first = False
            try:
                _, hn = blk.gru(x_in, h0)
            finally:
                blk.gru.batch_first = prev_bf
            new_h = hn.transpose(1, 2).reshape(1, c.hidden_dim, f, 1)
            z = z + new_h
            out_states.append(new_h)
            tag = str(idx)
            if tag in m.global_mixers:
                mx = m.global_mixers[tag]
                g = mx.proj_in(z).reshape(1, mx.flat_dim, 1, 1)
                g = mx.mlp(g).reshape(1, mx.proj_dim, f, 1)
                z = z + mx.proj_out(g)
        low = c.low_bins
        zl = z[:, :, :low]
        lh = m.low_head
        zl = zl + self._freq_gemm(zl, lh.freq_refine)
        zl = zl + lh.local_conv(zl)
        low_spec = lh.out(zl)
        high_gain = m.expand_high_gain(m.high_head(z[:, :, low:]))
        y = torch.cat((low_spec, ref[:, :, low:] * high_gain), dim=2)
        return y, torch.cat(out_states, dim=1)


# ---------------------------------------------------------------------------
# 基于 64 MHz 完整版芯片定律（含原生 GRU 0-cycle 误差）的自动逐图周期预估器
# ---------------------------------------------------------------------------
BW = 700.0 / 64.0


def _al16(x: int) -> int:
    return ((x + 15) // 16) * 16


def _al8(x: int) -> int:
    return ((x + 7) // 8) * 8


def _mte(nb: float) -> int:
    return math.ceil(nb / BW)


def _ntot(mte: int, cube: int = 0, vec: int = 0, gru: bool = False) -> int:
    mx = max(mte, cube + vec) if gru else max(mte, cube, vec)
    return math.ceil(mx / 0.7) + 220


def predict_64mhz_cycles(path: Path) -> dict[str, Any]:
    """按 芯片64MHz时延计算定律_完整版 逐 ONNX 节点预测 64 MHz 耗时（含自动插入的 TD/Quant）。"""
    g = onnx.shape_inference.infer_shapes(onnx.load(str(path)), strict_mode=True, data_prop=True).graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.input, *g.value_info, *g.output]}
    consts = {v.name: numpy_helper.to_array(v) for v in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            attr = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            consts[n.output[0]] = numpy_helper.to_array(attr["value"])
    for k, arr in consts.items():
        shapes[k] = list(arr.shape)

    # 判断每个张量的消费者类型，决定是否需要退出 Cube 量化格式（插 y_Transdata）或进入 Cube（插 x_TD + x_Quant）
    prod = {}
    cons: dict[str, list[str]] = {}
    for n in g.node:
        for o in n.output:
            if o:
                prod[o] = n.op_type
        for i in n.input:
            if i and i not in consts:
                cons.setdefault(i, []).append(n.op_type)

    CUBE_TYPES = {"Conv", "Gemm", "MatMul"}
    by_cat: Counter[str] = Counter()

    def elems(name: str) -> int:
        return math.prod(shapes[name])

    def _trace_non_reshape_prod(tname: str) -> str:
        cur = tname
        for _ in range(4):
            op = prod.get(cur, "INPUT")
            if op in ("Reshape", "Relu"):
                # 找到该节点输入继续向上追
                for nn_ in g.node:
                    if cur in nn_.output:
                        cur = nn_.input[0]
                        break
                else:
                    return op
            else:
                return op
        return prod.get(cur, "INPUT")

    def _trace_non_reshape_cons(tname: str) -> list[str]:
        res = []
        queue = [tname]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for nn_ in g.node:
                if cur in nn_.input:
                    if nn_.op_type in ("Reshape", "Relu"):
                        for o in nn_.output:
                            if o:
                                queue.append(o)
                    else:
                        res.append(nn_.op_type)
        return res

    for n in g.node:
        op = n.op_type
        if op in ("Constant", "Reshape", "Relu", "Identity"):
            continue
        if op == "Conv":
            x_name, w_name = n.input[0], n.input[1]
            xs, ws, ys = shapes[x_name], shapes[w_name], shapes[n.output[0]]
            h, w_dim, cin, cout, kh, kw = ys[2], ys[3], ws[1], ws[0], ws[2], ws[3]
            cube = (h * w_dim * kh * kw * _al16(cin) * _al8(cout)) // 128
            c_ops = _trace_non_reshape_cons(n.output[0])
            stay_cube = bool(c_ops) and all(co in ("Conv", "Gemm") for co in c_ops)
            p_op = _trace_non_reshape_prod(x_name)
            from_cube = p_op in ("Conv", "Gemm")
            b_in = elems(x_name) * 1
            b_wt = elems(w_name) * 1 + 12 * cout
            b_out = elems(n.output[0]) * (1 if stay_cube else 2)
            by_cat["Conv"] += _ntot(_mte(b_in + b_wt + b_out), cube, 0)
            if not from_cube:
                ne = elems(x_name)
                by_cat["Transdata"] += _ntot(_mte(4 * ne))
                by_cat["AscendQuant"] += _ntot(_mte(3 * ne), 0, math.ceil(ne / 8))
            if not stay_cube:
                ne = elems(n.output[0])
                by_cat["Transdata"] += _ntot(_mte(4 * ne))
        elif op == "Gemm":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            x_name, w_name = n.input[0], n.input[1]
            xs, ws = shapes[x_name], shapes[w_name]
            m, k = (xs[1], xs[0]) if attrs.get("transA", 0) else (xs[0], xs[1])
            n_dim = ws[0] if attrs.get("transB", 0) else ws[1]
            cube = (m * _al16(k) * _al16(n_dim)) // 128
            c_ops = _trace_non_reshape_cons(n.output[0])
            stay_cube = bool(c_ops) and all(co in ("Conv", "Gemm") for co in c_ops)
            p_op = _trace_non_reshape_prod(x_name)
            from_cube = p_op in ("Conv", "Gemm")
            b_in = m * k * 1
            b_wt = k * n_dim * 1 + 12 * n_dim
            b_out = m * n_dim * (1 if stay_cube else 2)
            by_cat["Gemm"] += _ntot(_mte(b_in + b_wt + b_out), cube, 0)
            if not from_cube:
                ne = m * k
                by_cat["Transdata"] += _ntot(_mte(4 * ne))
                by_cat["AscendQuant"] += _ntot(_mte(3 * ne), 0, math.ceil(ne / 2.909))
            if not stay_cube:
                ne = m * n_dim
                by_cat["Transdata"] += _ntot(_mte(4 * ne))
        elif op == "MatMul":
            x_name, w_name = n.input[0], n.input[1]
            xs, ws = shapes[x_name], shapes[w_name]
            m, k, n_dim = xs[-2], xs[-1], ws[-1]
            cube = (m * _al16(k) * _al16(n_dim)) // 128
            b_tot = m * k + k * n_dim + m * n_dim * 2
            by_cat["MatMul"] += _ntot(_mte(b_tot), cube, 0)
            by_cat["Transdata"] += _ntot(_mte(4 * m * k)) + _ntot(_mte(4 * m * n_dim))
            by_cat["AscendQuant"] += _ntot(_mte(3 * m * k), 0, math.ceil(m * k / 2.909))
        elif op == "GRU":
            xs, ws, rs = shapes[n.input[0]], shapes[n.input[1]], shapes[n.input[2]]
            seq, F_dim, C_dim = xs
            _, _, H_dim = rs
            cube = (F_dim * (_al16(C_dim) + _al16(H_dim)) * _al16(3 * H_dim)) // 128
            vec = math.ceil(0.828125 * F_dim * H_dim)
            wt_b = (C_dim + H_dim) * 3 * H_dim * 2 + 6 * H_dim * 4
            has_y = bool(n.output[0])
            io_b = F_dim * (C_dim + H_dim * (3 if has_y else 2)) * 2
            by_cat["GRU"] += _ntot(_mte(wt_b + io_b), cube, vec, gru=True)
            # x_fractal_TD + h_fractal_TD + hout_fractal_TD (+ optional y_fractal_TD)
            by_cat["Transdata"] += _ntot(_mte(4 * F_dim * C_dim)) + _ntot(_mte(4 * F_dim * H_dim)) * (3 if has_y else 2)
        elif op in ("Add", "Mul", "Sub"):
            n_in = sum(elems(i) for i in n.input if i and i not in consts)
            n_out = elems(n.output[0])
            by_cat[op] += _ntot(_mte(2 * (n_in + n_out)), 0, math.ceil(n_out / 16))
        elif op in ("Transpose", "Split", "Concat", "Slice"):
            n_out = sum(elems(o) for o in n.output if o)
            by_cat[op] += _ntot(_mte(4 * n_out))
        else:
            raise ValueError(f"未覆算子: {op}")

    tot = sum(by_cat.values())
    return {
        "预测总cycles": tot,
        "预测耗时_ms": round(tot / 64000.0 + 0.200, 2),
        "分算子预测cycles": dict(by_cat),
    }


def export_and_verify(
    tag: str,
    filename: str,
    full_model: nn.Module,
    frame_model: nn.Module,
    cfg: Any,
) -> dict[str, Any]:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    path = ONNX_DIR / filename
    full_model.eval()
    frame_model.eval()
    init_state = full_model.initial_state(1)
    dummy_x = torch.randn(1, 2 * cfg.num_mics, 256, 1)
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
    proto = onnx.load(str(path))
    stripped = strip_unused_gru_y_outputs(proto)
    if stripped:
        onnx.save(proto, str(path))
    onnx.checker.check_model(proto)

    # 31 帧非零初始状态流式等价校验
    torch.manual_seed(1009)
    sample = torch.randn(1, cfg.num_mics, 2, 256, 31)
    s0 = torch.randn_like(init_state) * 0.1
    with torch.no_grad():
        ref_y, ref_s = full_model(sample, s0)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    cur = s0.numpy()
    ys = []
    for t in range(31):
        frame = sample[..., t : t + 1].reshape(1, 2 * cfg.num_mics, 256, 1).numpy()
        yt, cur = sess.run(None, {"spec_frame": frame, "state": cur})
        ys.append(yt)
    actual_y = np.concatenate(ys, axis=-1)
    err = float(max(np.max(np.abs(actual_y - ref_y.numpy())), np.max(np.abs(cur - ref_s.numpy()))))
    if err >= 1e-5:
        raise AssertionError(f"{tag} 31 帧误差超标: {err:.3e}")

    aud = v7_audit(str(path), cfg)
    pred = predict_64mhz_cycles(path)
    return {
        "编号": tag,
        "onnx文件": filename,
        "置空未用GRU_Y数": stripped,
        "可训练参数": sum(p.numel() for p in full_model.parameters()),
        "折叠后参数": sum(p.numel() for p in frame_model.model.parameters()),
        "总节点数": len(proto.graph.node),
        "算子计数": aud["算子计数"],
        "FLOPs每秒_G": round(aud["FLOPs每秒音频"] / 1e9, 3),
        "权重对齐_KB": round(aud["按initializer共享的常量对齐字节"] / 1024, 1),
        "活跃峰值_KB": round(aud["图活跃张量峰值字节_含部分IO状态"] / 1024, 1),
        "DSP状态双向_KB": round(aud["状态持久缓冲字节"] / 1024, 1),
        "规划总内存_MB": round(aud["规划总内存字节"] / 1_000_000, 3),
        "内存达标": aud["规划内存预算通过"],
        "31帧ORT最大误差": err,
        "输入state形状": list(init_state.shape),
        "定律预测_64MHz": pred,
    }


def main() -> None:
    torch.set_num_threads(1)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. V7_opt: 原版 V7 + 原生 GRU + 置空死 Y + opt1/2/3（零重训锚点）
    torch.manual_seed(29)
    v7_cfg = v7_mod.load_config()
    v7_m = v7_mod.SharedTFEnhancerV7HybridMap(v7_cfg).eval()
    v7_f = v7_mod.fold_bn(v7_m, fold_scale=True).eval()
    rows.append(
        export_and_verify(
            "V7_opt",
            "V7_opt_native_gru.onnx",
            v7_m,
            v7_mod.FrameExport(v7_f, unfold_gru=False, use_freq_gemm=True),
            v7_cfg,
        )
    )

    # 2. S2: 2 块 AB (C=32, H=32, 去 proj, f256, ch160) + 2xGlobal(48->96->48) + LowHead(224)
    torch.manual_seed(29)
    s2_cfg = CandidateConfig(
        pattern="AB",
        freq_rank=256,
        channel_hidden=160,
        global_after_blocks=(0, 1),
        global_proj_dim=16,
        global_dim=48,
        global_hidden=96,
        low_head_freq_rank=224,
        low_head_kernel=5,
        max_memory_bytes=1_500_000,
    )
    s2_m = LowReuse1p5MEnhancer(s2_cfg).eval()
    s2_f = fold_candidate_all(s2_m).eval()
    rows.append(
        export_and_verify(
            "S2",
            "S2_1p5m_2blk_2glb_lh.onnx",
            s2_m,
            CandidateOptFrameExport(s2_f),
            s2_cfg,
        )
    )

    # 3. S4: 3 块 ABC (C=32, H=32, 去 proj, f192, ch128) + 1xGlobal(96->192->96) + LowHead(192)
    torch.manual_seed(29)
    s4_cfg = CandidateConfig(
        pattern="ABC",
        freq_rank=192,
        channel_hidden=128,
        global_after_blocks=(1,),
        global_proj_dim=16,
        global_dim=96,
        global_hidden=192,
        low_head_freq_rank=192,
        low_head_kernel=5,
        max_memory_bytes=1_500_000,
    )
    s4_m = LowReuse1p5MEnhancer(s4_cfg).eval()
    s4_f = fold_candidate_all(s4_m).eval()
    rows.append(
        export_and_verify(
            "S4",
            "S4_1p5m_3blk_1glb_lh.onnx",
            s4_m,
            CandidateOptFrameExport(s4_f),
            s4_cfg,
        )
    )

    (OUT_ROOT / "审计与64MHz预测明细.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (OUT_ROOT / "芯片复测回填表.csv").open("w", encoding="utf-8-sig", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "编号",
                "ONNX文件名",
                "定律预测_ms",
                "芯片实测_ms",
                "实测totalcycle",
                "实测mte_bound_cycle",
                "实测cubevec_bound_cycle",
                "是否出现GRU_y_TD",
                "实测总SRAM_KB",
                "备注",
            ]
        )
        for r in rows:
            w.writerow([r["编号"], r["onnx文件"], r["定律预测_64MHz"]["预测耗时_ms"], "", "", "", "", "", "", ""])

    for r in rows:
        p = r["定律预测_64MHz"]
        ops = r["算子计数"]
        print(
            f"{r['编号']:6s} | {r['onnx文件']:26s} | P={r['折叠后参数']:7d} | nodes={r['总节点数']:3d} "
            f"(Conv={ops.get('Conv',0):2d} Gemm={ops.get('Gemm',0):2d} GRU={ops.get('GRU',0)} Tr={ops.get('Transpose',0):2d} Mul={ops.get('Mul',0)}) | "
            f"FLOPs={r['FLOPs每秒_G']:.2f}G/s | W={r['权重对齐_KB']:.0f}KB Peak={r['活跃峰值_KB']:.0f}KB Mem={r['规划总内存_MB']:.3f}MB (ok={r['内存达标']}) | "
            f"pred={p['预测总cycles']:6d}cyc ({p['预测耗时_ms']:.2f}ms) | err={r['31帧ORT最大误差']:.2e}"
        )


if __name__ == "__main__":
    main()
