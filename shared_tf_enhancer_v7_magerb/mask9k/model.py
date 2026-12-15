"""独立实验模型。训练沿用原复谱接口，状态使用 [B,N]，每条新流必须清零。"""
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from ..model import Config, SharedTFEnhancerV7MagERB, load_config, split_spec_to_inputs
from .lps import Calibration, append_lps


ARMS = ("T0", "T4p", "T2", "T1", "GTG1")
CONFIG = Path(__file__).resolve().parents[1] / "config_v7xl_4k_mask.yaml"
ARCH = "V7XLMask9k"


class GlobalGate(nn.Module):
    """B 块后按频点调制。零初始化末层让门值从 1 起步。"""
    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(48, 1, 1)
        self.gru = nn.GRU(176, 48)
        self.expand = nn.Linear(48, 176)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, z, h):
        seq = self.reduce(z).squeeze(1).permute(2, 0, 1)
        seq, h = self.gru(seq, h.unsqueeze(0))
        gain = 2 * torch.sigmoid(self.expand(seq))
        return z * gain.permute(1, 2, 0).unsqueeze(1), h.squeeze(0)


class Mask9k(SharedTFEnhancerV7MagERB):
    def __init__(self, arm, calibration=None):
        super().__init__(load_config(CONFIG))
        if arm not in ARMS:
            raise ValueError(f"未知实验组 {arm}")
        if (arm == "T4p" and not isinstance(calibration, Calibration)) or (
                arm != "T4p" and calibration is not None):
            raise ValueError("仅 T4p 必须提供训练集校准常数")
        self.arm = arm
        self.calibration = calibration
        if arm == "T4p":
            self.low_encoder = nn.Conv2d(6, 48, (3, 1), padding=(1, 0))
        elif arm == "T1":
            self.low_encoder = nn.Conv2d(4, 48, (3, 3), padding=(1, 0))
        elif arm == "T2":
            self.low_head = nn.Conv2d(48, 2, (3, 3), padding=(1, 0))
        elif arm == "GTG1":
            self.gtg = GlobalGate()
        self.base_size = 4 * 32 * 176
        self.extra_size = {"T1": 4*128*2, "T2": 48*128*2, "GTG1": 48}.get(arm, 0)

    def initial_state(self, batch_size=1):
        return self.low_encoder.weight.new_zeros(batch_size, self.base_size + self.extra_size)

    def features(self, low):
        return append_lps(low, self.calibration) if self.arm == "T4p" else low

    def _run(self, low, high, phase, state, *, single_frame=False):
        b = low.shape[0]
        hidden = state[:, :self.base_size].reshape(b, 128, 176, 1)
        extra = state[:, self.base_size:] if self.extra_size else None
        if self.arm == "T1":
            low = torch.cat((extra.reshape(b, 4, 128, 2), low), dim=-1)
            extra = low[..., -2:].reshape(b, -1)
        z = self.encode_split(low, high)
        states = []
        for key, h in zip(self.config.pattern, self.split_state(hidden)):
            block = self.blocks[key]
            if single_frame:
                h0 = h.reshape(1, 32, 176).transpose(1, 2)
                z, h = block.frame_native_gru(z, h0, use_freq_gemm=True)
            else:
                z, h = block(z, h)
            states.append(h.flatten(1))
            if key == "B" and self.arm == "GTG1":
                z, extra = self.gtg(z, extra)
        if extra is not None and self.arm != "T2":
            states.append(extra)
        if self.arm == "T2":
            hist = torch.cat((extra.reshape(b, 48, 128, 2), z[:, :, :128]), dim=-1)
            states.append(hist[..., -2:].reshape(b, -1))
            lo = self.low_head(hist)
            gain = self.erb.decode_high(self.high_head(z[:, :, 128:]))
            mag = high * gain
            y = torch.cat((lo, mag * phase), dim=2)
            aux = dict(low_spectrum=lo, high_gain=gain, high_mag_out=mag)
        else:
            y, aux = self.output_spectrum(z, high, phase)
        return y, torch.cat(states, dim=1), aux

    def forward(self, x, states=None, return_aux=False, *, high_mag=None,
                high_ref_phase=None, mag_mode="exact"):
        if x.ndim == 5:
            if x.shape[1] != 2 or high_mag is not None or high_ref_phase is not None:
                raise ValueError("整谱输入只接受 FB、VPU 双通道")
            x, high_mag, high_ref_phase = split_spec_to_inputs(x, (0,), 0, mode=mag_mode)
        elif high_mag is None or high_ref_phase is None:
            raise ValueError("分频输入缺少高频幅度或参考相位")
        self._validate_split_inputs(x, high_mag, high_ref_phase)
        if states is None:
            states = self.initial_state(x.shape[0])
        if (states.shape != (x.shape[0], self.base_size + self.extra_size)
                or states.dtype != x.dtype or states.device != x.device):
            raise ValueError("流式状态的形状、精度或设备不匹配")
        result = self._run(self.features(x), high_mag, high_ref_phase, states)
        return result if return_aux else result[:2]

    def checkpoint(self):
        return dict(architecture=ARCH, arm=self.arm, config=asdict(self.config),
                    calibration=asdict(self.calibration) if self.calibration else None,
                    model=self.state_dict())


def _check(ckpt, architecture):
    if ckpt.get("architecture") != architecture or Config(**ckpt["config"]) != load_config(CONFIG):
        raise ValueError("架构或配置不符，须为双麦 V7 XL 4k Mask")


def warm_start(ckpt, arm, calibration=None):
    """严格加载未折叠的标准 V7MagERB 权重。禁止借用 Map 或其他组权重。"""
    _check(ckpt, "V7MagERB")
    model = Mask9k(arm, calibration)
    weights = dict(ckpt["model"])
    # 只允许改动下列张量。先用原模型校验全套权重和 BN 缓冲区。
    SharedTFEnhancerV7MagERB(model.config).load_state_dict(weights, strict=True)
    if arm in ("T4p", "T1", "T2"):
        key = "low_head.weight" if arm == "T2" else "low_encoder.weight"
        src = weights[key]
        dst = torch.zeros_like(model.state_dict()[key])
        dst[:, :src.shape[1], :, -1:] = src
        weights[key] = dst
    if arm == "GTG1":
        weights.update({"gtg." + key: v for key, v in model.gtg.state_dict().items()})
    model.load_state_dict(weights, strict=True)
    return model


def restore(ckpt):
    _check(ckpt, ARCH)
    cal = ckpt["calibration"]
    model = Mask9k(ckpt["arm"], Calibration(**cal) if cal is not None else None)
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def parameter_groups(model, lr, gtg_factor=3.0):
    """构造 AdamW 参数组。训练日程按相同比例缩放各组学习率。"""
    base = [p for name, p in model.named_parameters() if not name.startswith("gtg.")]
    groups = [dict(params=base, lr=lr)]
    if model.arm == "GTG1":
        groups.append(dict(params=list(model.gtg.parameters()), lr=lr * gtg_factor))
    return groups
