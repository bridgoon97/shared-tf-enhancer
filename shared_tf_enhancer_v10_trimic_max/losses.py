"""V9 TriMic 损失函数：兼容 V7/V8，新增 FF SNR 门控复谱、独立 GD/IF、STFT 自一致性与 CMVN log-Mel。"""
from dataclasses import dataclass
import math
from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LossConfig:
    compression: float = 0.3
    complex_weight: float = 0.3
    magnitude_weight: float = 0.7
    power_epsilon: float = 1e-8
    scale_floor: float = 0.1

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("损失配置必须有限")
        if not 0 < self.compression <= 1:
            raise ValueError("compression须在(0,1]")
        if self.complex_weight <= 0 or self.magnitude_weight < 0:
            raise ValueError("复谱权重必须为正，幅度权重不能为负")
        if self.power_epsilon <= 0 or self.scale_floor <= 0:
            raise ValueError("数值保护与尺度下限必须为正")


class MappingSpectralLoss(nn.Module):
    """输入为[B,2,256,T]的原尺度目标谱与预测谱。"""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or LossConfig()

    def forward(self, prediction, target, lengths=None, normalization_scale=None, **_ignored):
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError("预测与目标须具有相同的[B,2,256,T]形状")
        b, ri, freq, frames = prediction.shape
        if ri != 2 or freq != 256 or b < 1 or frames < 1:
            raise ValueError("复谱形状必须为[B,2,256,T]，且B/T非空")
        if not prediction.is_floating_point() or not target.is_floating_point():
            raise ValueError("预测和目标须为浮点实虚张量")
        if target.device != prediction.device:
            raise ValueError("预测与目标须在同一设备")
        dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
        pred, ref = prediction.to(dtype), target.detach().to(dtype)
        if lengths is None:
            lengths = torch.full((b,), frames, device=pred.device, dtype=torch.long)
        else:
            lengths = torch.as_tensor(lengths, device=pred.device)
            if lengths.shape != (b,) or lengths.dtype not in (torch.int32, torch.int64):
                raise ValueError("lengths须为[B]整数帧数")
            if bool(((lengths < 1) | (lengths > frames)).any()):
                raise ValueError("每条样本须含1至T个有效帧")
        valid = torch.arange(frames, device=pred.device)[None, :] < lengths[:, None]
        valid_ri = valid[:, None, None, :]
        pred = torch.where(valid_ri, pred, torch.zeros_like(pred))
        ref = torch.where(valid_ri, ref, torch.zeros_like(ref))
        count = lengths.to(dtype) * freq
        c = self.config
        if normalization_scale is None:
            scale = (ref.square().sum((1, 2, 3)) / count).sqrt()
        else:
            scale = torch.as_tensor(normalization_scale, device=pred.device, dtype=dtype)
            if scale.shape != (b,) or not bool(torch.isfinite(scale).all()) or bool((scale < 0).any()):
                raise ValueError("normalization_scale须为[B]有限非负谱RMS")
        scale = scale.detach().clamp_min(c.scale_floor)
        pred, ref = pred / scale[:, None, None, None], ref / scale[:, None, None, None]

        def compress(z):
            power = z.square().sum(1)
            smooth = power + c.power_epsilon
            complex_value = z * smooth.pow((c.compression - 1) / 2)[:, None]
            magnitude = smooth.pow(c.compression / 2) - c.power_epsilon ** (c.compression / 2)
            return complex_value, magnitude

        pc, pm = compress(pred)
        tc, tm = compress(ref)
        per_bin_complex = (pc - tc).square().sum(1)
        per_bin_mag = (pm - tm).square()
        valid_spectrum = valid[:, None, :]
        lc = ((per_bin_complex * valid_spectrum).sum((1, 2)) / count).mean()
        lm = ((per_bin_mag * valid_spectrum).sum((1, 2)) / count).mean()
        total = c.complex_weight * lc + c.magnitude_weight * lm
        return total, {
            "压缩复谱": lc.detach(),
            "压缩幅度": lm.detach(),
            "归一化尺度均值": scale.mean().detach(),
        }


def spec_to_waveform(spec_ri_nodc, n_fft=512, hop_length=160, win_length=480, center=False):
    """将去DC、保留Nyquist的复谱[B,2,F,T]合成为时域波形[B,L]。"""
    if spec_ri_nodc.ndim != 4 or spec_ri_nodc.shape[1] != 2:
        raise ValueError("输入复谱形状须为[B,2,F,T]")
    b, _, freq, frames = spec_ri_nodc.shape
    if freq != n_fft // 2:
        raise ValueError(f"去DC频点数应为{n_fft // 2}，收到{freq}")
    dtype = spec_ri_nodc.dtype
    device = spec_ri_nodc.device
    dc = torch.zeros((b, 2, 1, frames), device=device, dtype=dtype)
    full = torch.cat((dc, spec_ri_nodc), dim=2)
    complex_spec = torch.complex(full[:, 0], full[:, 1])

    win = torch.hann_window(win_length, periodic=True, device=device, dtype=dtype)
    left = (n_fft - win_length) // 2
    win_pad = F.pad(win, (left, n_fft - win_length - left))

    frame_time = torch.fft.irfft(complex_spec, n=n_fft, dim=1) * win_pad[None, :, None]
    out_len = (frames - 1) * hop_length + n_fft
    wav = F.fold(
        frame_time,
        output_size=(1, out_len),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).squeeze(1).squeeze(1)
    env_frames = win_pad.square()[None, :, None].expand(1, n_fft, frames)
    env = F.fold(
        env_frames,
        output_size=(1, out_len),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).squeeze(1).squeeze(1)

    if center:
        trim = n_fft // 2
        if out_len <= 2 * trim:
            raise ValueError("center=True时帧数过短，无法裁去两端填充")
        wav = wav[:, trim:-trim]
        env = env[:, trim:-trim]
    return torch.where(env > 1e-6, wav / env.clamp_min(1e-6), torch.zeros_like(wav))


def _build_mel_filterbank(n_fft=512, sample_rate=16000, n_mels=80, fmin=50.0, fmax=7600.0):
    """构造行归一化的三角 Mel 滤波器组 [n_mels, n_fft//2 + 1]，纯 PyTorch 实现。"""
    def hz_to_mel(hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=torch.float64)
    m_min, m_max = hz_to_mel(fmin), hz_to_mel(fmax)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float64)
    hz_pts = torch.tensor([mel_to_hz(float(m)) for m in m_pts], dtype=torch.float64)

    fb = torch.zeros((n_mels, n_freqs), dtype=torch.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / (center - left).clamp_min(1e-9)
        down = (right - freqs) / (right - center).clamp_min(1e-9)
        tri = torch.minimum(up, down).clamp_min(0.0)
        s = tri.sum()
        if s > 0:
            tri = tri / s
        fb[m] = tri
    return fb


@dataclass(frozen=True)
class HarmonicHybridLossConfig:
    """V9 TriMic 阶段1谐波混合损失配置：支持 FF SNR 门控复谱、独立 GD/IF、STFT 自一致性与 CMVN log-Mel。"""
    compression: float = 0.3
    power_epsilon: float = 1e-3
    scale_floor: float = 0.1
    pure_noise_scale: Optional[float] = None
    norm_type: str = "charbonnier"
    charbonnier_eps: float = 2e-3

    low_bins: int = 128
    low_complex_bins: int = 48
    harmonic_start_bin: int = 9
    harmonic_end_bin: int = 112
    harmonic_band_weight: float = 1.5
    high_band_weight: float = 1.3

    low_complex_weight: float = 0.35
    mid_complex_weight: float = 0.08
    high_complex_weight: float = 0.0
    magnitude_weight: float = 0.7
    lin_mag_weight: float = 0.1
    under_est_weight: float = 1.0
    high_under_est_weight: float = 1.35
    high_under_est_start_bin: int = 64
    silent_frame_over_est_weight: float = 1.4
    valley_over_est_weight: float = 1.0
    leak_topk_weight: float = 0.12
    leak_topk_ratio: float = 0.03
    leak_cap: float = 1.0
    delta_mag_weight: float = 0.1

    # 相位导数：if_weight / gd_weight 为 None 时沿用 V7/V8 的 phase_deriv_weight 均分行为；
    # 任一项显式设置时，按 if_weight * l_if + gd_weight * l_gd 独立加权。
    phase_deriv_weight: float = 0.15
    if_weight: Optional[float] = None
    gd_weight: Optional[float] = None

    # FF 输入信噪比软门控：FF 强噪或堵孔时自动放松活跃语音区的绝对复谱与 GD 约束；
    # snr_gate_active_only=True 时，静音帧、纯噪段与谐波谷底强制保持复谱权重 1.0，不削弱压噪。
    snr_gate_enabled: bool = False
    snr_gate_active_only: bool = True
    snr_gate_center_db: float = 0.0
    snr_gate_scale_db: float = 3.0
    snr_gate_apply_to_gd: bool = True
    snr_gate_eps: float = 1e-12

    # 分频段双目标平滑过渡带（target=S_FB 负责低频，target_high=S_FF 负责高频，仅在幅度/功率域余弦平滑）
    split_band_low_hz: float = 3500.0
    split_band_high_hz: float = 4500.0

    # 零参考依赖 STFT 自一致性损失：压制跨麦过渡帧 OLA 相位跳变。
    stft_consistency_weight: float = 0.0

    # 句内去均值 log-Mel（CMVN 风格）：面向 ASR 特征并对常数佩戴 EQ 偏移不敏感。
    cmvn_mel_weight: float = 0.0
    cmvn_mel_bins: int = 80
    cmvn_mel_fmin: float = 50.0
    cmvn_mel_fmax: float = 7600.0
    cmvn_mel_eps: float = 1e-5

    mr_mag_weight: float = 0.6
    mr_sc_weight: float = 0.15
    mr_complex_weight: float = 0.0

    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 480
    center: bool = False
    mr_resolutions: tuple = (
        (256, 64, 240),
        (512, 160, 480),
        (1024, 256, 960),
        (2048, 512, 1920),
    )

    active_rel_db: float = -40.0
    silent_frame_rel_db: float = -45.0
    phase_epsilon: float = 1e-8

    def __post_init__(self):
        if self.norm_type not in ("charbonnier", "l1", "l2"):
            raise ValueError("norm_type须为charbonnier、l1或l2")
        scalar_fields = (
            self.compression, self.power_epsilon, self.scale_floor, self.charbonnier_eps,
            self.harmonic_band_weight, self.high_band_weight, self.low_complex_weight,
            self.mid_complex_weight, self.high_complex_weight, self.magnitude_weight,
            self.lin_mag_weight, self.under_est_weight, self.high_under_est_weight,
            self.silent_frame_over_est_weight, self.valley_over_est_weight,
            self.leak_topk_weight, self.leak_topk_ratio, self.leak_cap,
            self.delta_mag_weight, self.phase_deriv_weight,
            self.snr_gate_center_db, self.snr_gate_scale_db, self.snr_gate_eps,
            self.split_band_low_hz, self.split_band_high_hz,
            self.stft_consistency_weight, self.cmvn_mel_weight,
            self.cmvn_mel_fmin, self.cmvn_mel_fmax, self.cmvn_mel_eps,
            self.mr_mag_weight, self.mr_sc_weight, self.mr_complex_weight,
            self.active_rel_db, self.silent_frame_rel_db, self.phase_epsilon,
        )
        if not all(math.isfinite(v) for v in scalar_fields):
            raise ValueError("损失标量配置必须有限")
        for opt_name in ("pure_noise_scale", "if_weight", "gd_weight"):
            val = getattr(self, opt_name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{opt_name}须为有限值或None")
        if self.pure_noise_scale is not None and self.pure_noise_scale <= 0:
            raise ValueError("pure_noise_scale须为有限正数或None")
        if (self.if_weight is not None and self.if_weight < 0) or (self.gd_weight is not None and self.gd_weight < 0):
            raise ValueError("if_weight与gd_weight不能为负")
        if not 0 < self.compression <= 1:
            raise ValueError("compression须在(0,1]")
        if (
            self.power_epsilon <= 0 or self.scale_floor <= 0
            or self.charbonnier_eps <= 0 or self.phase_epsilon <= 0
            or self.leak_cap <= 0 or self.snr_gate_scale_db <= 0
            or self.snr_gate_eps <= 0 or self.cmvn_mel_eps <= 0
        ):
            raise ValueError("数值保护、门控尺度、leak_cap与尺度下限必须为正")
        if not (1 <= self.low_complex_bins <= self.low_bins <= 256):
            raise ValueError("频段边界须满足 1 <= low_complex_bins <= low_bins <= 256")
        if not (0 <= self.harmonic_start_bin < self.harmonic_end_bin <= 256):
            raise ValueError("谐波核心带边界须满足 0 <= start < end <= 256")
        if not (0 <= self.high_under_est_start_bin <= 256):
            raise ValueError("high_under_est_start_bin须在[0, 256]")
        if (
            self.harmonic_band_weight < 1.0
            or self.high_band_weight < 1.0
            or self.under_est_weight < 1.0
            or self.high_under_est_weight < 1.0
            or self.silent_frame_over_est_weight < 1.0
            or self.valley_over_est_weight < 1.0
        ):
            raise ValueError("加权系数harmonic_band/high_band/under_est/over_est不能小于1.0")
        if not 0 < self.leak_topk_ratio <= 1.0:
            raise ValueError("leak_topk_ratio须在(0,1]")
        if type(self.cmvn_mel_bins) is not int or self.cmvn_mel_bins < 8:
            raise ValueError("cmvn_mel_bins须为>=8的整数")
        if not (0.0 <= self.cmvn_mel_fmin < self.cmvn_mel_fmax <= self.sample_rate / 2.0):
            raise ValueError("cmvn_mel频率边界非法")
        if not (0.0 < self.split_band_low_hz <= self.split_band_high_hz <= self.sample_rate / 2.0):
            raise ValueError("分频段平滑过渡边界 split_band_low_hz / split_band_high_hz 非法")
        eff_phase = (
            (self.if_weight or 0.0) + (self.gd_weight or 0.0)
            if (self.if_weight is not None or self.gd_weight is not None)
            else self.phase_deriv_weight
        )
        non_neg = (
            self.low_complex_weight, self.mid_complex_weight, self.high_complex_weight,
            self.magnitude_weight, self.lin_mag_weight, self.leak_topk_weight,
            self.delta_mag_weight, eff_phase,
            self.stft_consistency_weight, self.cmvn_mel_weight,
            self.mr_mag_weight, self.mr_sc_weight, self.mr_complex_weight,
        )
        if any(w < 0 for w in non_neg) or sum(non_neg) <= 0:
            raise ValueError("各项损失权重须非负且总和为正")
        if self.n_fft != 512 or self.win_length <= 0 or self.win_length > self.n_fft or self.hop_length <= 0:
            raise ValueError("主STFT参数不合法（当前仅支持n_fft=512）")
        if self.active_rel_db > 0 or self.silent_frame_rel_db > 0:
            raise ValueError("active_rel_db与silent_frame_rel_db不能为正")
        for n_fft, hop, win in self.mr_resolutions:
            if n_fft < 16 or hop <= 0 or win <= 0 or win > n_fft:
                raise ValueError(f"多分辨率STFT参数不合法: {(n_fft, hop, win)}")


def tri_mic_s1b_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112):
    """V9 TriMic S1B 极简损失配置：100% 沿用 S1B 5 项核心权重 + 活跃区专属 FF SNR 门控与独立 IF。

    与旧 S1 预设相比：
    1. 启用 snr_gate_active_only=True，纯噪/静音/谐波谷底复谱门控恒为 1.0，恢复 S1B 低频与谷底压噪。
    2. 恢复 S1B 原版 low_complex=0.35 / mid_complex=0.08，关闭 stft_consistency、cmvn_mel 与全部额外不对称项。
    """
    return HarmonicHybridLossConfig(
        center=False,
        scale_floor=scale_floor,
        pure_noise_scale=pure_noise_scale,
        power_epsilon=1e-3,
        charbonnier_eps=2e-3,
        low_complex_weight=0.35,
        mid_complex_weight=0.08,
        high_complex_weight=0.0,
        magnitude_weight=0.7,
        harmonic_band_weight=1.5,
        high_band_weight=1.0,
        lin_mag_weight=0.0,
        under_est_weight=1.0,
        high_under_est_weight=1.0,
        silent_frame_over_est_weight=1.0,
        valley_over_est_weight=1.0,
        leak_topk_weight=0.0,
        delta_mag_weight=0.0,
        phase_deriv_weight=0.0,
        if_weight=0.15,
        gd_weight=0.03,
        snr_gate_enabled=True,
        snr_gate_active_only=True,
        snr_gate_center_db=0.0,
        snr_gate_scale_db=3.0,
        snr_gate_apply_to_gd=True,
        stft_consistency_weight=0.0,
        cmvn_mel_weight=0.0,
        mr_mag_weight=0.6,
        mr_sc_weight=0.0,
        mr_complex_weight=0.0,
    )


def tri_mic_split_band_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112):
    """分频段双目标 S1B 极简损失：0-4 kHz 对齐 S_FB（配 FB 活跃区门控），4-8 kHz 对齐 S_FF（3.5-4.5 kHz 幅度余弦平滑）。"""
    return HarmonicHybridLossConfig(
        center=False,
        scale_floor=scale_floor,
        pure_noise_scale=pure_noise_scale,
        power_epsilon=1e-3,
        charbonnier_eps=2e-3,
        low_complex_weight=0.35,
        mid_complex_weight=0.08,
        high_complex_weight=0.0,
        magnitude_weight=0.7,
        harmonic_band_weight=1.5,
        high_band_weight=1.0,
        lin_mag_weight=0.0,
        under_est_weight=1.0,
        high_under_est_weight=1.0,
        silent_frame_over_est_weight=1.0,
        valley_over_est_weight=1.0,
        leak_topk_weight=0.0,
        delta_mag_weight=0.0,
        phase_deriv_weight=0.0,
        if_weight=0.15,
        gd_weight=0.03,
        snr_gate_enabled=True,
        snr_gate_active_only=True,
        snr_gate_center_db=0.0,
        snr_gate_scale_db=3.0,
        snr_gate_apply_to_gd=True,
        split_band_low_hz=3500.0,
        split_band_high_hz=4500.0,
        stft_consistency_weight=0.0,
        cmvn_mel_weight=0.0,
        mr_mag_weight=0.6,
        mr_sc_weight=0.0,
        mr_complex_weight=0.0,
    )


def tri_mic_split_band_hboost_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112):
    """分频段双目标高频加权预设（S1d/DF3 70k 定型）：仅在 >=4 kHz 提高幅度权重（2.0）与活跃区欠估惩罚（1.4）。"""
    from dataclasses import replace
    return replace(
        tri_mic_split_band_loss_config(scale_floor=scale_floor, pure_noise_scale=pure_noise_scale),
        high_band_weight=2.0,
        high_under_est_weight=1.4,
        high_under_est_start_bin=128,
    )


def tri_mic_stage1_loss_config(scale_floor=0.0092, pure_noise_scale=0.1112):
    """兼容旧入口，直接返回修复后的 S1B 极简三路损失配置。"""
    return tri_mic_s1b_loss_config(scale_floor=scale_floor, pure_noise_scale=pure_noise_scale)


class HarmonicHybridLoss(nn.Module):
    """V9 TriMic 谐波混合损失，接口向后兼容 V7/V8。"""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or HarmonicHybridLossConfig()
        fb = _build_mel_filterbank(
            n_fft=self.config.n_fft,
            sample_rate=self.config.sample_rate,
            n_mels=self.config.cmvn_mel_bins,
            fmin=self.config.cmvn_mel_fmin,
            fmax=self.config.cmvn_mel_fmax,
        )
        self.register_buffer("mel_fb", fb.float())

    def _distance(self, diff):
        c = self.config
        if c.norm_type == "l2":
            return diff.square()
        if c.norm_type == "l1":
            return diff.abs()
        return torch.sqrt(diff.square() + c.charbonnier_eps ** 2) - c.charbonnier_eps

    def _complex_distance(self, diff_ri):
        c = self.config
        if c.norm_type == "l2":
            return diff_ri.square().sum(1)
        if c.norm_type == "l1":
            return diff_ri.abs().sum(1)
        return torch.sqrt(diff_ri.square().sum(1) + c.charbonnier_eps ** 2) - c.charbonnier_eps

    def _compress(self, z):
        c = self.config
        power = z.square().sum(1)
        smooth = power + c.power_epsilon
        complex_value = z * smooth.pow((c.compression - 1) / 2)[:, None]
        magnitude = smooth.pow(c.compression / 2) - c.power_epsilon ** (c.compression / 2)
        return complex_value, magnitude, power

    def _linear_mag(self, power):
        eps = min(self.config.power_epsilon, 1e-8)
        return torch.sqrt(power + eps) - math.sqrt(eps)

    def _build_activity_masks(self, ref_power):
        c = self.config
        _, freq, _ = ref_power.shape
        frame_power = ref_power.mean(dim=1, keepdim=True)
        peak_frame_power = frame_power.amax(dim=2, keepdim=True)
        silent_thresh = 10.0 ** (c.silent_frame_rel_db / 10.0)
        silent_frame = (peak_frame_power <= 0) | (frame_power <= peak_frame_power * silent_thresh)

        rel_thresh = 10.0 ** (c.active_rel_db / 10.0)
        band_edges = (
            (0, c.low_complex_bins),
            (c.low_complex_bins, c.low_bins),
            (c.low_bins, freq),
        )
        band_parts = []
        for start, end in band_edges:
            if start >= end:
                continue
            seg = ref_power[:, start:end, :]
            seg_peak = seg.amax(dim=(1, 2), keepdim=True)
            band_parts.append((seg_peak > 0) & (seg > seg_peak * rel_thresh))
        band_active = torch.cat(band_parts, dim=1)

        active = (~silent_frame) & band_active
        valley_bin = (~silent_frame) & (~band_active)
        inactive = ~active
        return active, silent_frame, valley_bin, inactive

    def _resolve_ff_gate(self, ref, ff_snr_db, ff_noisy, dtype):
        """构造逐时频点 FF 信任门控 [B, 256, T]，范围 (0, 1)，与梯度完全断开。"""
        c = self.config
        b, _, freq, frames = ref.shape
        device = ref.device
        if not c.snr_gate_enabled:
            return torch.ones((b, freq, frames), device=device, dtype=dtype)

        if ff_snr_db is not None:
            snr = torch.as_tensor(ff_snr_db, device=device, dtype=dtype).detach()
            if snr.ndim == 1 and snr.shape == (b,):
                snr = snr[:, None, None].expand(b, freq, frames)
            elif snr.ndim == 3 and snr.shape[0] == b and snr.shape[2] == frames and snr.shape[1] in (1, freq):
                snr = snr.expand(b, freq, frames)
            else:
                raise ValueError("ff_snr_db 形状须为 [B]、[B,1,T] 或 [B,256,T]")
        elif ff_noisy is not None:
            if ff_noisy.shape != ref.shape:
                raise ValueError("ff_noisy 形状须与 target 一致 [B,2,256,T]")
            noisy = ff_noisy.detach().to(dtype)
            sig_pow = ref.detach().square().sum(1, keepdim=True)  # [B, 1, F, T]
            obs_pow = noisy.square().sum(1, keepdim=True)
            noise_pow = (noisy - ref.detach()).square().sum(1, keepdim=True)
            kernel = (3, 3) if frames >= 3 else (3, 1)
            pad = (1, 1) if frames >= 3 else (1, 0)
            sig_s = F.avg_pool2d(sig_pow, kernel_size=kernel, stride=1, padding=pad, count_include_pad=False)
            obs_s = F.avg_pool2d(obs_pow, kernel_size=kernel, stride=1, padding=pad, count_include_pad=False)
            noise_s = F.avg_pool2d(noise_pow, kernel_size=kernel, stride=1, padding=pad, count_include_pad=False)
            # 取 min(目标功率, 观测功率) 作有效信号功率：加噪场景与原口径一致，堵孔衰减或数字置零时不再误判为 0 dB。
            eff_sig = torch.minimum(sig_s, obs_s)
            eps = c.snr_gate_eps
            snr = 10.0 * torch.log10((eff_sig + eps) / (noise_s + eps)).squeeze(1)
        else:
            raise ValueError("启用 snr_gate_enabled=True 时须传入 ff_snr_db 或 ff_noisy")

        gate = torch.sigmoid((snr - c.snr_gate_center_db) / c.snr_gate_scale_db)
        return gate.detach()

    def _stft_consistency_loss(self, pred_n, pred_wav_raw):
        c = self.config
        device, dtype = pred_n.device, pred_n.dtype
        frames = pred_n.shape[-1]
        win = torch.hann_window(c.win_length, periodic=True, device=device, dtype=dtype)
        re = torch.stft(
            pred_wav_raw,
            n_fft=c.n_fft,
            hop_length=c.hop_length,
            win_length=c.win_length,
            window=win,
            center=c.center,
            normalized=False,
            return_complex=True,
        )
        re_nodc = re[:, 1:, :]
        re_ri = torch.stack((re_nodc.real, re_nodc.imag), dim=1)
        t_common = min(frames, re_ri.shape[-1])
        re_ri = re_ri[..., :t_common]
        p_ref = pred_n[..., :t_common]
        trim_f = math.ceil(c.win_length / c.hop_length)
        if t_common > 2 * trim_f:
            re_ri = re_ri[..., trim_f:-trim_f]
            p_ref = p_ref[..., trim_f:-trim_f]
        re_c, _, _ = self._compress(re_ri)
        p_c, _, _ = self._compress(p_ref)
        return self._complex_distance(re_c - p_c).mean()

    def _cmvn_mel_loss(self, pred_wav, ref_wav):
        c = self.config
        device, dtype = pred_wav.device, pred_wav.dtype
        pw, rw = pred_wav, ref_wav
        if pw.shape[-1] < c.n_fft:
            pad_amt = c.n_fft - pw.shape[-1]
            pw = F.pad(pw, (0, pad_amt))
            rw = F.pad(rw, (0, pad_amt))
        win = torch.hann_window(c.win_length, periodic=True, device=device, dtype=dtype)
        ps = torch.stft(
            pw, n_fft=c.n_fft, hop_length=c.hop_length, win_length=c.win_length,
            window=win, center=True, normalized=True, return_complex=True,
        )
        rs = torch.stft(
            rw, n_fft=c.n_fft, hop_length=c.hop_length, win_length=c.win_length,
            window=win, center=True, normalized=True, return_complex=True,
        )
        p_pow = ps.real.square() + ps.imag.square()
        r_pow = rs.real.square() + rs.imag.square()
        fb = self.mel_fb.to(device=device, dtype=dtype)
        mel_p = torch.log(torch.einsum("mf,bft->bmt", fb, p_pow) + c.cmvn_mel_eps)
        mel_r = torch.log(torch.einsum("mf,bft->bmt", fb, r_pow) + c.cmvn_mel_eps)

        frame_pow = r_pow.mean(dim=1)  # [B, T']
        peak = frame_pow.amax(dim=1, keepdim=True)
        silent_thresh = 10.0 ** (c.silent_frame_rel_db / 10.0)
        act = (peak > 0) & (frame_pow > peak * silent_thresh)  # [B, T']
        act_f = act.to(dtype)
        act_cnt = act_f.sum(dim=1)  # [B]
        has_utt = act_cnt >= 2.0
        if not bool(has_utt.any()):
            return pred_wav.new_zeros(())

        denom = act_cnt[:, None, None].clamp_min(1.0)
        act_3d = act_f[:, None, :]
        mean_p = (mel_p * act_3d).sum(dim=2, keepdim=True) / denom
        mean_r = (mel_r * act_3d).sum(dim=2, keepdim=True) / denom
        cmvn_p = mel_p - mean_p
        cmvn_r = mel_r - mean_r
        err = self._distance(cmvn_p - cmvn_r) * act_3d
        per_utt = err.sum(dim=(1, 2)) / (act_cnt.clamp_min(1.0) * c.cmvn_mel_bins)
        has_f = has_utt.to(dtype)
        return (per_utt * has_f).sum() / has_f.sum().clamp_min(1.0)

    def _split_band_high_weight(self, n_freqs, n_fft, include_dc, device, dtype):
        """构造分频段余弦平滑高频权重 [1, n_freqs, 1]，低带为 0（target），高带为 1（target_high）。"""
        c = self.config
        if include_dc:
            bins = torch.arange(n_freqs, device=device, dtype=dtype)
        else:
            bins = torch.arange(1, n_freqs + 1, device=device, dtype=dtype)
        freqs = bins * (c.sample_rate / n_fft)
        lo, hi = c.split_band_low_hz, c.split_band_high_hz
        if hi <= lo:
            w = (freqs >= lo).to(dtype)
        else:
            t = ((freqs - lo) / (hi - lo)).clamp(0.0, 1.0)
            w = 0.5 * (1.0 - torch.cos(math.pi * t))
        return w[None, :, None]

    def _compute_batch(self, pred, ref, scale, ff_gate, ref_high=None):
        c = self.config
        b, _, freq, frames = pred.shape
        device, dtype = pred.device, pred.dtype
        pred_n = pred / scale[:, None, None, None]
        ref_n = ref / scale[:, None, None, None]

        pc, pm, pred_power = self._compress(pred_n)
        tc, tm, ref_power = self._compress(ref_n)
        pm_lin = self._linear_mag(pred_power)

        if ref_high is not None:
            ref_high_n = ref_high / scale[:, None, None, None]
            _, _, ref_high_power = self._compress(ref_high_n)
            w_high = self._split_band_high_weight(
                freq, c.n_fft, include_dc=False, device=device, dtype=dtype
            )
            ref_power_mag = (1.0 - w_high) * ref_power + w_high * ref_high_power
            tm_mag = (
                (ref_power_mag + c.power_epsilon).pow(c.compression / 2)
                - c.power_epsilon ** (c.compression / 2)
            )
            tm_lin = self._linear_mag(ref_power_mag)
        else:
            ref_high_n = None
            ref_power_mag = ref_power
            tm_mag = tm
            tm_lin = self._linear_mag(ref_power)

        # 活跃语音、帧级静音与分频段谷底标记：
        # 复谱与相位项（0-4k）以 ref_power（低带目标）判定；幅度项以 ref_power_mag（含高频目标）判定。
        active, silent_frame, valley_bin, _ = self._build_activity_masks(ref_power)
        if ref_high is not None:
            active_mag, silent_frame_mag, valley_bin_mag, _ = self._build_activity_masks(ref_power_mag)
        else:
            active_mag, silent_frame_mag, valley_bin_mag = active, silent_frame, valley_bin

        if c.snr_gate_enabled and c.snr_gate_active_only:
            complex_gate = torch.where(active, ff_gate, torch.ones_like(ff_gate))
        else:
            complex_gate = ff_gate

        # 1. 分频段压缩复谱损失（仅活跃语音点按输入 SNR 软门控，静音/纯噪/谷底保持 1.0）
        diff_c = self._complex_distance(pc - tc)  # [B, F, T]
        lc_low = (diff_c[:, :c.low_complex_bins] * complex_gate[:, :c.low_complex_bins]).mean()
        if c.low_bins > c.low_complex_bins:
            lc_mid = (
                diff_c[:, c.low_complex_bins:c.low_bins]
                * complex_gate[:, c.low_complex_bins:c.low_bins]
            ).mean()
        else:
            lc_mid = pred_n.new_zeros(())
        if freq > c.low_bins:
            lc_high = (diff_c[:, c.low_bins:] * complex_gate[:, c.low_bins:]).mean()
        else:
            lc_high = pred_n.new_zeros(())

        asym = torch.ones_like(pm)
        over_mask = pm > tm_mag
        if c.silent_frame_over_est_weight > 1.0:
            asym = torch.where(
                silent_frame_mag & over_mask,
                pred_n.new_full((), c.silent_frame_over_est_weight),
                asym,
            )
        if c.valley_over_est_weight > 1.0:
            asym = torch.where(
                valley_bin_mag & over_mask,
                pred_n.new_full((), c.valley_over_est_weight),
                asym,
            )
        if c.under_est_weight > 1.0:
            asym = torch.where(
                active_mag & (pm < tm_mag),
                pred_n.new_full((), c.under_est_weight),
                asym,
            )
        if c.high_under_est_weight > 1.0 and c.high_under_est_start_bin < freq:
            high_freq_mask = torch.zeros((1, freq, 1), device=device, dtype=torch.bool)
            high_freq_mask[:, c.high_under_est_start_bin:, :] = True
            high_under = active_mag & (pm < tm_mag) & high_freq_mask
            asym = torch.where(
                high_under,
                pred_n.new_full((), max(c.under_est_weight, c.high_under_est_weight)),
                asym,
            )

        # 2. 频段加权压缩幅度 + 线性幅度损失
        mag_err = self._distance(pm - tm_mag) * asym
        freq_weights = torch.ones(freq, device=device, dtype=dtype)
        freq_weights[c.harmonic_start_bin:c.harmonic_end_bin] = c.harmonic_band_weight
        if c.high_band_weight > 1.0 and c.low_bins < freq:
            freq_weights[c.low_bins:] = c.high_band_weight
        freq_weights = freq_weights / freq_weights.mean()
        lm = (mag_err * freq_weights[None, :, None]).mean()

        l_lin_mag = pred_n.new_zeros(())
        if c.lin_mag_weight > 0:
            l_lin_mag = (self._distance(pm_lin - tm_lin) * asym).mean()

        # 3. 静音帧稀疏强漏噪 Top-K 聚焦损失
        l_leak_topk = pred_n.new_zeros(())
        if c.leak_topk_weight > 0:
            leak = F.relu(pm_lin - tm_lin) * silent_frame_mag.to(dtype)
            flat_leak = leak.flatten(1)
            k = max(1, int(math.ceil(flat_leak.shape[1] * c.leak_topk_ratio)))
            topk_vals = torch.topk(flat_leak, k=k, dim=1, sorted=False).values
            capped_sq = topk_vals.square() / (1.0 + topk_vals / c.leak_cap)
            l_leak_topk = (self._distance(topk_vals) + 0.5 * capped_sq).mean()

        # 4. 目标对齐一阶时频差分损失（Δf + Δt）
        l_delta = pred_n.new_zeros(())
        if c.delta_mag_weight > 0:
            delta_terms = []
            if freq > 1:
                df_pred = pm[:, 1:, :] - pm[:, :-1, :]
                df_ref = tm_mag[:, 1:, :] - tm_mag[:, :-1, :]
                delta_terms.append(self._distance(df_pred - df_ref).mean())
            if frames > 1:
                dt_pred = pm[:, :, 1:] - pm[:, :, :-1]
                dt_ref = tm_mag[:, :, 1:] - tm_mag[:, :, :-1]
                delta_terms.append(self._distance(dt_pred - dt_ref).mean())
            if delta_terms:
                l_delta = sum(delta_terms) / len(delta_terms)

        # 5. 0-4k 活跃区相位导数损失：支持独立权重 IF（传递函数不变）与 GD（可选 FF SNR 门控）
        use_split_phase = (c.if_weight is not None) or (c.gd_weight is not None)
        need_if = (c.if_weight > 0) if use_split_phase else (c.phase_deriv_weight > 0)
        need_gd = (c.gd_weight > 0) if use_split_phase else (c.phase_deriv_weight > 0)
        l_gd = pred_n.new_zeros(())
        l_if = pred_n.new_zeros(())
        if need_if or need_gd:
            p_low = pred_n[:, :, :c.low_bins]
            r_low = ref_n[:, :, :c.low_bins]
            act_low = active[:, :c.low_bins]
            p_unit = p_low / torch.sqrt(p_low.square().sum(1, keepdim=True) + c.phase_epsilon)
            r_unit = r_low / torch.sqrt(r_low.square().sum(1, keepdim=True) + c.phase_epsilon)
            p_c = torch.complex(p_unit[:, 0], p_unit[:, 1])
            r_c = torch.complex(r_unit[:, 0], r_unit[:, 1])

            if need_gd and c.low_bins > 1:
                gd_mask = act_low[:, 1:, :] & act_low[:, :-1, :]
                gd_denom = gd_mask.to(dtype).sum((1, 2))
                has_gd = gd_denom > 0
                if bool(has_gd.any()):
                    p_gd = p_c[:, 1:, :] * p_c[:, :-1, :].conj()
                    r_gd = r_c[:, 1:, :] * r_c[:, :-1, :].conj()
                    gd_err = 0.5 * ((p_gd.real - r_gd.real).square() + (p_gd.imag - r_gd.imag).square())
                    if c.snr_gate_enabled and c.snr_gate_apply_to_gd:
                        gd_gate = 0.5 * (ff_gate[:, 1:c.low_bins, :] + ff_gate[:, :c.low_bins - 1, :])
                        gd_err = gd_err * gd_gate
                    gd_per_utt = (gd_err * gd_mask.to(dtype)).sum((1, 2)) / gd_denom.clamp_min(1.0)
                    has_gd_f = has_gd.to(dtype)
                    l_gd = (gd_per_utt * has_gd_f).sum() / has_gd_f.sum().clamp_min(1.0)

            if need_if and frames > 1:
                if_mask = act_low[:, :, 1:] & act_low[:, :, :-1]
                if_denom = if_mask.to(dtype).sum((1, 2))
                has_if = if_denom > 0
                if bool(has_if.any()):
                    p_if = p_c[:, :, 1:] * p_c[:, :, :-1].conj()
                    r_if = r_c[:, :, 1:] * r_c[:, :, :-1].conj()
                    if_err = 0.5 * ((p_if.real - r_if.real).square() + (p_if.imag - r_if.imag).square())
                    if_per_utt = (if_err * if_mask.to(dtype)).sum((1, 2)) / if_denom.clamp_min(1.0)
                    has_if_f = has_if.to(dtype)
                    l_if = (if_per_utt * has_if_f).sum() / has_if_f.sum().clamp_min(1.0)

        if use_split_phase:
            if_w = 0.0 if c.if_weight is None else c.if_weight
            gd_w = 0.0 if c.gd_weight is None else c.gd_weight
            phase_term = if_w * l_if + gd_w * l_gd
            l_phase_report = (l_if + l_gd) * 0.5
        else:
            phase_parts = []
            if c.low_bins > 1 and need_gd:
                phase_parts.append(l_gd)
            if frames > 1 and need_if:
                phase_parts.append(l_if)
            l_phase_report = sum(phase_parts) / len(phase_parts) if phase_parts else pred_n.new_zeros(())
            phase_term = c.phase_deriv_weight * l_phase_report

        # 6. iSTFT 重合成、STFT 自一致性、CMVN log-Mel 与多分辨率 STFT 损失
        l_cons = pred_n.new_zeros(())
        l_cmvn_mel = pred_n.new_zeros(())
        l_mr_mag = pred_n.new_zeros(())
        l_mr_sc = pred_n.new_zeros(())
        l_mr_c = pred_n.new_zeros(())
        need_mr = (
            (c.mr_mag_weight > 0 or c.mr_sc_weight > 0 or c.mr_complex_weight > 0)
            and len(c.mr_resolutions) > 0
        )
        need_pred_wav = need_mr or c.stft_consistency_weight > 0 or c.cmvn_mel_weight > 0
        need_ref_wav = need_mr or c.cmvn_mel_weight > 0
        if need_pred_wav:
            pred_wav_raw = spec_to_waveform(
                pred_n, n_fft=c.n_fft, hop_length=c.hop_length,
                win_length=c.win_length, center=c.center,
            )
            if c.stft_consistency_weight > 0:
                l_cons = self._stft_consistency_loss(pred_n, pred_wav_raw)

        if need_ref_wav:
            wav_scale = math.sqrt(c.n_fft)
            pred_wav = pred_wav_raw * wav_scale
            ref_wav = spec_to_waveform(
                ref_n, n_fft=c.n_fft, hop_length=c.hop_length,
                win_length=c.win_length, center=c.center,
            ) * wav_scale
            ref_high_wav = (
                spec_to_waveform(
                    ref_high_n, n_fft=c.n_fft, hop_length=c.hop_length,
                    win_length=c.win_length, center=c.center,
                ) * wav_scale
                if ref_high_n is not None
                else None
            )
            if not c.center and pred_wav.shape[-1] > 2 * c.win_length:
                trim = c.win_length
                pred_wav = pred_wav[:, trim:-trim]
                ref_wav = ref_wav[:, trim:-trim]
                if ref_high_wav is not None:
                    ref_high_wav = ref_high_wav[:, trim:-trim]

            if c.cmvn_mel_weight > 0:
                l_cmvn_mel = self._cmvn_mel_loss(pred_wav, ref_wav)

            if need_mr:
                mr_mags = []
                mr_scs = []
                mr_cs = []
                for n_fft, hop, win_len in c.mr_resolutions:
                    pw = pred_wav
                    rw = ref_wav
                    rw_hi = ref_high_wav
                    if pw.shape[-1] < n_fft:
                        pad_amt = n_fft - pw.shape[-1]
                        pw = F.pad(pw, (0, pad_amt))
                        rw = F.pad(rw, (0, pad_amt))
                        if rw_hi is not None:
                            rw_hi = F.pad(rw_hi, (0, pad_amt))
                    window = torch.hann_window(win_len, periodic=True, device=device, dtype=dtype)
                    ps = torch.stft(
                        pw, n_fft=n_fft, hop_length=hop, win_length=win_len,
                        window=window, center=True, normalized=True, return_complex=True,
                    )
                    rs = torch.stft(
                        rw, n_fft=n_fft, hop_length=hop, win_length=win_len,
                        window=window, center=True, normalized=True, return_complex=True,
                    )
                    ps_ri = torch.stack((ps.real, ps.imag), dim=1)
                    rs_ri = torch.stack((rs.real, rs.imag), dim=1)
                    psc, psm, ps_pow = self._compress(ps_ri)
                    rsc, rsm, rs_pow = self._compress(rs_ri)
                    if rw_hi is not None:
                        rs_hi = torch.stft(
                            rw_hi, n_fft=n_fft, hop_length=hop, win_length=win_len,
                            window=window, center=True, normalized=True, return_complex=True,
                        )
                        rs_hi_ri = torch.stack((rs_hi.real, rs_hi.imag), dim=1)
                        _, _, rs_hi_pow = self._compress(rs_hi_ri)
                        w_mr = self._split_band_high_weight(
                            rs_pow.shape[1], n_fft, include_dc=True, device=device, dtype=dtype
                        )
                        rs_pow = (1.0 - w_mr) * rs_pow + w_mr * rs_hi_pow
                        rsm = (
                            (rs_pow + c.power_epsilon).pow(c.compression / 2)
                            - c.power_epsilon ** (c.compression / 2)
                        )
                    if c.mr_mag_weight > 0:
                        mr_mags.append(self._distance(psm - rsm).mean())
                    if c.mr_sc_weight > 0:
                        psm_lin = self._linear_mag(ps_pow)
                        rsm_lin = self._linear_mag(rs_pow)
                        sc_num = torch.sqrt(
                            (psm_lin - rsm_lin).square().mean(dim=(1, 2)) + c.charbonnier_eps ** 2
                        ) - c.charbonnier_eps
                        sc_den = torch.sqrt(rsm_lin.square().mean(dim=(1, 2))).clamp_min(1.0)
                        mr_scs.append((sc_num / sc_den).mean())
                    if c.mr_complex_weight > 0:
                        mr_cs.append(self._complex_distance(psc - rsc).mean())
                if mr_mags:
                    l_mr_mag = sum(mr_mags) / len(mr_mags)
                if mr_scs:
                    l_mr_sc = sum(mr_scs) / len(mr_scs)
                if mr_cs:
                    l_mr_c = sum(mr_cs) / len(mr_cs)

        total = (
            c.low_complex_weight * lc_low
            + c.mid_complex_weight * lc_mid
            + c.high_complex_weight * lc_high
            + c.magnitude_weight * lm
            + c.lin_mag_weight * l_lin_mag
            + c.leak_topk_weight * l_leak_topk
            + c.delta_mag_weight * l_delta
            + phase_term
            + c.stft_consistency_weight * l_cons
            + c.cmvn_mel_weight * l_cmvn_mel
            + c.mr_mag_weight * l_mr_mag
            + c.mr_sc_weight * l_mr_sc
            + c.mr_complex_weight * l_mr_c
        )
        act_low_f = active[:, :c.low_bins].to(dtype)
        act_low_count = act_low_f.sum()
        if float(act_low_count.item()) > 0.0:
            active_ff_gate_mean = (ff_gate[:, :c.low_bins] * act_low_f).sum() / act_low_count
        else:
            active_ff_gate_mean = ff_gate.new_zeros(())
        parts = {
            "低频复谱": lc_low.detach(),
            "中频复谱": lc_mid.detach(),
            "高频复谱": lc_high.detach(),
            "压缩幅度": lm.detach(),
            "线性幅度": l_lin_mag.detach(),
            "漏噪TopK": l_leak_topk.detach(),
            "时频差分": l_delta.detach(),
            "相位导数": l_phase_report.detach(),
            "瞬时频率IF": l_if.detach(),
            "群延迟GD": l_gd.detach(),
            "STFT自一致性": l_cons.detach(),
            "CMVN_Mel": l_cmvn_mel.detach(),
            "多分辨率幅度": l_mr_mag.detach(),
            "多分辨率SC": l_mr_sc.detach(),
            "多分辨率复谱": l_mr_c.detach(),
            "FF门控均值": ff_gate.mean().detach(),
            "活跃区FF门控均值": active_ff_gate_mean.detach(),
            "复谱门控均值": complex_gate[:, :c.low_bins].mean().detach(),
            "归一化尺度均值": scale.mean().detach(),
        }
        return total, parts

    def forward(
        self,
        prediction,
        target,
        lengths=None,
        normalization_scale=None,
        ff_snr_db=None,
        ff_noisy=None,
        target_high=None,
        gate_noisy=None,
    ):
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError("预测与目标须具有相同的[B,2,256,T]形状")
        b, ri, freq, frames = prediction.shape
        if ri != 2 or freq != 256 or b < 1 or frames < 1:
            raise ValueError("复谱形状必须为[B,2,256,T]，且B/T非空")
        if not prediction.is_floating_point() or not target.is_floating_point():
            raise ValueError("预测和目标须为浮点实虚张量")
        if target.device != prediction.device:
            raise ValueError("预测与目标须在同一设备")
        if gate_noisy is not None and ff_noisy is not None:
            raise ValueError("gate_noisy 与 ff_noisy 不可同时传入")
        noisy_for_gate = gate_noisy if gate_noisy is not None else ff_noisy

        dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
        pred, ref = prediction.to(dtype), target.detach().to(dtype)
        c = self.config
        if target_high is not None:
            if target_high.shape != target.shape or not target_high.is_floating_point():
                raise ValueError("target_high 须与 target 同形状 [B,2,256,T] 且为浮点张量")
            if target_high.device != prediction.device:
                raise ValueError("target_high 须与预测在同一设备")
            if c.mr_complex_weight > 0:
                raise ValueError("分频段双目标模式不支持 mr_complex_weight > 0")
            ref_high = target_high.detach().to(dtype)
        else:
            ref_high = None

        if lengths is None:
            lengths = torch.full((b,), frames, device=pred.device, dtype=torch.long)
            all_equal_full = True
        else:
            lengths = torch.as_tensor(lengths, device=pred.device)
            if lengths.shape != (b,) or lengths.dtype not in (torch.int32, torch.int64):
                raise ValueError("lengths须为[B]整数帧数")
            if bool(((lengths < 1) | (lengths > frames)).any()):
                raise ValueError("每条样本须含1至T个有效帧")
            all_equal_full = bool((lengths == frames).all())

        if normalization_scale is None:
            valid = torch.arange(frames, device=pred.device)[None, :] < lengths[:, None]
            ref_pow_raw = ref.square().sum(1)  # [B, 256, T]
            if ref_high is not None:
                w_hi = self._split_band_high_weight(
                    freq, c.n_fft, include_dc=False, device=pred.device, dtype=dtype
                )
                ref_pow_raw = (1.0 - w_hi) * ref_pow_raw + w_hi * ref_high.square().sum(1)
            ref_pow_valid = torch.where(valid[:, None, :], ref_pow_raw, torch.zeros_like(ref_pow_raw))
            count = lengths.to(dtype) * freq
            scale = (ref_pow_valid.sum((1, 2)) / count).sqrt()
        else:
            scale = torch.as_tensor(normalization_scale, device=pred.device, dtype=dtype)
            if scale.shape != (b,) or not bool(torch.isfinite(scale).all()) or bool((scale < 0).any()):
                raise ValueError("normalization_scale须为[B]有限非负谱RMS")
        raw_scale = scale.detach()
        scale = raw_scale.clamp_min(c.scale_floor)
        if c.pure_noise_scale is not None:
            is_pure_noise = raw_scale <= 1e-12
            scale = torch.where(is_pure_noise, scale.new_full((), c.pure_noise_scale), scale)

        ff_gate = self._resolve_ff_gate(ref, ff_snr_db, noisy_for_gate, dtype)

        if all_equal_full:
            return self._compute_batch(pred, ref, scale, ff_gate, ref_high=ref_high)

        totals = []
        parts_accum = None
        for i in range(b):
            li = int(lengths[i].item())
            t_i, p_i = self._compute_batch(
                pred[i:i + 1, :, :, :li],
                ref[i:i + 1, :, :, :li],
                scale[i:i + 1],
                ff_gate[i:i + 1, :, :li],
                ref_high=None if ref_high is None else ref_high[i:i + 1, :, :, :li],
            )
            totals.append(t_i)
            if parts_accum is None:
                parts_accum = {k: v for k, v in p_i.items()}
            else:
                for k, v in p_i.items():
                    parts_accum[k] = parts_accum[k] + v
        total = sum(totals) / b
        parts = {k: v / b for k, v in parts_accum.items()}
        return total, parts
