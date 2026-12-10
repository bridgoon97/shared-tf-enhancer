"""直接监督最终复谱。支持静音、零预测与变长样本。"""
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
    """输入为[B,2,256,T]的原尺度目标谱与预测谱。

    normalization_scale可传入[B]的目标活跃语音谱RMS。
    未传入时，使用有效帧目标复谱RMS，并截到scale_floor以上。
    同一尺度同时作用于预测与目标，不改变模型输入或输出。
    长度单位为谱帧。padding在压缩和尺度估计前清零。
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config or LossConfig()

    def forward(self, prediction, target, lengths=None, normalization_scale=None):
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError("预测与目标须具有相同的[B,2,256,T]形状")
        b, ri, freq, frames = prediction.shape
        if ri != 2 or freq != 256 or b < 1 or frames < 1:
            raise ValueError("复谱形状必须为[B,2,256,T]，且B/T非空")
        if not prediction.is_floating_point() or not target.is_floating_point():
            raise ValueError("预测和目标须为浮点实虚张量")
        if target.device != prediction.device:
            raise ValueError("预测与目标须在同一设备")
        # AMP下使用FP32。FP64输入保留精度，供数值测试使用。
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
        return total, {"压缩复谱": lc.detach(), "压缩幅度": lm.detach(),
                       "归一化尺度均值": scale.mean().detach()}


def spec_to_waveform(spec_ri_nodc, n_fft=512, hop_length=160, win_length=480, center=False):
    """将去DC、保留Nyquist的复谱[B,2,F,T]合成为时域波形[B,L]。

    使用可微重叠相加（OLA），同时支持center=False（因果分帧）与center=True。
    对于边缘窗口能量为零的补齐采样，输出与梯度均置零，避免NOLA除零异常。
    """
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


@dataclass(frozen=True)
class HarmonicHybridLossConfig:
    """阶段1高噪谐波增强损失配置：分频段解耦 + 防纯噪梯度劫持 + 高频辅音保护 + MR-STFT/SC。"""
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
    phase_deriv_weight: float = 0.15
    mr_mag_weight: float = 0.6
    mr_sc_weight: float = 0.15
    mr_complex_weight: float = 0.0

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
            self.mr_mag_weight, self.mr_sc_weight, self.mr_complex_weight,
            self.active_rel_db, self.silent_frame_rel_db, self.phase_epsilon,
        )
        if not all(math.isfinite(v) for v in scalar_fields):
            raise ValueError("损失标量配置必须有限")
        if self.pure_noise_scale is not None:
            if not math.isfinite(self.pure_noise_scale) or self.pure_noise_scale <= 0:
                raise ValueError("pure_noise_scale须为有限正数或None")
        if not 0 < self.compression <= 1:
            raise ValueError("compression须在(0,1]")
        if (
            self.power_epsilon <= 0 or self.scale_floor <= 0
            or self.charbonnier_eps <= 0 or self.phase_epsilon <= 0
            or self.leak_cap <= 0
        ):
            raise ValueError("数值保护、leak_cap与尺度下限必须为正")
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
        non_neg = (
            self.low_complex_weight, self.mid_complex_weight, self.high_complex_weight,
            self.magnitude_weight, self.lin_mag_weight, self.leak_topk_weight,
            self.delta_mag_weight, self.phase_deriv_weight, self.mr_mag_weight,
            self.mr_sc_weight, self.mr_complex_weight,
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


class HarmonicHybridLoss(nn.Module):
    """面向V7（0-4k mapping + 4-8k mask）的阶段1谐波增强与压噪损失。

    接口与MappingSpectralLoss完全兼容，可直接传入train_step。
    组成：
    1. 分频段解耦压缩复谱损失：复模长相位旋转不变，0-1.5k强锚定、1.5-4k弱锚定、4-8k默认关闭。
    2. 频段加权压缩幅度 + 线性幅度损失：区分帧级静音与分频段谷底，对非活跃漏噪加重惩罚。
    3. 非活跃区稀疏强漏噪Top-K聚焦损失：防止1 kHz窄带提示音与点状残留被全局均值稀释。
    4. 目标对齐一阶时频差分损失（Δf + Δt）：抑制点状跳变并拉清谐波峰谷与语音起止边界。
    5. 0-4k活跃时频点平滑相位导数损失（GD + IF）：无atan2奇点，按有效语音样本归一化。
    6. iSTFT重合成后多分辨率STFT损失（压缩幅度 + 线性Spectral Convergence）：防高幅残留梯度塌缩。
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or HarmonicHybridLossConfig()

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
        # 线性幅度无p<1零点发散奇点，保留小数值保护以维持中低幅漏噪灵敏度。
        eps = min(self.config.power_epsilon, 1e-8)
        return torch.sqrt(power + eps) - math.sqrt(eps)

    def _build_activity_masks(self, ref_power):
        """构造帧级静音掩码、分频段活跃掩码与谷底掩码。

        分频段独立取峰值，避免0-1.5 kHz强基频把2-4 kHz高次谐波或4-8 kHz擦音误判为非活跃。
        """
        c = self.config
        _, freq, _ = ref_power.shape
        frame_power = ref_power.mean(dim=1, keepdim=True)  # [B, 1, T]
        peak_frame_power = frame_power.amax(dim=2, keepdim=True)  # [B, 1, 1]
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

    def _compute_batch(self, pred, ref, scale):
        c = self.config
        b, _, freq, frames = pred.shape
        device, dtype = pred.device, pred.dtype
        pred_n = pred / scale[:, None, None, None]
        ref_n = ref / scale[:, None, None, None]

        pc, pm, pred_power = self._compress(pred_n)
        tc, tm, ref_power = self._compress(ref_n)
        pm_lin = self._linear_mag(pred_power)
        tm_lin = self._linear_mag(ref_power)

        # 1. 分频段压缩复谱损失（复模长形式，保持相位旋转不变）
        diff_c = self._complex_distance(pc - tc)  # [B, F, T]
        lc_low = diff_c[:, :c.low_complex_bins].mean()
        if c.low_bins > c.low_complex_bins:
            lc_mid = diff_c[:, c.low_complex_bins:c.low_bins].mean()
        else:
            lc_mid = pred_n.new_zeros(())
        if freq > c.low_bins:
            lc_high = diff_c[:, c.low_bins:].mean()
        else:
            lc_high = pred_n.new_zeros(())

        # 活跃语音、帧级静音与分频段谷底标记
        active, silent_frame, valley_bin, inactive = self._build_activity_masks(ref_power)

        # 不对称加权表：静音帧过估加重 + 谷底过估加重 + 可选活跃欠估加重
        asym = torch.ones_like(pm)
        over_mask = pm > tm
        if c.silent_frame_over_est_weight > 1.0:
            asym = torch.where(
                silent_frame & over_mask,
                pred_n.new_full((), c.silent_frame_over_est_weight),
                asym,
            )
        if c.valley_over_est_weight > 1.0:
            asym = torch.where(
                valley_bin & over_mask,
                pred_n.new_full((), c.valley_over_est_weight),
                asym,
            )
        if c.under_est_weight > 1.0:
            asym = torch.where(
                active & (pm < tm),
                pred_n.new_full((), c.under_est_weight),
                asym,
            )
        if c.high_under_est_weight > 1.0 and c.high_under_est_start_bin < freq:
            high_freq_mask = torch.zeros((1, freq, 1), device=device, dtype=torch.bool)
            high_freq_mask[:, c.high_under_est_start_bin:, :] = True
            high_under = active & (pm < tm) & high_freq_mask
            asym = torch.where(
                high_under,
                pred_n.new_full((), max(c.under_est_weight, c.high_under_est_weight)),
                asym,
            )

        # 2. 频段加权压缩幅度损失 + 线性幅度损失（保4-8k清辅音权重，堵住高幅漏噪梯度衰减）
        mag_err = self._distance(pm - tm) * asym
        freq_weights = torch.ones(freq, device=device, dtype=dtype)
        freq_weights[c.harmonic_start_bin:c.harmonic_end_bin] = c.harmonic_band_weight
        if c.high_band_weight > 1.0 and c.low_bins < freq:
            freq_weights[c.low_bins:] = c.high_band_weight
        freq_weights = freq_weights / freq_weights.mean()
        lm = (mag_err * freq_weights[None, :, None]).mean()

        l_lin_mag = pred_n.new_zeros(())
        if c.lin_mag_weight > 0:
            l_lin_mag = (self._distance(pm_lin - tm_lin) * asym).mean()

        # 3. 真静音/纯噪帧稀疏强漏噪Top-K聚焦损失（有界渐近线性惩罚，防极端batch梯度尖峰塌缩）
        # 仅作用于silent_frame，不扫有声帧内的弱辅音与谐波谷底，避免损伤STOI。
        l_leak_topk = pred_n.new_zeros(())
        if c.leak_topk_weight > 0:
            leak = F.relu(pm_lin - tm_lin) * silent_frame.to(dtype)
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
                df_ref = tm[:, 1:, :] - tm[:, :-1, :]
                delta_terms.append(self._distance(df_pred - df_ref).mean())
            if frames > 1:
                dt_pred = pm[:, :, 1:] - pm[:, :, :-1]
                dt_ref = tm[:, :, 1:] - tm[:, :, :-1]
                delta_terms.append(self._distance(dt_pred - dt_ref).mean())
            if delta_terms:
                l_delta = sum(delta_terms) / len(delta_terms)

        # 5. 0-4k活跃区相位导数损失（GD + IF，按有效语音样本归一化）
        l_phase = pred_n.new_zeros(())
        if c.phase_deriv_weight > 0:
            p_low = pred_n[:, :, :c.low_bins]
            r_low = ref_n[:, :, :c.low_bins]
            act_low = active[:, :c.low_bins]
            p_unit = p_low / torch.sqrt(p_low.square().sum(1, keepdim=True) + c.phase_epsilon)
            r_unit = r_low / torch.sqrt(r_low.square().sum(1, keepdim=True) + c.phase_epsilon)
            p_c = torch.complex(p_unit[:, 0], p_unit[:, 1])
            r_c = torch.complex(r_unit[:, 0], r_unit[:, 1])

            terms = []
            if c.low_bins > 1:
                gd_mask = act_low[:, 1:, :] & act_low[:, :-1, :]
                gd_denom = gd_mask.to(dtype).sum((1, 2))
                has_gd = gd_denom > 0
                if bool(has_gd.any()):
                    p_gd = p_c[:, 1:, :] * p_c[:, :-1, :].conj()
                    r_gd = r_c[:, 1:, :] * r_c[:, :-1, :].conj()
                    gd_err = 0.5 * ((p_gd.real - r_gd.real).square() + (p_gd.imag - r_gd.imag).square())
                    gd_per_utt = (gd_err * gd_mask.to(dtype)).sum((1, 2)) / gd_denom.clamp_min(1.0)
                    has_gd_f = has_gd.to(dtype)
                    terms.append((gd_per_utt * has_gd_f).sum() / has_gd_f.sum().clamp_min(1.0))
            if frames > 1:
                if_mask = act_low[:, :, 1:] & act_low[:, :, :-1]
                if_denom = if_mask.to(dtype).sum((1, 2))
                has_if = if_denom > 0
                if bool(has_if.any()):
                    p_if = p_c[:, :, 1:] * p_c[:, :, :-1].conj()
                    r_if = r_c[:, :, 1:] * r_c[:, :, :-1].conj()
                    if_err = 0.5 * ((p_if.real - r_if.real).square() + (p_if.imag - r_if.imag).square())
                    if_per_utt = (if_err * if_mask.to(dtype)).sum((1, 2)) / if_denom.clamp_min(1.0)
                    has_if_f = has_if.to(dtype)
                    terms.append((if_per_utt * has_if_f).sum() / has_if_f.sum().clamp_min(1.0))
            if terms:
                l_phase = sum(terms) / len(terms)

        # 6. iSTFT重合成后多分辨率STFT损失（压缩幅度 + 线性Spectral Convergence）
        l_mr_mag = pred_n.new_zeros(())
        l_mr_sc = pred_n.new_zeros(())
        l_mr_c = pred_n.new_zeros(())
        need_mr = (
            (c.mr_mag_weight > 0 or c.mr_sc_weight > 0 or c.mr_complex_weight > 0)
            and len(c.mr_resolutions) > 0
        )
        if need_mr:
            # 按sqrt(n_fft)对齐到非归一化主STFT的幅值尺度，使各分辨率与主谱损失同量纲。
            wav_scale = math.sqrt(c.n_fft)
            pred_wav = spec_to_waveform(
                pred_n, n_fft=c.n_fft, hop_length=c.hop_length,
                win_length=c.win_length, center=c.center,
            ) * wav_scale
            ref_wav = spec_to_waveform(
                ref_n, n_fft=c.n_fft, hop_length=c.hop_length,
                win_length=c.win_length, center=c.center,
            ) * wav_scale
            # center=False时首尾各win_length点为不完整OLA过渡带，env极小会放大边界梯度，裁去后仅测有效内段。
            if not c.center and pred_wav.shape[-1] > 2 * c.win_length:
                trim = c.win_length
                pred_wav = pred_wav[:, trim:-trim]
                ref_wav = ref_wav[:, trim:-trim]
            mr_mags = []
            mr_scs = []
            mr_cs = []
            for n_fft, hop, win_len in c.mr_resolutions:
                pw = pred_wav
                rw = ref_wav
                if pw.shape[-1] < n_fft:
                    pad_amt = n_fft - pw.shape[-1]
                    pw = F.pad(pw, (0, pad_amt))
                    rw = F.pad(rw, (0, pad_amt))
                window = torch.hann_window(win_len, periodic=True, device=device, dtype=dtype)
                ps = torch.stft(pw, n_fft=n_fft, hop_length=hop, win_length=win_len,
                                window=window, center=True, normalized=True, return_complex=True)
                rs = torch.stft(rw, n_fft=n_fft, hop_length=hop, win_length=win_len,
                                window=window, center=True, normalized=True, return_complex=True)
                ps_ri = torch.stack((ps.real, ps.imag), dim=1)
                rs_ri = torch.stack((rs.real, rs.imag), dim=1)
                psc, psm, ps_pow = self._compress(ps_ri)
                rsc, rsm, rs_pow = self._compress(rs_ri)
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
            + c.phase_deriv_weight * l_phase
            + c.mr_mag_weight * l_mr_mag
            + c.mr_sc_weight * l_mr_sc
            + c.mr_complex_weight * l_mr_c
        )
        parts = {
            "低频复谱": lc_low.detach(),
            "中频复谱": lc_mid.detach(),
            "高频复谱": lc_high.detach(),
            "压缩幅度": lm.detach(),
            "线性幅度": l_lin_mag.detach(),
            "漏噪TopK": l_leak_topk.detach(),
            "时频差分": l_delta.detach(),
            "相位导数": l_phase.detach(),
            "多分辨率幅度": l_mr_mag.detach(),
            "多分辨率SC": l_mr_sc.detach(),
            "多分辨率复谱": l_mr_c.detach(),
            "归一化尺度均值": scale.mean().detach(),
        }
        return total, parts

    def forward(self, prediction, target, lengths=None, normalization_scale=None):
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
        c = self.config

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
            ref_valid = torch.where(valid[:, None, None, :], ref, torch.zeros_like(ref))
            count = lengths.to(dtype) * freq
            scale = (ref_valid.square().sum((1, 2, 3)) / count).sqrt()
        else:
            scale = torch.as_tensor(normalization_scale, device=pred.device, dtype=dtype)
            if scale.shape != (b,) or not bool(torch.isfinite(scale).all()) or bool((scale < 0).any()):
                raise ValueError("normalization_scale须为[B]有限非负谱RMS")
        raw_scale = scale.detach()
        scale = raw_scale.clamp_min(c.scale_floor)
        if c.pure_noise_scale is not None:
            is_pure_noise = raw_scale <= 1e-12
            scale = torch.where(is_pure_noise, scale.new_full((), c.pure_noise_scale), scale)

        if all_equal_full:
            return self._compute_batch(pred, ref, scale)

        # 变长批次按有效帧切片独立计算，确保iSTFT与MR-STFT完全隔离padding。
        totals = []
        parts_accum = None
        for i in range(b):
            li = int(lengths[i].item())
            t_i, p_i = self._compute_batch(pred[i:i + 1, :, :, :li], ref[i:i + 1, :, :, :li], scale[i:i + 1])
            totals.append(t_i)
            if parts_accum is None:
                parts_accum = {k: v for k, v in p_i.items()}
            else:
                for k, v in p_i.items():
                    parts_accum[k] = parts_accum[k] + v
        total = sum(totals) / b
        parts = {k: v / b for k, v in parts_accum.items()}
        return total, parts

