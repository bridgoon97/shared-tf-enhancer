"""阶段2可选生成式判别器（MPD + MRD）与静音门控对抗/特征匹配损失。

仅用于训练期，部署导出时完全丢弃，不增加NPU参数、算力与状态。
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from .losses import spec_to_waveform


class PeriodDiscriminator(nn.Module):
    """按固定素数周期将波形折成2D，判别周期性谐波锐度。"""

    def __init__(self, period, base_channels=16):
        super().__init__()
        self.period = period
        c = base_channels
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, c, (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(c, c * 2, (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(c * 2, c * 4, (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(c * 4, c * 8, (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(c * 8, c * 8, (3, 1), stride=(1, 1), padding=(1, 0))),
        ])
        self.post = weight_norm(nn.Conv2d(c * 8, 1, (3, 1), stride=(1, 1), padding=(1, 0)))

    def forward_map(self, wav):
        # wav: [B, L] -> logit_map: [B, 1, T_out, period]
        b, length = wav.shape
        if length % self.period != 0:
            pad = self.period - (length % self.period)
            wav = F.pad(wav, (0, pad), mode="reflect" if length > pad else "constant")
        x = wav.view(b, 1, wav.shape[-1] // self.period, self.period)
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x, fmap

    def forward(self, wav):
        x, fmap = self.forward_map(wav)
        return x.flatten(1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), base_channels=16):
        super().__init__()
        self.sub = nn.ModuleList([PeriodDiscriminator(p, base_channels) for p in periods])

    def forward_maps(self, wav):
        maps, fmaps = [], []
        for d in self.sub:
            lmap, fm = d.forward_map(wav)
            maps.append(lmap)
            fmaps.append(fm)
        return maps, fmaps

    def forward(self, wav):
        maps, fmaps = self.forward_maps(wav)
        return [m.flatten(1) for m in maps], fmaps


class ResolutionSTFTDiscriminator(nn.Module):
    """在指定STFT压缩幅度谱上判别谐波条纹与谷底纹理。"""

    def __init__(self, n_fft, hop_length, win_length, base_channels=16, compression=0.3, eps=1e-8):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.compression = compression
        self.eps = eps
        c = base_channels
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, c, (3, 9), stride=(1, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(c, c * 2, (3, 9), stride=(2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(c * 2, c * 4, (3, 9), stride=(2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(c * 4, c * 4, (3, 3), stride=(2, 1), padding=(1, 1))),
            weight_norm(nn.Conv2d(c * 4, c * 4, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])
        self.post = weight_norm(nn.Conv2d(c * 4, 1, (3, 3), stride=(1, 1), padding=(1, 1)))

    def forward_map(self, wav):
        # wav: [B, L] -> logit_map: [B, 1, F_out, T_out]
        if wav.shape[-1] < self.n_fft:
            wav = F.pad(wav, (0, self.n_fft - wav.shape[-1]))
        window = torch.hann_window(self.win_length, periodic=True, device=wav.device, dtype=wav.dtype)
        spec = torch.stft(
            wav, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
            window=window, center=True, normalized=True, return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()
        mag = (power + self.eps).pow(self.compression / 2) - self.eps ** (self.compression / 2)
        x = mag.unsqueeze(1)  # [B, 1, F, T]
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x, fmap

    def forward(self, wav):
        x, fmap = self.forward_map(wav)
        return x.flatten(1), fmap


class MultiResolutionSTFTDiscriminator(nn.Module):
    def __init__(self, resolutions=((512, 160, 480), (1024, 256, 960), (2048, 512, 1920)),
                 base_channels=16, compression=0.3):
        super().__init__()
        self.sub = nn.ModuleList([
            ResolutionSTFTDiscriminator(n, h, w, base_channels, compression)
            for n, h, w in resolutions
        ])

    def forward_maps(self, wav):
        maps, fmaps = [], []
        for d in self.sub:
            lmap, fm = d.forward_map(wav)
            maps.append(lmap)
            fmaps.append(fm)
        return maps, fmaps

    def forward(self, wav):
        maps, fmaps = self.forward_maps(wav)
        return [m.flatten(1) for m in maps], fmaps


@dataclass(frozen=True)
class HarmonicGANConfig:
    loss_type: str = "hinge"
    adv_weight: float = 0.05
    fm_weight: float = 2.0
    silence_rms_threshold: float = 1e-4
    frame_level_adv_gating: bool = True
    frame_active_rel_db: float = -25.0
    edge_erode_frames: int = 2
    periods: tuple = (2, 3, 5, 7, 11)
    mrd_resolutions: tuple = (
        (512, 160, 480),
        (1024, 256, 960),
        (2048, 512, 1920),
    )
    base_channels: int = 16
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 480
    center: bool = False

    def __post_init__(self):
        if self.loss_type not in ("hinge", "lsgan"):
            raise ValueError("loss_type须为hinge或lsgan")
        if not all(
            math.isfinite(v)
            for v in (
                self.adv_weight, self.fm_weight,
                self.silence_rms_threshold, self.frame_active_rel_db,
            )
        ):
            raise ValueError("GAN配置标量必须有限")
        if self.adv_weight < 0 or self.fm_weight < 0 or self.silence_rms_threshold < 0:
            raise ValueError("权重与静音阈值不能为负")
        if self.frame_active_rel_db > 0:
            raise ValueError("frame_active_rel_db不能为正")
        if type(self.edge_erode_frames) is not int or self.edge_erode_frames < 0:
            raise ValueError("edge_erode_frames须为非负整数")
        if self.base_channels < 4:
            raise ValueError("base_channels过小")


class HarmonicGANLoss(nn.Module):
    """封装MPD + MRD的判别器与生成器损失。

    支持两级防拟声门控：
    1. 句子级门控：目标波形RMS低于silence_rms_threshold的纯噪/静音样本全项置0。
    2. 帧级对抗门控（默认开启）：仅在目标语音严格活跃（并内缩边界）的时间步计算l_adv，
       停顿间隙与语音起止边缘外侧l_adv权重为0，同时保留全段配对l_fm对齐干净静音特征。
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or HarmonicGANConfig()
        c = self.config
        self.mpd = MultiPeriodDiscriminator(c.periods, c.base_channels)
        self.mrd = MultiResolutionSTFTDiscriminator(c.mrd_resolutions, c.base_channels)

    def _run_all_maps(self, wav):
        p_maps, p_fmaps = self.mpd.forward_maps(wav)
        r_maps, r_fmaps = self.mrd.forward_maps(wav)
        # 标记每个logit_map的时间轴维：MPD为dim=2([B,1,T,P])，MRD为dim=3([B,1,F,T])
        time_dims = [2] * len(p_maps) + [3] * len(r_maps)
        return p_maps + r_maps, time_dims, p_fmaps + r_fmaps

    def _run_all(self, wav):
        maps, _, fmaps = self._run_all_maps(wav)
        return [m.flatten(1) for m in maps], fmaps

    def _active_mask(self, target_wav):
        rms = target_wav.square().mean(dim=-1).sqrt()
        return (rms > self.config.silence_rms_threshold).to(target_wav.dtype)

    def _frame_active_mask(self, target_wav, utt_active):
        """从原始尺度目标波形计算帧级活跃掩码[B, 1, T_env]（内缩版）与采样级平滑门控[B, L]。"""
        c = self.config
        length = target_wav.shape[-1]
        win = min(c.win_length, length)
        hop = min(c.hop_length, max(1, win // 2))
        frame_power = F.avg_pool1d(
            target_wav.square().unsqueeze(1),
            kernel_size=win,
            stride=hop,
            padding=win // 2,
        )  # [B, 1, T_env]
        peak_power = frame_power.amax(dim=-1, keepdim=True)
        rel_thresh = 10.0 ** (c.frame_active_rel_db / 10.0)
        abs_thresh = c.silence_rms_threshold ** 2
        raw = ((frame_power > abs_thresh) & (frame_power > peak_power * rel_thresh)).to(target_wav.dtype)
        raw = raw * utt_active[:, None, None]

        k = c.edge_erode_frames
        if k > 0 and raw.shape[-1] >= 2 * k + 1:
            eroded = -F.max_pool1d(-raw, kernel_size=2 * k + 1, stride=1, padding=k)
            # 极短活跃片段若被完全腐蚀，回退到未腐蚀帧掩码，避免误丢整句。
            keep_eroded = eroded.sum(dim=-1, keepdim=True) > 0
            frame_mask = torch.where(keep_eroded, eroded, raw)
        else:
            frame_mask = raw
        # 采样级包络门控：在停顿与语音边缘外侧精确为0，阻断MPD/MRD大感受野梯度倒灌。
        sample_mask = F.interpolate(raw, size=length, mode="linear", align_corners=False).squeeze(1)
        return frame_mask, sample_mask

    @staticmethod
    def _align_time_weights(frame_mask, target_len):
        """将帧级掩码[B, 1, T_env]对齐到判别器logit时间轴[B, target_len]。"""
        pooled = F.interpolate(frame_mask, size=target_len, mode="area").squeeze(1)
        hard = torch.where(pooled >= 0.5, pooled, torch.zeros_like(pooled))
        has_hard = hard.sum(dim=1, keepdim=True) > 0
        return torch.where(has_hard, hard, pooled)

    def _prepare_waveforms(self, pred_wav, target_wav):
        if pred_wav.shape != target_wav.shape or pred_wav.ndim != 2:
            raise ValueError("波形形状须为[B,L]且预测与目标一致")
        dtype = torch.float64 if pred_wav.dtype == torch.float64 else torch.float32
        p = pred_wav.to(dtype)
        r = target_wav.detach().to(dtype)
        active = self._active_mask(r)
        frame_mask, sample_mask = self._frame_active_mask(r, active)
        # 按目标波形RMS归一化，防止绝对音量差异破坏判别器尺度。
        rms = r.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(max(self.config.silence_rms_threshold, 1e-6))
        return p / rms, r / rms, active, frame_mask, sample_mask

    def discriminator_loss(self, pred_wav, target_wav):
        """判别器更新损失。内部自动detach预测波形。"""
        p, r, active, _, _ = self._prepare_waveforms(pred_wav.detach(), target_wav)
        denom = active.sum()
        if float(denom.item()) == 0.0:
            zero = p.new_zeros(())
            return zero, {"判别器损失": zero.detach(), "有效语音样本数": denom.detach()}
        real_logits, _ = self._run_all(r)
        fake_logits, _ = self._run_all(p)
        losses = []
        for rl, fl in zip(real_logits, fake_logits):
            if self.config.loss_type == "hinge":
                per_utt = F.relu(1.0 - rl).mean(dim=1) + F.relu(1.0 + fl).mean(dim=1)
            else:
                per_utt = (rl - 1.0).square().mean(dim=1) + fl.square().mean(dim=1)
            losses.append((per_utt * active).sum() / denom)
        total = sum(losses) / len(losses)
        return total, {"判别器损失": total.detach(), "有效语音样本数": denom.detach()}

    def generator_loss(self, pred_wav, target_wav):
        """生成器对抗与特征匹配损失。静音样本与停顿帧不施加对抗激励。"""
        p, r, active, frame_mask, sample_mask = self._prepare_waveforms(pred_wav, target_wav)
        denom = active.sum()
        if float(denom.item()) == 0.0:
            zero = p.new_zeros(())
            return zero, {
                "对抗损失": zero.detach(),
                "特征匹配": zero.detach(),
                "有效语音样本数": denom.detach(),
                "活跃对抗帧占比": zero.detach(),
            }
        with torch.no_grad():
            _, _, real_fmaps = self._run_all_maps(r)

        need_fm = self.config.fm_weight > 0
        need_adv = self.config.adv_weight > 0
        if need_fm or not self.config.frame_level_adv_gating:
            fake_maps_full, time_dims, fake_fmaps = self._run_all_maps(p)
        else:
            fake_maps_full, time_dims, fake_fmaps = None, None, None

        if self.config.frame_level_adv_gating and need_adv:
            # 仅对对抗分支施加输入采样级门控，彻底阻断MPD/MRD大感受野梯度倒灌进停顿区。
            adv_maps, adv_time_dims, _ = self._run_all_maps(p * sample_mask)
        elif fake_maps_full is not None:
            adv_maps, adv_time_dims = fake_maps_full, time_dims
        else:
            adv_maps, adv_time_dims = [], []

        adv_terms = []
        for fmap_logit, t_dim in zip(adv_maps, adv_time_dims):
            if self.config.frame_level_adv_gating:
                reduce_dim = 3 if t_dim == 2 else 2
                if self.config.loss_type == "hinge":
                    per_t = (-fmap_logit).mean(dim=(1, reduce_dim))  # [B, T_out]
                else:
                    per_t = (fmap_logit - 1.0).square().mean(dim=(1, reduce_dim))
                w = self._align_time_weights(frame_mask, per_t.shape[1])
                w_sum = w.sum(dim=1)
                valid_utt = (w_sum > 0).to(p.dtype) * active
                utt_denom = valid_utt.sum()
                if float(utt_denom.item()) > 0.0:
                    per_utt = (per_t * w).sum(dim=1) / w_sum.clamp_min(1.0)
                    adv_terms.append((per_utt * valid_utt).sum() / utt_denom)
            else:
                fl = fmap_logit.flatten(1)
                if self.config.loss_type == "hinge":
                    per_utt = (-fl).mean(dim=1)
                else:
                    per_utt = (fl - 1.0).square().mean(dim=1)
                adv_terms.append((per_utt * active).sum() / denom)
        l_adv = sum(adv_terms) / len(adv_terms) if adv_terms else p.new_zeros(())

        if need_fm and fake_fmaps is not None:
            fm_terms = []
            for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
                for rf, ff in zip(rf_list, ff_list):
                    diff = (ff - rf.detach()).abs().flatten(1).mean(dim=1)
                    fm_terms.append((diff * active).sum() / denom)
            l_fm = sum(fm_terms) / len(fm_terms)
        else:
            l_fm = p.new_zeros(())

        active_frame_ratio = (
            (frame_mask.mean(dim=(1, 2)) * active).sum() / denom
            if self.config.frame_level_adv_gating
            else p.new_ones(())
        )
        total = self.config.adv_weight * l_adv + self.config.fm_weight * l_fm
        return total, {
            "对抗损失": l_adv.detach(),
            "特征匹配": l_fm.detach(),
            "有效语音样本数": denom.detach(),
            "活跃对抗帧占比": active_frame_ratio.detach(),
        }

    def spectra_to_waveforms(self, pred_spec, target_spec):
        c = self.config
        pred_wav = spec_to_waveform(pred_spec, c.n_fft, c.hop_length, c.win_length, c.center)
        target_wav = spec_to_waveform(target_spec.detach(), c.n_fft, c.hop_length, c.win_length, c.center)
        return pred_wav, target_wav
