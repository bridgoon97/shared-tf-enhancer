"""三档脏污堵孔增强（开关化，第1步 blockage_prob=0.0，第2步 blockage_prob=0.08）与反事实探针。"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class BlockageAugmentConfig:
    """单麦失效三档增强配置。通道序默认 [FF=0, FB=1, VPU=2]，永不同时堵死两路麦。"""
    blockage_prob: float = 0.0  # 第1步设为 0.0；第2步微调设为 0.08
    ff_index: int = 0
    fb_index: int = 1
    ff_share: float = 0.5  # 失效样本中分配给 FF 的比例，其余分配给 FB
    tier_probs: tuple = (0.5, 0.3, 0.2)  # (severe_clog, dead_floor, digital_zero)
    severe_atten_db_range: tuple = (-35.0, -15.0)
    severe_lpf_hz_range: tuple = (300.0, 1500.0)
    dead_atten_db_range: tuple = (-60.0, -40.0)
    self_noise_rel_db_range: tuple = (-55.0, -38.0)  # 相对该通道自身 RMS 的电底噪范围
    min_self_noise_rms: float = 1e-4  # 当通道原能量极低时的电底噪下限
    sample_rate: int = 16000
    n_fft: int = 512

    def __post_init__(self):
        if not 0.0 <= self.blockage_prob <= 1.0:
            raise ValueError("blockage_prob 须落在 [0, 1]")
        if self.ff_index == self.fb_index or self.ff_index < 0 or self.fb_index < 0:
            raise ValueError("ff_index 与 fb_index 须为非负且互异")
        if not 0.0 <= self.ff_share <= 1.0:
            raise ValueError("ff_share 须落在 [0, 1]")
        if len(self.tier_probs) != 3 or any(p < 0 for p in self.tier_probs) or abs(sum(self.tier_probs) - 1.0) > 1e-6:
            raise ValueError("tier_probs 须为 3 项非负且和为 1")
        for name in (
            "severe_atten_db_range", "severe_lpf_hz_range",
            "dead_atten_db_range", "self_noise_rel_db_range",
        ):
            lo, hi = getattr(self, name)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError(f"{name} 须为有限有序区间")
        if self.severe_lpf_hz_range[0] <= 0 or self.severe_lpf_hz_range[1] >= self.sample_rate / 2.0:
            raise ValueError("severe_lpf_hz_range 须落在 (0, Nyquist)")
        if self.min_self_noise_rms < 0 or self.n_fft != 512:
            raise ValueError("min_self_noise_rms 须非负，且当前仅支持 n_fft=512")


class TriMicBlockageAugment:
    """在 STFT 复谱张量 [B, M, 2, 256, T] 上执行三档单麦脏污堵孔增强。"""

    def __init__(self, config=None):
        self.config = config or BlockageAugmentConfig()
        c = self.config
        # 去 DC 后 bin 0 对应 FFT bin 1 = fs / n_fft
        self.freqs_hz = torch.arange(1, c.n_fft // 2 + 1, dtype=torch.float32) * (c.sample_rate / c.n_fft)

    def _rand_uniform(self, lo, hi, generator):
        u = float(torch.rand((), generator=generator).item())
        return lo + (hi - lo) * u

    def _lpf_response(self, cutoff_hz, device, dtype):
        freqs = self.freqs_hz.to(device=device, dtype=dtype)
        # 2 阶平滑低通幅频响应，无锐边振铃
        return torch.rsqrt(1.0 + (freqs / cutoff_hz).pow(4))

    def apply_tier(self, chan_spec, tier, generator=None):
        """对单条单通道复谱 [2, 256, T] 施加指定档位堵孔退化。"""
        c = self.config
        if tier == "digital_zero":
            return torch.zeros_like(chan_spec)
        if tier not in ("severe_clog", "dead_floor"):
            raise ValueError(f"未知堵孔档位: {tier}")

        device, dtype = chan_spec.device, chan_spec.dtype
        chan_rms = float(chan_spec.square().mean().sqrt().item())
        rel_db = self._rand_uniform(*c.self_noise_rel_db_range, generator)
        noise_rms = max(chan_rms * (10.0 ** (rel_db / 20.0)), c.min_self_noise_rms)
        # 实虚分量各分担 1/sqrt(2) 幅度，使复谱每分量 RMS 与 noise_rms 匹配
        noise = torch.randn(chan_spec.shape, generator=generator, device="cpu", dtype=dtype).to(device)
        noise = noise * (noise_rms / math.sqrt(2.0))

        if tier == "severe_clog":
            atten_db = self._rand_uniform(*c.severe_atten_db_range, generator)
            cutoff_hz = self._rand_uniform(*c.severe_lpf_hz_range, generator)
            gain = (10.0 ** (atten_db / 20.0)) * self._lpf_response(cutoff_hz, device, dtype)[None, :, None]
            return chan_spec * gain + noise

        atten_db = self._rand_uniform(*c.dead_atten_db_range, generator)
        gain = 10.0 ** (atten_db / 20.0)
        return chan_spec * gain + noise

    def __call__(self, inputs, generator=None, return_meta=False):
        """inputs=[B, M, 2, 256, T]。blockage_prob=0 时零拷贝原样返回。"""
        if inputs.ndim != 5 or inputs.shape[2] != 2 or inputs.shape[3] != 256:
            raise ValueError("inputs 须为 [B, M, 2, 256, T]")
        c = self.config
        b = inputs.shape[0]
        if max(c.ff_index, c.fb_index) >= inputs.shape[1]:
            raise ValueError("inputs 通道数小于 ff_index / fb_index")

        if c.blockage_prob <= 0.0:
            meta = [{"blocked_mic": -1, "tier": "none"} for _ in range(b)]
            return (inputs, meta) if return_meta else inputs

        out = inputs.clone()
        meta = []
        t0, t1, _ = c.tier_probs
        for i in range(b):
            u_block = float(torch.rand((), generator=generator).item())
            if u_block >= c.blockage_prob:
                meta.append({"blocked_mic": -1, "tier": "none"})
                continue
            u_mic = float(torch.rand((), generator=generator).item())
            mic_idx = c.ff_index if u_mic < c.ff_share else c.fb_index
            u_tier = float(torch.rand((), generator=generator).item())
            if u_tier < t0:
                tier = "severe_clog"
            elif u_tier < t0 + t1:
                tier = "dead_floor"
            else:
                tier = "digital_zero"
            out[i, mic_idx] = self.apply_tier(out[i, mic_idx], tier, generator=generator)
            meta.append({"blocked_mic": mic_idx, "tier": tier})
        return (out, meta) if return_meta else out


@torch.no_grad()
def run_counterfactual_probe(model, inputs, ff_index=0, fb_index=1):
    """三路反事实探针：分别输出正常 [FF,FB,VPU]、置零 FB 与置零 FF 的增强复谱。"""
    was_training = model.training
    model.eval()
    try:
        y_full, _ = model(inputs)
        x_no_fb = inputs.clone()
        x_no_fb[:, fb_index].zero_()
        y_no_fb, _ = model(x_no_fb)
        x_no_ff = inputs.clone()
        x_no_ff[:, ff_index].zero_()
        y_no_ff, _ = model(x_no_ff)
        return {"full": y_full, "zero_fb": y_no_fb, "zero_ff": y_no_ff}
    finally:
        if was_training:
            model.train()
