"""GTCRN 双通道 4k Map 的两个独立训练损失。推理端无需导入本模块。"""
import math

import torch
from torch.nn import functional as F

from .losses import HarmonicHybridLoss, HarmonicHybridLossConfig


def s1b_config():
    """固定实验基线，禁止直接使用旧损失类的非中性默认值。"""
    return HarmonicHybridLossConfig(
        center=False, scale_floor=0.0092, pure_noise_scale=0.1112,
        power_epsilon=1e-3, charbonnier_eps=2e-3,
        low_complex_weight=0.35, mid_complex_weight=0.08, high_complex_weight=0.0,
        magnitude_weight=0.7, harmonic_band_weight=1.5, phase_deriv_weight=0.15,
        mr_mag_weight=0.6, mr_complex_weight=0.0, high_band_weight=1.0,
        under_est_weight=1.0, high_under_est_weight=1.0,
        silent_frame_over_est_weight=1.0, valley_over_est_weight=1.0,
        lin_mag_weight=0.0, mr_sc_weight=0.0, delta_mag_weight=0.0,
        leak_topk_weight=0.0, leak_topk_ratio=0.03, leak_cap=1.0,
    )


def ramp(step):
    """step 为即将执行的全局参数更新序号，从 1 开始。0 用于初始化测试。"""
    if type(step) is not int or step < 0:
        raise ValueError("step 须为非负整数")
    return min(1.0, max(0.0, (step - 5000) / 10000))


@torch.no_grad()
def local_q(speech, noise, active, r):
    """输入为有效帧上的原始 FB 分量复谱。仅输出中频 q 和可调掩码。"""
    # 四帧局部功率先按句算底限。平均池化只补左边，不引入未来帧。
    def power(x):
        p = x.square().sum(1)
        n = torch.arange(1, p.size(-1) + 1, device=p.device).clamp_max(4)
        return F.avg_pool1d(F.pad(p, (3, 0)), 4, stride=1) * 4 / n

    ps, pn = power(speech), power(noise)
    eps = ((ps + pn).amax((1, 2), keepdim=True) * 1e-10).clamp_min(1e-20)
    ps, pn = ps[:, 48:128], pn[:, 48:128]
    eligible = active[:, 48:128] & ((ps > eps) | (pn > eps))
    snr_db = 10 * torch.log10((ps + eps) / (pn + eps))
    q = 0.1 + 0.9 * torch.sigmoid((snr_db - 3) / 4)
    return torch.where(eligible, 1 - r * (1 - q), 1.0), eligible


def mid_distance(u, v, q, eps):
    """复谱压缩之后才取模长。先混合平方距离，再做平滑。"""
    dc2 = (u - v).square().sum(1)
    dm2 = (torch.linalg.vector_norm(u, dim=1) - torch.linalg.vector_norm(v, dim=1)).square()
    return torch.sqrt((1 - q) * dm2 + q * dc2 + eps ** 2) - eps


class GT60Loss(HarmonicHybridLoss):
    """单个作业绑定一个分支。通过差值替换 S1B 中的对应项。"""

    def __init__(self, mode):
        if mode not in ("Q60", "H60"):
            raise ValueError("mode 只能为 Q60 或 H60")
        super().__init__(s1b_config())
        self.mode = mode

    def forward(self, prediction, target, lengths=None, normalization_scale=None,
                *, step, speech=None, noise=None):
        r = ramp(step)
        if self.mode == "Q60":
            for x in (speech, noise):
                if (not isinstance(x, torch.Tensor) or x.shape != prediction.shape
                        or x.device != prediction.device or not x.is_floating_point()):
                    raise ValueError("Q60 需要同形同设备的 FB 语音与噪声实虚谱")
        elif speech is not None or noise is not None:
            raise ValueError("H60 不接收语音或噪声分量")

        base, parts = super().forward(prediction, target, lengths, normalization_scale)
        if r == 0:
            return base, parts

        # 与原损失相同，先按有效长度切片，隔离补零区域和变长样本。
        p = prediction.to(base.dtype)
        t = target.detach().to(base.dtype)
        scale = None if normalization_scale is None else torch.as_tensor(
            normalization_scale, device=p.device, dtype=p.dtype).detach()
        inputs = [p, t]
        if self.mode == "Q60":
            inputs.extend([speech.detach().to(p.dtype), noise.detach().to(p.dtype)])
        if lengths is None or bool((torch.as_tensor(lengths) == p.size(-1)).all()):
            changes = self._change(r, scale, *inputs)
        else:
            rows = [
                self._change(r, None if scale is None else scale[i:i+1],
                             *(z[i:i+1, ..., :n] for z in inputs))
                for i, n in enumerate(torch.as_tensor(lengths).tolist())
            ]
            changes = {k: torch.stack([row[k] for row in rows]).mean() for k in rows[0]}

        delta = changes.pop("增量")
        for name, value in changes.items():
            parts[name] = value.detach()
        parts["相对原始总损失增量"] = delta.detach()
        return base + delta, parts

    def _change(self, r, scale, p, t, speech=None, noise=None):
        c = self.config
        if scale is None:
            scale = (t.square().sum((1, 2, 3)) / (t.size(2) * t.size(3))).sqrt()
        scale = torch.where(scale <= 1e-12, c.pure_noise_scale,
                            scale.clamp_min(c.scale_floor))[:, None, None, None]
        band = slice(48, 128) if self.mode == "Q60" else slice(128, 256)
        target = t / scale
        active, silent, _, _ = self._build_activity_masks(target.square().sum(1))
        u, pm, pp = self._compress(p[:, :, band] / scale)
        v, tm, tp = self._compress(target[:, :, band])

        if self.mode == "Q60":
            q, mask = local_q(speech, noise, active, r)
            old = self._complex_distance(u - v)
            new = mid_distance(u, v, q, c.charbonnier_eps)
            return {
                "增量": c.mid_complex_weight * (new - old).mean(),
                "中频复谱": new.mean(),
                "中频可调比例": mask.to(q.dtype).mean(),
                "中频平均相位系数": q.mean(),
            }

        # 高频静音、局部谷底互斥。阈值采用 F1 的全句与当前帧较大值。
        threshold = torch.maximum(tp.amax((1, 2), keepdim=True) * 1e-4,
                                  tp.amax(1, keepdim=True) * 10 ** -2.2)
        valley = (~silent) & (tp <= threshold)
        extra = r * (pm > tm) * (1.2 * silent.to(pm.dtype) + 1.5 * valley.to(pm.dtype))
        # 高频原权重为 1。保留全带归一化频权和全带分母。
        count = c.harmonic_end_bin - c.harmonic_start_bin
        width = 256 + count * (c.harmonic_band_weight - 1)
        mag_delta = (self._distance(pm - tm) * extra).mean() * 128 / width
        diff = self._linear_mag(pp) - self._linear_mag(tp)
        linear = (self._distance(diff) * (1 + extra)).mean()
        leak = (diff.relu() * silent).flatten(1)
        k = max(1, math.ceil(leak.size(1) * c.leak_topk_ratio))
        top = leak.topk(k, dim=1, sorted=False).values
        sparse = (self._distance(top) + 0.5 * top.square() / (1 + top / c.leak_cap)).mean()
        dt = self._distance(pm.diff(dim=-1) - tm.diff(dim=-1)).mean() if pm.size(-1) > 1 else pm.new_zeros(())
        return {
            "增量": c.magnitude_weight * mag_delta + r * (0.12 * sparse + 0.05 * linear + 0.10 * dt),
            "高频压缩幅度增量": mag_delta,
            "高频线性幅度": linear,
            "高频静音尖峰": sparse,
            "高频时间差分": dt,
        }
