"""只用训练集拟合。按 FB、VPU 分开缩放和硬截断，推理端使用固定常数。"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Calibration:
    power_ref: tuple[float, float]
    scale: tuple[float, float]
    clip: tuple[float, float]

    def __post_init__(self):
        for key in ("power_ref", "scale", "clip"):
            pair = tuple(getattr(self, key))
            if len(pair) != 2 or not all(math.isfinite(x) and x > 0 for x in pair):
                raise ValueError(f"{key} 必须给出 FB 和 VPU 的有限正数")
            object.__setattr__(self, key, pair)


def _raw(power, ref):
    return torch.log1p(power / ref)


def append_lps(low, cal):
    """输入为已按主干增益归一化的 [B,4,128,T]。推理时在 DSP 端执行。"""
    if low.ndim != 4 or low.shape[1:3] != (4, 128) or not low.is_floating_point():
        raise ValueError("需要浮点 [B,4,128,T] 复谱")
    ri = low.float()
    power = ri[:, 0::2].square() + ri[:, 1::2].square()
    ref, scale, clip = [ri.new_tensor(v).view(1, 2, 1, 1)
                        for v in (cal.power_ref, cal.scale, cal.clip)]
    feat = torch.minimum(_raw(power, ref) * scale, clip)
    return torch.cat((low, feat.to(low.dtype)), dim=1)


def sample_training(batches, *, seed=42, per_item=1024, max_items=1024):
    """每条随机抽取成对时频点。调用方传入已打乱且无补零的训练集复谱。"""
    rng = torch.Generator().manual_seed(seed)
    pieces = []
    for batch in batches:
        if batch.ndim == 5 and batch.shape[1:4] == (2, 2, 256):
            batch = batch[:, :, :, :128].flatten(1, 2)
        if batch.ndim != 4 or batch.shape[1:3] != (4, 128) or not batch.is_floating_point():
            raise ValueError("需要双麦 256 点复谱或四通道低频实虚部")
        for row in batch.detach():
            ri = row.float().reshape(2, 2, -1)
            idx = torch.randperm(ri.shape[-1], generator=rng)[:per_item]
            pieces.append(ri.index_select(-1, idx.to(ri.device)).cpu())
            if len(pieces) == max_items:
                return torch.cat(pieces, dim=-1)
    if not pieces:
        raise ValueError("空校准集")
    return torch.cat(pieces, dim=-1)


def _check(samples):
    if (samples.ndim != 3 or samples.shape[:2] != (2, 2) or not samples.shape[-1]
            or not samples.is_floating_point() or not torch.isfinite(samples).all()):
        raise ValueError("需要有限训练样本 [2,2,N]")
    return samples.detach().cpu().float()


def fit(samples, *, ref_q=0.90, align_q=0.99, clip_q=0.999):
    """把每路 LPS 的 P99 对齐到该麦实虚部绝对值的 P99，限幅不超过 RI 尾部。"""
    if not 0 < ref_q < align_q < clip_q < 1:
        raise ValueError("分位点须满足 0 < ref_q < align_q < clip_q < 1")
    ref, gain, limit = [], [], []
    for ri in _check(samples):
        power = ri.square().sum(0)
        p0 = power.quantile(ref_q)
        if p0 <= 0 or not p0.isfinite():
            raise ValueError("参考功率无效，请检查麦序、静音占比和信号幅度")
        raw = _raw(power, p0)
        scale = ri.abs().quantile(align_q) / raw.quantile(align_q)
        cap = torch.minimum(ri.abs().quantile(clip_q), raw.quantile(clip_q) * scale)
        ref.append(p0.item())
        gain.append(scale.item())
        limit.append(cap.item())
    return Calibration(ref, gain, limit)


def audit(samples, cal):
    """在独立训练子集上检查固定校准值。统计每路的量级、动态范围和饱和比例。"""
    stats = {}
    for i, ri in enumerate(_check(samples)):
        raw = _raw(ri.square().sum(0), cal.power_ref[i]) * cal.scale[i]
        x = ri.abs()
        y = raw.clamp_max(cal.clip[i])
        if not raw.isfinite().all() or x.quantile(.99) <= 0:
            raise ValueError("验算子集退化或出现非有限值")
        stats[("FB", "VPU")[i]] = {
            "ri_p99": x.quantile(.99).item(),
            "lps_p99": y.quantile(.99).item(),
            "p99_ratio": (y.quantile(.99) / x.quantile(.99)).item(),
            "rms_ratio": (y.square().mean() / x.square().mean()).sqrt().item(),
            "clip_rate": (raw >= cal.clip[i]).float().mean().item(),
            "ri_p999": x.quantile(.999).item(),
            "lps_p999": y.quantile(.999).item(),
        }
    return stats


def check_ranges(report):
    for mic, s in report.items():
        if not (0.8 <= s["p99_ratio"] <= 1.25 and 0.5 <= s["rms_ratio"] <= 2.0
                and s["clip_rate"] <= 0.005):
            raise ValueError(f"{mic} 动态范围或饱和率超限，停止开训。{s}")


def select(samples, tuning):
    """先试默认分位。未通过时仅用训练选参子集比较候选。独立复核集不参与。"""
    if torch.equal(samples, tuning):
        raise ValueError("拟合和选参抽样必须独立")
    passed = []
    history = []
    grid = [(.90, .999)] + [(q, c) for q in (.75, .90, .95)
                            for c in (.999, .9995) if (q, c) != (.90, .999)]
    for ref_q, clip_q in grid:
        try:
            cal = fit(samples, ref_q=ref_q, clip_q=clip_q)
            report = audit(tuning, cal)
            check_ranges(report)
        except ValueError as exc:
            history.append((ref_q, clip_q, str(exc)))
            continue
        history.append((ref_q, clip_q, report))
        score = max(abs(math.log(s["rms_ratio"])) for s in report.values())
        passed.append((score, ref_q, clip_q))
        if len(history) == 1:
            break
    if not passed:
        raise ValueError(f"无合格训练集参数，停止校准。{history}")
    _, ref_q, clip_q = min(passed, key=lambda item: item[0])
    return dict(ref_q=ref_q, clip_q=clip_q), history
