"""内网诊断。复谱均已按相同的增益与时间基准对齐。"""
import torch


def vpu_probes(x):
    """对已归一化的 [B,2,2,256,T] 输入做反事实干预。移帧空位补零。"""
    if x.ndim != 5 or x.shape[1:4] != (2, 2, 256) or x.shape[-1] < 2:
        raise ValueError("需要至少两帧双麦复谱")
    for name in ("静音", "去除低频", "延后一帧", "提前一帧"):
        alt = x.clone()
        if name == "静音":
            alt[:, 1] = 0
        elif name == "去除低频":
            alt[:, 1, :, :48] = 0
        elif name == "延后一帧":
            alt[:, 1, :, :, 1:] = x[:, 1, :, :, :-1]
            alt[:, 1, :, :, 0] = 0
        else:
            alt[:, 1, :, :, :-1] = x[:, 1, :, :, 1:]
            alt[:, 1, :, :, -1] = 0
        yield name, alt


def listen_views(y, fixed):
    """返回原始、截到 4 kHz、固定高频三种复谱。禁止把拼接结果当整机输出。"""
    if y.shape != fixed.shape or y.ndim != 4 or y.shape[1:3] != (2, 256):
        raise ValueError("需要同形 [B,2,256,T] 输出")
    low = y[:, :, :128]
    high = fixed[:, :, 128:]
    return y, torch.cat((low, torch.zeros_like(high)), 2), torch.cat((low, high), 2)


def noise_sensitivity(pred, target):
    """同一句的十次混噪 [10,2,256,T] 和同一目标 [2,256,T]。按复数平方模计。"""
    if (pred.ndim != 4 or pred.shape[:3] != (10, 2, 256)
            or pred.shape[1:] != target.shape or not pred.is_floating_point()):
        raise ValueError("需要同一句的十次混噪与固定参考")
    z = pred[:, :, 47:128].float()
    mean = z.mean(0)
    variance = (z - mean).square().sum(1).mean()
    bias = (mean - target[:, 47:128].float()).square().sum(0).mean()
    return variance, bias
