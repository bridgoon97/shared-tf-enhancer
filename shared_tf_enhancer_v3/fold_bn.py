"""将已训练模型中的 Conv-BN 折叠为固定卷积；不做量化。"""
import copy
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fold_batch_norm(model):
    if model.training:
        raise ValueError("请先 model.eval()，使用训练得到的 running statistics")
    result = copy.deepcopy(model)
    for block in result.blocks.values():
        for name in ("local", "freq_mlp", "channel_mlp"):
            seq = getattr(block, name)
            if seq is None:
                continue
            for i in range(len(seq) - 1):
                if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i+1], nn.BatchNorm2d):
                    seq[i] = fuse_conv_bn_eval(seq[i], seq[i+1])
                    seq[i+1] = nn.Identity()
    return result
