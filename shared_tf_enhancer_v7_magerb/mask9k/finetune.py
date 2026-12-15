"""对接内网原训练管线。各组独立进程，同一混噪计划和原损失。"""
import math
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from ..training import train_step
from .model import parameter_groups


def run(model, criterion, batches, out, *, lr=1e-4, steps=9000, interval=3000, log=None):
    """每批是含 inputs、target 的字典。调用前把模型、损失和张量放到同一设备。

    多卡时传入已封装的 DDP 和每个进程的独立分片。目录必须为本组新目录。
    本函数不重启迭代器，不接管数据集，也不从中间步续跑。
    """
    if steps < 1 or interval < 1 or steps % interval or not (0 < lr < math.inf):
        raise ValueError("训练步数必须是保存间隔的正整数倍，学习率须为有限正数")
    ddp = isinstance(model, DistributedDataParallel)
    raw = model.module if ddp else model
    writer = not ddp or torch.distributed.get_rank() == 0
    folder = Path(out) / raw.arm
    if writer:
        folder.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(parameter_groups(raw, lr), weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: .55 + .45 * math.cos(math.pi * min(1., i / max(steps - 1, 1))))
    stream = iter(batches)
    for step in range(1, steps + 1):
        try:
            batch = next(stream)
        except StopIteration as exc:
            raise RuntimeError(f"训练数据不足，只完成 {step-1} 次更新") from exc
        if set(batch) - {"inputs", "target", "lengths", "normalization_scale"}:
            raise ValueError("每批只接收整谱、目标、可选的有效长度与归一化尺度")
        rates = schedule.get_last_lr()
        metrics = train_step(model, optimizer, criterion, **batch)
        schedule.step()
        if writer and log is not None:
            log(step, rates, metrics)
        if writer and step % interval == 0:
            snapshot = raw.checkpoint()
            snapshot.update(step=step, optimizer=optimizer.state_dict(), schedule=schedule.state_dict())
            torch.save(snapshot, folder / f"{step}.pt")
