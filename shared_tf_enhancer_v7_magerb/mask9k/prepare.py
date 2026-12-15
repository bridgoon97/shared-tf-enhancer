"""由用户提供的原始 checkpoint 和两份训练抽样生成五组独立起点。"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from .lps import fit, audit, check_ranges
from .model import ARMS, warm_start, CONFIG, SharedTFEnhancerV7MagERB, load_config


@torch.no_grad()
def prepare(checkpoint, fit_file, audit_file, out, *, ref_q=.90, clip_q=.999):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if Path(fit_file).samefile(audit_file):
        raise ValueError("校准集与复核集必须分开")
    samples, holdout = [torch.load(p, map_location="cpu", weights_only=True)
                        for p in (fit_file, audit_file)]
    if torch.equal(samples, holdout):
        raise ValueError("两份抽样相同")
    cal = fit(samples, ref_q=ref_q, clip_q=clip_q)
    stats = audit(holdout, cal)
    check_ranges(stats)
    src = torch.load(checkpoint, map_location="cpu", weights_only=True)
    base = SharedTFEnhancerV7MagERB(load_config(CONFIG)).eval()
    base.load_state_dict(src["model"], strict=True)
    x = torch.randn(1, 2, 2, 256, 31)
    x[..., :3] = 0
    expected, h = base(x)
    report = dict(calibration=asdict(cal), audit=stats, ref_q=ref_q, clip_q=clip_q,
                  sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for p in (checkpoint, fit_file, audit_file)], arms={})
    models = {}
    for arm in ARMS:
        model = warm_start(src, arm, cal if arm == "T4p" else None).eval()
        y, state = model(x)
        shared = state[:, :model.base_size].reshape_as(h)
        for a, b in ((y, expected), (shared, h)):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
        report["arms"][arm] = dict(output_error=(y - expected).abs().max().item(),
                                   state_error=(shared - h).abs().max().item())
        models[arm] = model.checkpoint()
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    for arm, data in models.items():
        torch.save(data, folder / f"{arm}.pt")
    (folder / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "fit_file", "audit_file", "out"):
        parser.add_argument(key)
    parser.add_argument("--ref-q", type=float, default=.90)
    parser.add_argument("--clip-q", type=float, default=.999)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
