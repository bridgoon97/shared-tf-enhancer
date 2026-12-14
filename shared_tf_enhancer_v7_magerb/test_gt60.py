"""独立数值参考、分频边界和 4k Map 更新测试。"""
import math
from pathlib import Path
import unittest

import torch

from .gt60 import GT60Loss, local_q, mid_distance, ramp, s1b_config
from .losses import HarmonicHybridLoss
from .model import SharedTFEnhancerV7MagERB, load_config


def evaluate(mode, pred, target, step=15000, **kwargs):
    x = pred.detach().clone().requires_grad_(True)
    if mode == "A":
        total, _ = HarmonicHybridLoss(s1b_config())(x, target, **kwargs)
    else:
        total, _ = GT60Loss(mode)(x, target, step=step, **kwargs)
    grad, = torch.autograd.grad(total, x)
    return total.detach(), grad


class GT60Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.t = torch.randn(2, 2, 256, 15)
        self.y = torch.randn_like(self.t)
        self.q = dict(speech=self.t * 0.1, noise=self.y)

    def test_schedule_and_invalid_inputs(self):
        self.assertEqual([ramp(k) for k in (0, 5000, 10000, 15000, 60000)], [0, 0, .5, 1, 1])
        with self.assertRaises(ValueError):
            GT60Loss("HQ")
        with self.assertRaises(ValueError):
            GT60Loss("Q60")(self.y, self.t, step=1)
        with self.assertRaises(ValueError):
            GT60Loss("H60")(self.y, self.t, step=5001, **self.q)

    def test_s1b_and_isolation(self):
        base, g = evaluate("A", self.y, self.t)
        for mode, band, kw in (("H60", slice(128, 256), {}), ("Q60", slice(48, 128), self.q)):
            v0, g0 = evaluate(mode, self.y, self.t, step=5000, **kw)
            torch.testing.assert_close(v0, base, atol=0, rtol=0)
            torch.testing.assert_close(g0, g, atol=0, rtol=0)
            _, g1 = evaluate(mode, self.y, self.t, **kw)
            changed = (g1 - g).abs().sum((0, 1, 3))
            wanted = torch.zeros(256, dtype=torch.bool)
            wanted[band] = True
            self.assertTrue(torch.equal(changed > 0, wanted))

    def test_q_local_power(self):
        s = torch.zeros_like(self.t)
        n = torch.zeros_like(s)
        n[:, 0] = 1
        s[:, 0, :, 0] = 2
        active = torch.ones_like(s[:, 0], dtype=torch.bool)
        active[:, 49] = False
        q, _ = local_q(s, n, active, 1)
        for i in range(4):
            snr = 10 * math.log10(4 / (i+1))
            self.assertAlmostEqual(q[0, 0, i].item(), .1 + .9 / (1 + math.exp((3-snr)/4)), places=6)
        self.assertAlmostEqual(q[0, 0, 4].item(), .1, places=6)
        self.assertTrue((q[:, 1] == 1).all())
        self.assertTrue((local_q(s*0, n*0, active, 1)[0] == 1).all())

    def test_q_analytic(self):
        u = torch.tensor([[3., 0.]])
        v = torch.tensor([[0., 4.]])
        for q in (0., .4, 1.):
            out = mid_distance(u, v, q, .002)
            self.assertAlmostEqual(out.item(), math.sqrt(1 + 24*q + .002**2)-.002, places=6)
            aligned = mid_distance(u, torch.tensor([[4., 0.]]), q, .002)
            self.assertAlmostEqual(aligned.item(), math.sqrt(1+.002**2)-.002, places=6)

    def test_q_actual_signal(self):
        t = torch.zeros_like(self.t)
        t[:, 0, 48:128] = 1
        y = t.roll(1, 1)
        low = evaluate("Q60", y, t, speech=.1*t, noise=t)[0]
        high = evaluate("Q60", y, t, speech=10*t, noise=t)[0]
        self.assertLess(low.item(), high.item() - .01)
        self.assertLess(high.item(), evaluate("A", y, t)[0].item())

    def test_h_known_silent_and_valley(self):
        # 高频首点是谷底，同帧另一点为峰。噪声点沿时间恒定，差分为零。
        for silent, asym in ((False, 2.5), (True, 2.2)):
            t = torch.zeros(1, 2, 256, 8, dtype=torch.double)
            if not silent:
                t[:, 0, 129] = 1
            y = t.clone()
            y[:, 0, 128] = .5
            kwargs = dict(normalization_scale=[1.])
            base, g = evaluate("A", y, t, **kwargs)
            h, gh = evaluate("H60", y, t, **kwargs)
            dist = lambda z: math.hypot(z, .002)-.002
            mag = (.25+.001)**.15 - .001**.15
            lin = math.sqrt(.25+1e-8)-1e-4
            expected = .7*(asym-1)*dist(mag)/307.5 + .05*asym*dist(lin)/128
            if silent:
                expected += .12*8/31*(dist(lin)+.5*lin**2/(1+lin))
            self.assertAlmostEqual((h-base).item(), expected, places=10)
            self.assertGreater((gh-g)[0, 0, 128, 0].item(), 0)

    def test_h_time_and_local_threshold(self):
        # 两种时序的点误差相同，连续突跳应比单次切换多罚六次。
        t = torch.zeros(1, 2, 256, 8, dtype=torch.double)
        t[:, 0, 130] = 1
        def delta(values):
            y = t.clone()
            y[:, 0, 129] = torch.tensor(values)
            return (evaluate("H60", y, t, normalization_scale=[1.])[0]
                    - evaluate("A", y, t, normalization_scale=[1.])[0]).item()
        m = 1.001**.15 - .001**.15
        self.assertAlmostEqual(delta([1, 0]*4) - delta([1]*4+[0]*4),
                               .1 * 6 * (math.hypot(m,.002)-.002)/(128*7), places=10)

    def test_padding_and_zero(self):
        for mode in ("Q60", "H60"):
            for factor in (0., 1e-10, 1.):
                y, t = self.y*factor, self.t*factor
                kw = self.q if mode == "Q60" else {}
                v, g = evaluate(mode, y, t, lengths=[6, 15], **kw)
                self.assertTrue(torch.isfinite(g).all() and torch.isfinite(v))
                self.assertTrue((g[0, :, :, 6:] == 0).all())
                y[0, :, :, 6:] = 300
                t[0, :, :, 6:] = 400
                v2, g2 = evaluate(mode, y, t, lengths=[6, 15], **kw)
                torch.testing.assert_close(v, v2)
                torch.testing.assert_close(g, g2)

    def test_actual_map_update(self):
        cfg = load_config(Path(__file__).with_name("config_v7xl_4k_map.yaml"))
        x = torch.stack((self.y + self.t, self.y), dim=1)
        for mode in ("Q60", "H60"):
            m = SharedTFEnhancerV7MagERB(cfg).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            head = m.low_head if mode == "Q60" else m.high_head
            before = head.weight.detach().clone()
            y, _ = m(x)
            kw = dict(speech=self.t, noise=self.y) if mode == "Q60" else {}
            loss, _ = GT60Loss(mode)(y, self.t, step=15000, **kw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            self.assertFalse(torch.equal(before, head.weight))


if __name__ == "__main__":
    unittest.main()
