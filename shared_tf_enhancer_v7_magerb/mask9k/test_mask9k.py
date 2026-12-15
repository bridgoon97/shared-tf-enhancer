"""合成输入测试。覆盖真实输出、刻意破坏、非零历史、参数更新与单帧导出。"""
from dataclasses import asdict
import math
from pathlib import Path
import tempfile
import unittest

import torch

from ..model import SharedTFEnhancerV7MagERB, load_config, split_spec_to_inputs
from . import (ARMS, Mask9k, Calibration, append_lps, audit, fit, sample_training,
               warm_start, parameter_groups, restore)
from .model import CONFIG
from .prepare import prepare
from .lps import select, check_ranges
from .diagnostics import listen_views, vpu_probes, noise_sensitivity


class MaskTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(27)
        self.base = SharedTFEnhancerV7MagERB(load_config(CONFIG)).eval()
        self.src = dict(architecture="V7MagERB", config=asdict(self.base.config),
                        model=self.base.state_dict())
        self.x = torch.randn(2, 2, 2, 256, 9)
        self.cal = Calibration((1, .5), (.7, .1), (2., .4))

    def make(self, arm):
        return warm_start(self.src, arm, self.cal if arm == "T4p" else None)

    def test_power_scale_clip_and_silence(self):
        x = torch.zeros(1, 4, 128, 3)
        x[0, :, 0, 0] = torch.tensor([.3, .4, 0., 1.])
        x[..., 2] = 1000
        y = append_lps(x.half(), self.cal)
        self.assertTrue(torch.equal(y[:, :4], x.half()))
        self.assertAlmostEqual(float(y[0, 4, 0, 0]), .7*math.log(1.25), places=3)
        self.assertAlmostEqual(float(y[0, 5, 0, 0]), .1*math.log(3), places=3)
        self.assertEqual(y[..., 1].abs().max(), 0)
        torch.testing.assert_close(y[0, 4:, 1, 2], torch.tensor([2., .4]).half())

    def test_channel_ranges_and_bad_scale(self):
        self.x[:, 1] *= .002
        s = sample_training([self.x])
        c = fit(s)
        check_ranges(audit(s, c))
        self.assertGreater(c.clip[0], 100*c.clip[1])
        bad = Calibration(c.power_ref, (c.scale[0], 100*c.scale[1]), c.clip)
        with self.assertRaises(ValueError):
            check_ranges(audit(s, bad))
        for invalid in (torch.zeros_like(s), s * float("nan")):
            with self.assertRaises(ValueError):
                fit(invalid)

    @torch.no_grad()
    def test_warm_start_and_resume(self):
        y, h = self.base(self.x)
        for arm in ARMS:
            with self.subTest(arm=arm):
                m = self.make(arm).eval()
                z, state = m(self.x)
                torch.testing.assert_close(z, y)
                torch.testing.assert_close(state[:, :m.base_size], h.flatten(1))
                s = restore(m.checkpoint()).eval()
                torch.testing.assert_close(s(self.x), (z, state))
                self.assertEqual(s.calibration, m.calibration)

    def test_reject_wrong_checkpoint(self):
        wrong = dict(self.src, config=dict(self.src["config"], high_output_mode="mag_map"))
        with self.assertRaises(ValueError):
            warm_start(wrong, "T0")
        with self.assertRaises(ValueError):
            warm_start(self.src, "T4p")
        weights = dict(self.src["model"])
        del weights["blocks.D.proj.bias"]
        with self.assertRaises(RuntimeError):
            warm_start(dict(self.src, model=weights), "T1")
        with self.assertRaises(ValueError):
            self.make("T2")(self.x, self.make("T0").initial_state(2))

    @torch.no_grad()
    def test_nonzero_history_stream_causality(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                m = Mask9k(arm, self.cal if arm == "T4p" else None).eval()
                if arm == "GTG1":
                    m.gtg.expand.weight.normal_(std=.1)
                r = m(self.x)
                a, h = m(self.x[..., :4])
                b, h = m(self.x[..., 4:], h)
                torch.testing.assert_close(torch.cat((a, b), -1), r[0], atol=2e-6, rtol=1e-4)
                torch.testing.assert_close(h, r[1], atol=2e-6, rtol=1e-4)
                low, mag, phase = split_spec_to_inputs(self.x, (0,), 0)
                torch.testing.assert_close(m(low, high_mag=mag, high_ref_phase=phase), r)
                if m.extra_size:
                    h2 = h.clone()
                    h2[:, m.base_size:] += 1
                    diff = (m(self.x, h)[0] - m(self.x, h2)[0])[:, :, 47:128]
                    self.assertGreater(diff.abs().max().item(), 1e-7)

    def test_update_new_weights(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                m = self.make(arm).train()
                groups = parameter_groups(m, 1e-4)
                self.assertEqual(len(groups), 1 + int(arm == "GTG1"))
                self.assertEqual(sum(len(g["params"]) for g in groups), len(list(m.parameters())))
                opt = torch.optim.AdamW(groups)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    y = m(self.x)[0][:, :, 47:128]
                    (y - 1).square().mean().backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 5., error_if_nonfinite=True)
                    opt.step()
                if arm == "T4p":
                    new = m.low_encoder.weight[:, 4:]
                elif arm == "T1":
                    new = m.low_encoder.weight[..., :2]
                elif arm == "T2":
                    new = m.low_head.weight[..., :2]
                elif arm == "GTG1":
                    new = m.gtg.gru.weight_hh_l0.grad
                else:
                    new = m.low_head.weight.grad
                self.assertGreater(new.abs().max().item(), 0)

    @torch.no_grad()
    def test_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            torch.save(self.src, p/"src")
            for n in ("a", "b"):
                torch.save(torch.randn(2, 2, 40000), p/n)
            with self.assertRaises(ValueError):
                prepare(p/"src", p/"a", p/"a", p/"bad")
            report = prepare(p/"src", p/"a", p/"b", p/"init")
            for arm in ARMS:
                m = restore(torch.load(p/"init"/f"{arm}.pt", weights_only=True))
                self.assertEqual(m.arm, arm)
                self.assertLess(report["arms"][arm]["output_error"], 1e-6)

    def test_diagnostics(self):
        probes = [p for _, p in vpu_probes(self.x)]
        for probe in probes:
            torch.testing.assert_close(probe[:, 0], self.x[:, 0])
        torch.testing.assert_close(probes[2][:, 1, :, :, 1:], self.x[:, 1, :, :, :-1])
        self.assertEqual(probes[3][:, 1, :, :, -1].abs().max(), 0)
        self.assertEqual(probes[1][:, 1, :, :48].abs().max(), 0)
        y = torch.ones(10, 2, 256, 2)
        _, low, mixed = listen_views(y, y * 3)
        self.assertTrue((low[:, :, 128:] == 0).all())
        self.assertTrue((mixed[:, :, 128:] == 3).all())
        self.assertTrue((mixed[:, :, :128] == 1).all())
        y[:5, 0] = -1
        variance, bias = noise_sensitivity(y, torch.zeros_like(y[0]))
        self.assertEqual((variance.item(), bias.item()), (1., 1.))

    @torch.no_grad()
    def test_export_31_frames(self):
        from .export import export
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ARMS:
                with self.subTest(arm=arm):
                    m = Mask9k(arm, self.cal if arm == "T4p" else None).eval()
                    if arm == "GTG1":
                        m.gtg.expand.weight.normal_(std=.1)
                    r = export(m, tmp)
                    self.assertEqual(r["frames"], 31)
                    self.assertLess(r["output_error"], 1e-5)

    def test_common_finetune(self):
        from .finetune import run
        from ..losses import MappingSpectralLoss
        batch = dict(inputs=self.x, target=torch.randn(2, 2, 256, 9))
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ARMS:
                m = self.make(arm)
                rates = []
                run(m, MappingSpectralLoss(), [batch]*2, tmp, steps=2, interval=1,
                    log=lambda step, lr, stats: rates.append(lr))
                self.assertAlmostEqual(rates[1][0], rates[0][0]*.1)
                if arm == "GTG1":
                    self.assertAlmostEqual(rates[1][1], rates[1][0]*3)
                data = torch.load(Path(tmp)/arm/"2.pt", weights_only=True)
                self.assertEqual(data["step"], 2)
                trained = restore(data).eval()
                y, _ = trained(self.x)
                self.assertGreater((y - self.base(self.x)[0]).abs().max().item(), 0)
                self.assertTrue(torch.isfinite(y).all())

    def test_select_independent(self):
        a, b = torch.randn(2, 2, 2, 50000).unbind(0)
        with self.assertRaises(ValueError):
            select(a, a)
        choice, history = select(a, b)
        self.assertEqual(choice, dict(ref_q=.9, clip_q=.999))
        self.assertEqual(len(history), 1)
        with self.assertRaises(ValueError):
            select(a, 1e3 * b)
