"""V9TriMic 数值、训练、因果、双麦高频复融合与单帧部署机制验证。"""
from dataclasses import replace
import inspect
import unittest
import torch
from .model import Config, FrameExport, SharedTFEnhancerV9TriMic, fold_bn


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_train_backward_and_fold(self):
        m = SharedTFEnhancerV9TriMic().train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randn(2, 3, 2, 256, 5)
        target = torch.randn(2, 2, 256, 5)
        initial_enc = m.encoder.weight.detach().clone()
        initial_glb = m.global_mixers["1"].mlp[0].weight.detach().clone()
        initial_lhf = m.low_head.freq_refine[0].weight.detach().clone()
        initial_high = m.high_head.weight.detach().clone()
        for _ in range(2):
            opt.zero_grad()
            y, _ = m(x)
            (y - target).square().mean().backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            )
            opt.step()
        self.assertGreater((initial_enc - m.encoder.weight).abs().max().item(), 0)
        self.assertGreater((initial_glb - m.global_mixers["1"].mlp[0].weight).abs().max().item(), 0)
        self.assertGreater((initial_lhf - m.low_head.freq_refine[0].weight).abs().max().item(), 0)
        self.assertGreater((initial_high - m.high_head.weight).abs().max().item(), 0)
        m.eval()
        folded = fold_bn(m)
        self.assertFalse(any(isinstance(v, torch.nn.BatchNorm2d) for v in folded.modules()))
        y, s = m(x)
        yy, ss = folded(x)
        torch.testing.assert_close(y, yy, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(s, ss, atol=3e-6, rtol=3e-5)

    def test_streaming_frame_adapter_and_causality(self):
        cases = (
            (3, "dual_complex", "AA", (1,)),
            (3, "dual_complex", "ABAB", (1, 3)),
            (3, "single_real", "AA", (1,)),
            (2, "single_real", "AA", (1,)),
        )
        for mics, mode, pattern, after in cases:
            cfg = replace(
                Config(),
                num_mics=mics,
                high_fusion_mode=mode,
                pattern=pattern,
                global_after_blocks=after,
            )
            m = SharedTFEnhancerV9TriMic(cfg).eval()
            x = torch.randn(1, mics, 2, 256, 7)
            initial = torch.randn_like(m.initial_state())
            y, s = m(x, initial)
            a, ss = m(x[..., :2], initial)
            b, ss = m(x[..., 2:], ss)
            torch.testing.assert_close(y, torch.cat((a, b), -1), atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(s, ss, atol=2e-6, rtol=2e-5)
            deploy = FrameExport(fold_bn(m))
            ss = initial
            parts = []
            for t in range(7):
                y1, ss = deploy(x[..., t : t + 1].reshape(1, 2 * mics, 256, 1), ss)
                parts.append(y1)
            torch.testing.assert_close(y, torch.cat(parts, -1), atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(s, ss, atol=3e-6, rtol=3e-5)
            future = x.clone()
            future[..., 3:] = torch.randn_like(future[..., 3:]) * 10
            yy, _ = m(future, initial)
            torch.testing.assert_close(y[..., :3], yy[..., :3], atol=0, rtol=0)
            spec = torch.cat((torch.randn(1, mics, 2, 1, 7), x), dim=3).permute(0, 1, 3, 4, 2)
            actual, st = m.forward_spec_ri(spec, initial)
            torch.testing.assert_close(y, actual)
            torch.testing.assert_close(s, st)

    def test_frame_and_sequence_gradients(self):
        native = SharedTFEnhancerV9TriMic().double().eval()
        framed = FrameExport(fold_bn(native))
        x = torch.randn(1, 3, 2, 256, 2, dtype=torch.double, requires_grad=True)
        xx = x.detach().clone().requires_grad_()
        y, _ = native(x)
        state = framed.model.initial_state()
        parts = []
        for i in range(2):
            yy, state = framed(xx[..., i : i + 1].reshape(1, 6, 256, 1), state)
            parts.append(yy)
        yy = torch.cat(parts, -1)
        y.square().mean().backward()
        yy.square().mean().backward()
        torch.testing.assert_close(x.grad, xx.grad, atol=1e-10, rtol=1e-8)
        absorbed = (
            ".freq.",
            ".channel.",
            ".time_norm.",
            ".gru.weight_ih_l0",
            ".gru.bias_ih_l0",
            "global_mixers.",
            "low_head.freq_refine.",
            "low_head.local_conv.",
        )
        deployed = dict(framed.model.named_parameters())
        for name, a in native.named_parameters():
            if not any(k in name for k in absorbed):
                torch.testing.assert_close(a.grad, deployed[name].grad, atol=1e-10, rtol=1e-8)
        self.assertFalse(any(".time_norm." in n for n in deployed))

    def test_block_gru_step_equals_cudnn_gru(self):
        m = SharedTFEnhancerV9TriMic().double().eval()
        c = m.config
        block = fold_bn(m).blocks[c.pattern[0]]
        z = torch.randn(1, c.dim, c.num_freqs, 6, dtype=torch.double)
        h = torch.randn(1, c.hidden_dim, c.num_freqs, 1, dtype=torch.double)
        reference, ref_state = block(z, h)
        state = h
        parts = []
        for t in range(z.shape[-1]):
            out, state = block.frame(z[..., t : t + 1], state)
            parts.append(out)
        torch.testing.assert_close(reference, torch.cat(parts, -1), atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(ref_state, state, atol=1e-12, rtol=1e-10)

    def test_global_mixer_cross_frequency_and_zero_state_growth(self):
        m = SharedTFEnhancerV9TriMic().double().eval()
        st = m.initial_state(2)
        self.assertEqual(tuple(st.shape), (2, 128, 160, 1))
        mixer = fold_bn(m).global_mixers["1"]
        z = torch.randn(1, 32, 160, 4, dtype=torch.double)
        z2 = z.clone()
        z2[:, :, :16, 1] += 5.0
        o1, o2 = mixer(z), mixer(z2)
        self.assertGreater((o1[:, :, 80:, 1] - o2[:, :, 80:, 1]).abs().max().item(), 1e-6)
        torch.testing.assert_close(o1[..., 0], o2[..., 0], atol=0, rtol=0)
        torch.testing.assert_close(o1[..., 2:], o2[..., 2:], atol=0, rtol=0)

    def test_erb_encode_single_implementation(self):
        source = inspect.getsource(FrameExport.forward)
        self.assertIn("erb.encode", source)
        self.assertNotIn("analysis_matrix", source)
        m = SharedTFEnhancerV9TriMic().double().eval()
        x = torch.randn(1, 6, 256, 1, dtype=torch.double)
        flat = m.erb.encode(x)
        shaped = m.erb.encode(x.reshape(1, 3, 2, 256, 1))
        torch.testing.assert_close(flat, shaped.reshape(1, 6, m.config.num_freqs, 1), atol=0, rtol=0)

    def test_state_effect_on_output(self):
        m = SharedTFEnhancerV9TriMic().eval()
        x = torch.randn(1, 3, 2, 256, 3)
        y, _ = m(x)
        h_dim = m.config.hidden_dim
        for depth in range(len(m.config.pattern)):
            state = m.initial_state().clone()
            state[:, depth * h_dim : (depth + 1) * h_dim] = torch.randn_like(
                state[:, depth * h_dim : (depth + 1) * h_dim]
            )
            altered, _ = m(x, state)
            self.assertGreater((altered - y).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
