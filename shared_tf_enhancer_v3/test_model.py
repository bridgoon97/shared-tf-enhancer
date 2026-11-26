"""CPU 数值与语义测试；不代表训练质量或 NPU 验收。"""
from dataclasses import replace
from pathlib import Path
import unittest

import torch

from shared_tf_enhancer_v3.model import ModelConfig, SharedTFEnhancer, load_config, CausalConv2d
from shared_tf_enhancer_v3.erb import ERBTransform
from shared_tf_enhancer_v3.fold_bn import fold_batch_norm


class ModelTests(unittest.TestCase):
    def test_training_step_and_folded_streaming(self):
        cfg = ModelConfig(dim=16, hidden_dim=16, freq_rank=16)
        model = SharedTFEnhancer(cfg).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(2, 3, 2, 256, 6)
        target = torch.randn(2, 2, 256, 6)
        before = model.encoder.weight.detach().clone()
        for _ in range(3):
            optimizer.zero_grad()
            y, _ = model(x)
            (y-target).square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
            optimizer.step()
        self.assertGreater((model.encoder.weight-before).abs().max().item(), 0)
        with self.assertRaises(ValueError):
            fold_batch_norm(model)
        model.eval()
        folded = fold_batch_norm(model)
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in folded.modules()))
        self.assertEqual(len(folded.blocks), 2)
        with torch.no_grad():
            expected, state = model(x)
            actual, folded_state = folded(x)
            torch.testing.assert_close(expected, actual, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(state, folded_state, atol=3e-6, rtol=3e-5)
            a, s = folded(x[..., :2])
            b, s = folded(x[..., 2:], s)
            torch.testing.assert_close(actual, torch.cat((a,b), -1), atol=3e-6, rtol=3e-5)

    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.cfg = ModelConfig(input_freqs=17, num_freqs=17, erb_enabled=False,
                               dim=8, hidden_dim=12, freq_rank=4, temporal_backend="basic")

    def test_streaming_all_modes(self):
        # 不同分块方式必须输出相同增强谱和最终状态，包括非零初始状态。
        for mics in (2, 3):
            for cell in ("gru", "lstm"):
                for backend in ("basic", "native"):
                    for pattern in ("A", "AAAA", "ABAB", "ABCD"):
                        with self.subTest(mics=mics, cell=cell, backend=backend, pattern=pattern):
                            cfg = replace(self.cfg, num_mics=mics, temporal_cell=cell,
                                          temporal_backend=backend, pattern=pattern)
                            net = SharedTFEnhancer(cfg).eval()
                            x = torch.randn(2, mics, 2, 17, 7)
                            initial = {k: torch.randn_like(v) for k, v in net.initial_state(2).items()}
                            original = {k: v.clone() for k, v in initial.items()}
                            with torch.no_grad():
                                full, state = net(x, initial)
                                first, s = net(x[..., :2], initial)
                                middle, s = net(x[..., 2:5], s)
                                last, s = net(x[..., 5:], s)
                                torch.testing.assert_close(full, torch.cat([first, middle, last], -1), atol=2e-6, rtol=2e-5)
                                torch.testing.assert_close(state, s, atol=2e-6, rtol=2e-5)
                                torch.testing.assert_close(initial, original, atol=0, rtol=0)
                                parts, s = [], initial
                                for index in range(x.shape[-1]):
                                    y, s = net.forward_frame(x[..., index], s)
                                    parts.append(y)
                                torch.testing.assert_close(full, torch.stack(parts, -1), atol=2e-6, rtol=2e-5)

    def test_native_basic_outputs_and_gradients(self):
        for cell in ("gru", "lstm"):
            basic = SharedTFEnhancer(replace(self.cfg, temporal_cell=cell)).double().eval()
            native = SharedTFEnhancer(replace(self.cfg, temporal_cell=cell, temporal_backend="native")).double().eval()
            native.load_state_dict(basic.state_dict())
            x = torch.randn(2, 3, 2, 17, 4, dtype=torch.double, requires_grad=True)
            xx = x.detach().clone().requires_grad_()
            state = {k: torch.randn_like(v) for k, v in basic.initial_state(2).items()}
            y, s = basic(x, state)
            yy, ss = native(xx, state)
            torch.testing.assert_close(y, yy, atol=1e-10, rtol=1e-9)
            torch.testing.assert_close(s, ss, atol=1e-10, rtol=1e-9)
            (y.square().mean() + sum(v.square().mean() for v in s.values())).backward()
            (yy.square().mean() + sum(v.square().mean() for v in ss.values())).backward()
            torch.testing.assert_close(x.grad, xx.grad, atol=1e-10, rtol=1e-8)
            for p, q in zip(basic.parameters(), native.parameters()):
                self.assertTrue(torch.isfinite(p.grad).all())
                torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8)

    def test_sharing_matches_copied_blocks_and_accumulates_gradient(self):
        tied = SharedTFEnhancer(replace(self.cfg, pattern="AAAA")).double().eval()
        untied = SharedTFEnhancer(replace(self.cfg, pattern="ABCD")).double().eval()
        untied.encoder.load_state_dict(tied.encoder.state_dict())
        untied.decoder.load_state_dict(tied.decoder.state_dict())
        for block in untied.blocks.values():
            block.load_state_dict(tied.blocks["A"].state_dict())
        x = torch.randn(1, 3, 2, 17, 4, dtype=torch.double)
        state = {k: torch.randn_like(v) for k, v in tied.initial_state(1).items()}
        y, s = tied(x, state)
        yy, ss = untied(x, state)
        torch.testing.assert_close(y, yy)
        torch.testing.assert_close(s, ss)
        y.square().mean().backward()
        yy.square().mean().backward()
        for name, param in tied.blocks["A"].named_parameters():
            total = sum(dict(block.named_parameters())[name].grad for block in untied.blocks.values())
            torch.testing.assert_close(param.grad, total, atol=1e-10, rtol=1e-8)
        single = SharedTFEnhancer(replace(self.cfg, pattern="A")).eval()
        self.assertEqual(sum(p.numel() for p in tied.parameters()), sum(p.numel() for p in single.parameters()))
        self.assertEqual(set(k.split(".")[1] for k in tied.state_dict() if k.startswith("blocks.")), {"A"})

    def test_future_cannot_change_past(self):
        for cell in ("gru", "lstm"):
            net = SharedTFEnhancer(replace(self.cfg, temporal_cell=cell)).eval()
            x = torch.randn(1, 3, 2, 17, 6)
            changed = x.clone()
            changed[..., 3:] = 10 * torch.randn_like(changed[..., 3:])
            y, _ = net(x)
            yy, _ = net(changed)
            torch.testing.assert_close(y[..., :3], yy[..., :3], atol=0, rtol=0)
            self.assertGreater((y[..., 3:] - yy[..., 3:]).abs().max().item(), 1e-4)

    def test_state_is_used_and_independent_per_depth(self):
        net = SharedTFEnhancer(replace(self.cfg, pattern="AAAA")).eval()
        x = torch.randn(1, 3, 2, 17, 2)
        state = net.initial_state(1)
        y, _ = net(x, state)
        for depth in range(4):
            changed = {k: v.clone() for k, v in state.items()}
            changed["recurrent"][depth] = torch.randn_like(changed["recurrent"][depth])
            yy, _ = net(x, changed)
            self.assertGreater((yy - y).abs().max().item(), 1e-5)

    def test_preset_parameter_counts_and_forward(self):
        path = Path(__file__).with_name("config.yaml")
        for name in ("balanced",):
            for mics in (2, 3):
                cfg = load_config(path, name, "alternating", {"num_mics": mics})
                net = SharedTFEnhancer(cfg).eval()
                with torch.no_grad():
                    y, _ = net(torch.randn(1, mics, 2, cfg.input_freqs, 2))
                self.assertEqual(y.shape, (1, 2, cfg.input_freqs, 2))
                self.assertTrue(torch.isfinite(y).all())
                count = net.parameter_report()["unique_parameters"]
                self.assertGreater(count, 20000)
                self.assertLess(count, 500000)

    def test_optional_paths_and_reference(self):
        cfg = replace(self.cfg, local_kernel=0, output_mode="mapping", reference_mic=1)
        mapping = SharedTFEnhancer(cfg).eval()
        residual = SharedTFEnhancer(replace(cfg, output_mode="residual")).eval()
        residual.load_state_dict(mapping.state_dict())
        x = torch.randn(1, 3, 2, 17, 3)
        a, _ = mapping(x)
        b, _ = residual(x)
        torch.testing.assert_close(b - a, x[:, 1])

    def test_config_precedence_and_invalid_inputs(self):
        path = Path(__file__).with_name("config.yaml")
        cfg = load_config(path, "balanced", "shared", {"pattern": "ABCABC", "num_mics": 2})
        self.assertEqual((cfg.dim, cfg.pattern, cfg.num_mics), (64, "ABCABC", 2))
        for kwargs in ({"num_mics": 4}, {"pattern": ""}, {"local_kernel": 2},
                       {"temporal_cell": "rnn"}, {"reference_mic": 3}):
            with self.assertRaises(ValueError):
                replace(self.cfg, **kwargs)
        with self.assertRaises(TypeError):
            load_config(path, overrides={"hidden_dims": 32})
        with self.assertRaises(ValueError):
            load_config(path, preset="不存在")
        net = SharedTFEnhancer(self.cfg).eval()
        with self.assertRaises(ValueError):
            net(torch.randn(1, 2, 2, 17, 3))
        with self.assertRaises(ValueError):
            net(torch.randn(1, 3, 2, 17, 3), torch.zeros(1))

    def test_erb_low_bins_constants_coverage_and_gradients(self):
        erb = ERBTransform()
        x = torch.randn(2, 3, 2, 256, 5, requires_grad=True)
        z = erb.encode(x)
        y = erb.decode(z)
        self.assertEqual(z.shape, (2, 3, 2, 128, 5))
        torch.testing.assert_close(z[..., :64, :], x[..., :64, :], atol=0, rtol=0)
        torch.testing.assert_close(y[..., :64, :], x[..., :64, :], atol=0, rtol=0)
        ones = torch.ones_like(x)
        torch.testing.assert_close(erb.decode(erb.encode(ones)), ones)
        # 所有高频输入/输出频点都被覆盖；梯度不能在边缘消失。
        y.sum().backward()
        self.assertTrue((x.grad > 0).all())
        self.assertEqual(sum(p.numel() for p in erb.parameters()), 0)
        self.assertEqual(erb.analysis_matrix.shape, (64, 192))

    def test_erb_model_streaming_and_reference_bypass(self):
        for cell in ("gru", "lstm"):
            cfg = ModelConfig(dim=8, hidden_dim=12, freq_rank=4, temporal_cell=cell)
            net = SharedTFEnhancer(cfg).eval()
            x = torch.randn(1, 3, 2, 256, 5)
            y, s = net(x)
            a, state = net(x[..., :2])
            b, state = net(x[..., 2:], state)
            torch.testing.assert_close(y, torch.cat((a, b), -1), atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(s, state, atol=2e-6, rtol=2e-5)
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            with torch.no_grad():
                net.decoder.weight.zero_()
                net.decoder.bias.zero_()
            identity, _ = net(x)
            # 高频残差信号不能先压缩再重建，否则此处会失败。
            torch.testing.assert_close(identity, x[:, cfg.reference_mic], atol=0, rtol=0)

    def test_conv_matches_explicit_causal_reference(self):
        # 独立参考：对完整输入左侧补零，单次标准 conv2d；检出缓存/补零错位。
        for kt in (1, 2, 3, 5):
            conv = CausalConv2d(2, 3, 3, kt).double()
            x = torch.randn(1, 2, 7, 8, dtype=torch.double)
            reference = torch.nn.functional.conv2d(
                torch.nn.functional.pad(x, (kt - 1, 0, 1, 1)), conv.weight, conv.bias)
            cache = x.new_zeros(1, 2, 7, kt - 1)
            parts = []
            for frame in x.split(1, dim=-1):
                y, cache = conv(frame, cache)
                parts.append(y)
            torch.testing.assert_close(torch.cat(parts, -1), reference)
            expected_cache = x[..., -(kt - 1):] if kt > 1 else x[..., :0]
            torch.testing.assert_close(cache, expected_cache)

    def test_encoder_decoder_caches_affect_output(self):
        net = SharedTFEnhancer(self.cfg).eval()
        x = torch.randn(1, 3, 2, 17, 4)
        _, state = net(x[..., :3])
        expected, _ = net(x[..., 3:], state)
        for name in ("encoder", "decoder"):
            corrupted = {k: v.clone() for k, v in state.items()}
            corrupted[name].zero_()
            actual, _ = net(x[..., 3:], corrupted)
            self.assertGreater((actual - expected).abs().max().item(), 1e-5)

    def test_configurable_conv_kernels(self):
        for kf, kt in ((1, 1), (5, 2), (3, 5)):
            cfg = replace(self.cfg, encoder_kernel_freq=kf, encoder_kernel_time=kt,
                          decoder_kernel_freq=kf, decoder_kernel_time=kt)
            net = SharedTFEnhancer(cfg).eval()
            x = torch.randn(1, 3, 2, 17, 5)
            y, s = net(x)
            a, ss = net(x[..., :1])
            b, ss = net(x[..., 1:], ss)
            torch.testing.assert_close(y, torch.cat((a, b), -1), atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(s, ss, atol=2e-6, rtol=2e-5)
        with self.assertRaises(ValueError):
            replace(self.cfg, encoder_kernel_freq=2)
        with self.assertRaises(ValueError):
            replace(self.cfg, decoder_kernel_time=0)


if __name__ == "__main__":
    unittest.main()
