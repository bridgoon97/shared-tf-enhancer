"""验证 V9TriMic 4-8 kHz 双麦复数加权融合、FF 失效兜底、训练步与 ONNX 审计。"""
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest
import torch
from .augment import BlockageAugmentConfig, TriMicBlockageAugment
from .losses import HarmonicHybridLoss, MappingSpectralLoss, tri_mic_stage1_loss_config
from .model import Config, SharedTFEnhancerV9TriMic
from .training import train_step


class MappingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_dual_complex_head_recovers_high_band_from_fb_when_ff_zero(self):
        """当 FF 完全置零时，dual_complex 高频头可经复数增益从 FB 通道精确提取并旋转相位。"""
        m = SharedTFEnhancerV9TriMic().eval()
        with torch.no_grad():
            m.low_head.out.weight.zero_()
            m.low_head.out.bias.copy_(torch.tensor([0.4, -0.2]))
            m.high_head.weight.zero_()
            # M_ff = 0 + 0j, M_fb = 0 + 1j（将 FB 逆时针旋转 90 度：j*(a+jb) = -b + ja）
            m.high_head.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 1.0]))
        x = torch.randn(1, 3, 2, 256, 3)
        x[:, 0].zero_()  # FF 完全失效
        y, _, aux = m(x, return_aux=True)
        torch.testing.assert_close(y[:, 0, :128], torch.full((1, 128, 3), 0.4))
        torch.testing.assert_close(y[:, 1, :128], torch.full((1, 128, 3), -0.2))
        expected_high_r = -x[:, 1, 1, 128:]
        expected_high_i = x[:, 1, 0, 128:]
        torch.testing.assert_close(y[:, 0, 128:], expected_high_r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y[:, 1, 128:], expected_high_i, atol=1e-5, rtol=1e-5)
        self.assertEqual(set(aux), {"low_spectrum", "high_gain"})
        stats = m.output_stats(aux)
        self.assertIn("高频FF复增益模mean", stats)
        self.assertIn("高频FB复增益模mean", stats)

    def test_dual_complex_head_prevents_antiphase_cancellation(self):
        """当 FB 与 FF 反相（相位差 pi）时，复数权重 M_ff=0.5, M_fb=-0.5 实现同相叠加而非抵消。"""
        m = SharedTFEnhancerV9TriMic().eval()
        with torch.no_grad():
            m.high_head.weight.zero_()
            m.high_head.bias.copy_(torch.tensor([0.5, 0.0, -0.5, 0.0]))
        x = torch.randn(1, 3, 2, 256, 4)
        x[:, 1, :, 128:] = -x[:, 0, :, 128:]  # FB 在 4-8k 与 FF 完全反相
        y, _ = m(x)
        torch.testing.assert_close(y[:, :, 128:], x[:, 0, :, 128:], atol=1e-5, rtol=1e-5)

    def test_single_real_ablation_mode_keeps_reference_multiplication(self):
        cfg = replace(Config(), high_fusion_mode="single_real")
        m = SharedTFEnhancerV9TriMic(cfg).eval()
        with torch.no_grad():
            m.high_head.weight.zero_()
            m.high_head.bias.fill_(-0.25)
        x = torch.randn(1, 3, 2, 256, 3)
        y, _ = m(x)
        torch.testing.assert_close(y[:, :, 128:], -0.25 * x[:, 0, :, 128:])

    def test_training_step_with_trimic_loss_and_blockage_augment(self):
        model = SharedTFEnhancerV9TriMic()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = HarmonicHybridLoss(tri_mic_stage1_loss_config())
        augmentor = TriMicBlockageAugment(BlockageAugmentConfig(blockage_prob=0.5))
        before_low = model.low_head.out.weight.detach().clone()
        before_high = model.high_head.weight.detach().clone()
        before_glb = model.global_mixers["3"].mlp[0].weight.detach().clone()
        gen = torch.Generator().manual_seed(7)
        stats = train_step(
            model,
            optimizer,
            criterion,
            torch.randn(2, 3, 2, 256, 12),
            torch.randn(2, 2, 256, 12),
            augmentor=augmentor,
            generator=gen,
        )
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        self.assertIn("STFT自一致性", stats)
        self.assertIn("CMVN_Mel", stats)
        self.assertIn("FF门控均值", stats)
        self.assertGreater((model.low_head.out.weight.detach() - before_low).abs().max().item(), 0)
        self.assertGreater((model.high_head.weight.detach() - before_high).abs().max().item(), 0)
        self.assertGreater((model.global_mixers["3"].mlp[0].weight.detach() - before_glb).abs().max().item(), 0)

    def test_training_step_rejects_bn_padding(self):
        model = SharedTFEnhancerV9TriMic()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with self.assertRaisesRegex(ValueError, "padding"):
            train_step(
                model,
                optimizer,
                MappingSpectralLoss(),
                torch.randn(2, 3, 2, 256, 8),
                torch.randn(2, 2, 256, 8),
                [4, 8],
            )

    def test_delivered_graph_and_resource_report(self):
        import onnx
        from .resource_audit import audit

        folder = Path(__file__).with_name("artifacts")
        path = folder / "stage2_v9_trimic_frame.onnx"
        graph = onnx.load(path).graph
        operators = [n.op_type for n in graph.node]
        self.assertFalse(
            set(operators) & {"Loop", "Scan", "Clip", "BatchNormalization", "LayerNormalization", "GRU", "LSTM"}
        )
        # 零新增门控：仍只有 4 个块的 8 Sigmoid + 4 Tanh
        self.assertEqual(operators.count("Sigmoid"), 8)
        self.assertEqual(operators.count("Tanh"), 4)
        r = audit(path, Config())
        self.assertTrue(r["规划内存预算通过"])
        self.assertTrue(r["计算预算通过"])
        self.assertLessEqual(r["规划总内存字节"], 2_000_000)
        self.assertLessEqual(r["FLOPs每秒音频"], 6_000_000_000)
        self.assertEqual(r["状态持久缓冲字节"], 81_920)
        recorded = json.loads((folder / "资源预算.json").read_text(encoding="utf-8"))
        self.assertEqual(r["规划总内存字节"], recorded["规划总内存字节"])


if __name__ == "__main__":
    unittest.main()
