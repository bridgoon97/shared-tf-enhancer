"""验证 V8ConvGlobal 实际输出路径、零预测梯度、padding 隔离与导出图审计。"""
import json
from pathlib import Path
import unittest
import torch
from .losses import MappingSpectralLoss
from .model import Config, SharedTFEnhancerV8ConvGlobal
from .training import train_step


class MappingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_zero_reference_can_have_low_output(self):
        m = SharedTFEnhancerV8ConvGlobal().eval()
        with torch.no_grad():
            m.low_head.out.weight.zero_()
            m.low_head.out.bias.copy_(torch.tensor([0.4, -0.2]))
            m.high_head.weight.zero_()
            m.high_head.bias.fill_(0.3)
        x = torch.randn(1, 2, 2, 256, 3)
        x[:, 0].zero_()
        y, _, aux = m(x, return_aux=True)
        torch.testing.assert_close(y[:, 0, :128], torch.full((1, 128, 3), 0.4))
        torch.testing.assert_close(y[:, 1, :128], torch.full((1, 128, 3), -0.2))
        self.assertEqual(y[:, :, 128:].count_nonzero().item(), 0)
        self.assertEqual(set(aux), {"low_spectrum", "high_gain"})

    def test_high_output_keeps_reference_multiplication(self):
        m = SharedTFEnhancerV8ConvGlobal().eval()
        with torch.no_grad():
            m.high_head.weight.zero_()
            m.high_head.bias.fill_(-0.25)
        x = torch.randn(1, 2, 2, 256, 3)
        y, _ = m(x)
        torch.testing.assert_close(y[:, :, 128:], -0.25 * x[:, 0, :, 128:])
        self.assertTrue(torch.equal(m.low_head.out.bias, torch.zeros(2)))

    def test_training_step_updates_all_new_modules(self):
        model = SharedTFEnhancerV8ConvGlobal()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before_low = model.low_head.out.weight.detach().clone()
        before_glb = model.global_mixers["3"].mlp[0].weight.detach().clone()
        stats = train_step(
            model,
            optimizer,
            MappingSpectralLoss(),
            torch.randn(2, 2, 2, 256, 8),
            torch.randn(2, 2, 256, 8),
        )
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
        self.assertGreater((model.low_head.out.weight.detach() - before_low).abs().max().item(), 0)
        self.assertGreater((model.global_mixers["3"].mlp[0].weight.detach() - before_glb).abs().max().item(), 0)

    def test_training_step_rejects_bn_padding(self):
        model = SharedTFEnhancerV8ConvGlobal()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with self.assertRaisesRegex(ValueError, "padding"):
            train_step(
                model,
                optimizer,
                MappingSpectralLoss(),
                torch.randn(2, 2, 2, 256, 8),
                torch.randn(2, 2, 256, 8),
                [4, 8],
            )

    def test_delivered_graph_and_resource_report(self):
        import onnx
        from .resource_audit import audit

        folder = Path(__file__).with_name("artifacts")
        path = folder / "stage2_v8_convglobal_frame.onnx"
        graph = onnx.load(path).graph
        operators = [n.op_type for n in graph.node]
        self.assertFalse(
            set(operators) & {"Loop", "Scan", "Clip", "BatchNormalization", "LayerNormalization", "GRU", "LSTM"}
        )
        # 严守零新增门控：仍只有 4 个块的 8 Sigmoid + 4 Tanh
        self.assertEqual(operators.count("Sigmoid"), 8)
        self.assertEqual(operators.count("Tanh"), 4)
        r = audit(path, Config())
        self.assertTrue(r["规划内存预算通过"])
        self.assertTrue(r["计算预算通过"])
        self.assertGreaterEqual(r["规划总内存字节"], 1_500_000)
        self.assertLessEqual(r["规划总内存字节"], 2_000_000)
        recorded = json.loads((folder / "资源预算.json").read_text(encoding="utf-8"))
        self.assertEqual(r["规划总内存字节"], recorded["规划总内存字节"])


if __name__ == "__main__":
    unittest.main()
