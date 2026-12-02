"""验证实际输出路径、零预测梯度与padding隔离。"""
import unittest
import torch
from .model import SharedTFEnhancerV7HybridMap
from .losses import MappingSpectralLoss
from .training import train_step


class MappingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_zero_reference_can_have_low_output(self):
        m = SharedTFEnhancerV7HybridMap().eval()
        # 对输出头作可解释干预。若误改回mask，零参考会让此测试失败。
        with torch.no_grad():
            m.low_head.weight.zero_()
            m.low_head.bias.copy_(torch.tensor([0.4, -0.2]))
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
        m = SharedTFEnhancerV7HybridMap().eval()
        with torch.no_grad():
            m.high_head.weight.zero_()
            m.high_head.bias.fill_(-0.25)
        x = torch.randn(1, 2, 2, 256, 3)
        y, _ = m(x)
        torch.testing.assert_close(y[:, :, 128:], -0.25 * x[:, 0, :, 128:])
        self.assertTrue(torch.equal(m.low_head.bias, torch.zeros(2)))

    def test_loss_zero_identity_and_silence(self):
        loss_fn = MappingSpectralLoss()
        for ref in (torch.randn(2, 2, 256, 4), torch.zeros(2, 2, 256, 4)):
            pred = ref.clone().requires_grad_()
            loss, _ = loss_fn(pred, ref)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
        pred = torch.full((1, 2, 256, 3), 0.2, requires_grad=True)
        loss, _ = loss_fn(pred, torch.zeros_like(pred))
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertGreater((pred.grad * pred).sum().item(), 0)

    def test_zero_prediction_receives_reconstruction_gradient(self):
        pred = torch.zeros(1, 2, 256, 3, requires_grad=True)
        ref = torch.zeros_like(pred)
        ref[:, 0, 3] = 0.2
        loss, _ = MappingSpectralLoss()(pred, ref)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertLess(pred.grad[:, 0, 3].sum().item(), 0)

    def test_loss_padding_matches_independent_utterances(self):
        criterion = MappingSpectralLoss()
        pred = torch.randn(2, 2, 256, 5, requires_grad=True)
        target = torch.randn_like(pred)
        loss, _ = criterion(pred, target, lengths=[3, 5])
        first, _ = criterion(pred[:1, :, :, :3], target[:1, :, :, :3])
        second, _ = criterion(pred[1:], target[1:])
        torch.testing.assert_close(loss, (first + second) / 2)
        loss.backward()
        self.assertEqual(pred.grad[0, :, :, 3:].count_nonzero().item(), 0)
        altered = pred.detach().clone()
        altered[0, :, :, 3:] = 1000
        again, _ = criterion(altered, target, lengths=[3, 5])
        torch.testing.assert_close(loss, again)

    def test_phase_error_and_reconstruction_update(self):
        criterion = MappingSpectralLoss()
        ref = torch.randn(1, 2, 256, 4)
        good, _ = criterion(ref, ref)
        opposite, _ = criterion(-ref, ref)
        self.assertGreater(opposite.item(), good.item())
        # 正相位且幅度不足时，梯度应沿增加幅度的方向。
        gain = torch.tensor(0.5, requires_grad=True)
        loss, _ = criterion(gain * ref, ref)
        loss.backward()
        self.assertLess(gain.grad.item(), 0)

    def test_training_step_updates_low_mapping_head(self):
        model = SharedTFEnhancerV7HybridMap()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.low_head.weight.detach().clone()
        stats = train_step(model, optimizer, MappingSpectralLoss(),
                           torch.randn(2, 2, 2, 256, 8), torch.randn(2, 2, 256, 8))
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
        self.assertGreater((model.low_head.weight.detach() - before).abs().max().item(), 0)

    def test_training_step_rejects_bn_padding(self):
        model = SharedTFEnhancerV7HybridMap()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with self.assertRaisesRegex(ValueError, "padding"):
            train_step(model, optimizer, MappingSpectralLoss(),
                       torch.randn(2, 2, 2, 256, 8), torch.randn(2, 2, 256, 8), [4, 8])

    def test_delivered_graph_and_resource_report(self):
        import json
        from pathlib import Path
        import onnx
        from .model import Config
        from .resource_audit import audit
        folder = Path(__file__).with_name("artifacts")
        path = folder / "stage2_v7_hybridmap_frame.onnx"
        graph = onnx.load(path).graph
        operators = [n.op_type for n in graph.node]
        self.assertFalse(set(operators) & {"Loop", "Scan", "Clip", "BatchNormalization", "LayerNormalization"})
        self.assertEqual(operators.count("GRU"), len(Config().pattern))
        self.assertEqual(operators.count("Sigmoid"), 0)
        self.assertEqual(operators.count("Tanh"), 0)
        r = audit(path, Config())
        self.assertTrue(r["规划内存预算通过"])
        recorded = json.loads((folder / "资源预算.json").read_text())
        self.assertEqual(r["规划总内存字节"], recorded["规划总内存字节"])
        # 上述记录比对只校验产物新鲜度。输出语义由零参考干预测试校验。


if __name__ == "__main__":
    unittest.main()
