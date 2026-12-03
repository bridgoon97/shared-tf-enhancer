"""验证 V10TriMicMax 双麦高频复融合输出路径、低频 mapping 与交付 ONNX 产物。"""
import json
from pathlib import Path
import unittest
import onnx
import torch
from .model import Config, SharedTFEnhancerV10TriMicMax
from .resource_audit import audit


class V10MappingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_dual_complex_high_fusion_uses_fb_when_ff_zero(self):
        m = SharedTFEnhancerV10TriMicMax().eval()
        with torch.no_grad():
            m.high_head.weight.zero_()
            # m_ff = 0, m_fb = 0.5 + 0.25j
            m.high_head.bias.copy_(torch.tensor([0.0, 0.0, 0.5, 0.25]))
        x = torch.randn(1, 3, 2, 256, 4)
        x[:, 0].zero_()  # FF 全零（模拟堵孔）
        y, _ = m(x)
        fb_r = x[:, 1, 0, 128:]
        fb_i = x[:, 1, 1, 128:]
        torch.testing.assert_close(y[:, 0, 128:], 0.5 * fb_r - 0.25 * fb_i, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(y[:, 1, 128:], 0.5 * fb_i + 0.25 * fb_r, atol=1e-5, rtol=1e-4)

    def test_zero_reference_can_have_low_mapping_output(self):
        m = SharedTFEnhancerV10TriMicMax().eval()
        with torch.no_grad():
            m.low_head.out.weight.zero_()
            m.low_head.out.bias.copy_(torch.tensor([0.4, -0.2]))
            m.high_head.weight.zero_()
            m.high_head.bias.zero_()
        x = torch.randn(1, 3, 2, 256, 4)
        x[:, 0].zero_()
        x[:, 1].zero_()
        y, _, aux = m(x, return_aux=True)
        torch.testing.assert_close(y[:, 0, :128], torch.full((1, 128, 4), 0.4))
        torch.testing.assert_close(y[:, 1, :128], torch.full((1, 128, 4), -0.2))
        self.assertEqual(y[:, :, 128:].count_nonzero().item(), 0)
        self.assertEqual(set(aux), {"low_spectrum", "high_gain"})

    def test_delivered_onnx_and_budget_report(self):
        folder = Path(__file__).with_name("artifacts")
        path = folder / "stage2_v10_trimic_max_frame.onnx"
        graph = onnx.load(path).graph
        ops = [n.op_type for n in graph.node]
        self.assertFalse(set(ops) & {"Loop", "Scan", "BatchNormalization", "LayerNormalization"})
        self.assertEqual(ops.count("GRU"), len(Config().pattern))
        self.assertEqual(ops.count("Sigmoid"), 0)
        self.assertEqual(ops.count("Tanh"), 0)
        # 所有 GRU 节点的未用 output[0] 必须已置空
        for n in graph.node:
            if n.op_type == "GRU":
                self.assertEqual(n.output[0], "")
        r = audit(path, Config())
        self.assertTrue(r["规划内存预算通过"])
        recorded = json.loads((folder / "资源预算.json").read_text())
        self.assertEqual(r["规划总内存字节"], recorded["规划总内存字节"])
        self.assertLessEqual(recorded["64MHz定律预测"]["预测耗时_ms"], 10.5)


if __name__ == "__main__":
    unittest.main()
