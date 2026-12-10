"""验证 V7MagERB 低频 mapping、高频 mag_mask 与 mag_map 输出语义、以及交付 ONNX 产物。"""
import json
from pathlib import Path
from dataclasses import replace
import unittest
import onnx
import torch
from .model import Config, SharedTFEnhancerV7MagERB, split_spec_to_inputs
from .losses import MappingSpectralLoss
from .training import train_step
from .resource_audit import audit


class MappingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_mag_mask_applies_gain_to_ref_mag_and_preserves_ref_phase(self):
        m = SharedTFEnhancerV7MagERB(replace(Config(), high_output_mode="mag_mask")).eval()
        with torch.no_grad():
            m.low_head.weight.zero_()
            m.low_head.bias.copy_(torch.tensor([0.4, -0.2]))
            m.high_head.weight.zero_()
            m.high_head.bias.fill_(-0.25)
        x = torch.randn(1, 2, 2, 256, 3)
        y, _, aux = m(x, return_aux=True)
        # 低频直接输出复谱常数
        torch.testing.assert_close(y[:, 0, :128], torch.full((1, 128, 3), 0.4))
        torch.testing.assert_close(y[:, 1, :128], torch.full((1, 128, 3), -0.2))
        # 高频增益拍在参考麦幅值上并乘参考单位相位 -> 精确等价 -0.25 * X_ref_high
        torch.testing.assert_close(y[:, :, 128:], -0.25 * x[:, 0, :, 128:], atol=2e-6, rtol=1e-5)
        self.assertEqual(set(aux), {"low_spectrum", "high_gain", "high_mag_out"})
        # 参考麦置零时，mag_mask 高频输出必须归零，低频仍可由 mapping 重建
        x_zero = x.clone()
        x_zero[:, 0].zero_()
        yz, _ = m(x_zero)
        torch.testing.assert_close(yz[:, 0, :128], torch.full((1, 128, 3), 0.4))
        self.assertEqual(yz[:, :, 128:].count_nonzero().item(), 0)

    def test_mag_map_predicts_magnitude_independent_of_ref_mag_and_uses_ref_phase(self):
        m = SharedTFEnhancerV7MagERB(
            replace(Config(), high_output_mode="mag_map", initial_gain=0.05)
        ).eval()
        with torch.no_grad():
            m.high_head.weight.zero_()
            m.high_head.bias.fill_(0.5)
        x = torch.randn(1, 2, 2, 256, 3)
        ls, hm, hp = split_spec_to_inputs(x, (0,), 0, 128)
        # 把输入 high_mag 置零，仅保留参考单位相位 hp -> mag_map 仍能直接输出 0.5 * hp
        y, _, aux = m(ls, return_aux=True, high_mag=torch.zeros_like(hm), high_ref_phase=hp)
        torch.testing.assert_close(aux["high_mag_out"], torch.full((1, 1, 128, 3), 0.5), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(y[:, :, 128:], 0.5 * hp, atol=1e-6, rtol=1e-5)
        # 负 bias 经 ReLU 必须精确归零（支持纯噪深抑制）
        with torch.no_grad():
            m.high_head.bias.fill_(-1.0)
        y_neg, _, aux_neg = m(ls, return_aux=True, high_mag=hm, high_ref_phase=hp)
        self.assertEqual(aux_neg["high_mag_out"].count_nonzero().item(), 0)
        self.assertEqual(y_neg[:, :, 128:].count_nonzero().item(), 0)

    def test_training_step_updates_split_encoders_and_heads(self):
        for mode in ("mag_mask", "mag_map"):
            cfg = replace(Config(), high_output_mode=mode, initial_gain=0.3 if mode == "mag_mask" else 0.05)
            model = SharedTFEnhancerV7MagERB(cfg)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            before_low = model.low_head.weight.detach().clone()
            before_hi_enc = model.high_encoder.weight.detach().clone()
            stats = train_step(
                model,
                optimizer,
                MappingSpectralLoss(),
                torch.randn(2, 2, 2, 256, 8),
                torch.randn(2, 2, 256, 8),
            )
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
            self.assertGreater((model.low_head.weight.detach() - before_low).abs().max().item(), 0)
            self.assertGreater((model.high_encoder.weight.detach() - before_hi_enc).abs().max().item(), 0)

    def test_delivered_graphs_and_resource_reports(self):
        folder = Path(__file__).with_name("artifacts")
        specs = (
            ("4k_mag_mask", "config.yaml"),
            ("4k_mag_map", "config_high_map.yaml"),
            ("5k_mag_mask", "config_5k_mask.yaml"),
            ("5k_mag_map", "config_5k_map.yaml"),
        )
        for tag, cfg_name in specs:
            from .model import load_config

            cfg = load_config(Path(__file__).with_name(cfg_name))
            path = folder / f"stage2_v7_magerb_{tag}_frame.onnx"
            self.assertTrue(path.exists(), f"缺少导出图: {path}")
            graph = onnx.load(path).graph
            operators = [n.op_type for n in graph.node]
            self.assertFalse(
                set(operators)
                & {
                    "Loop",
                    "Scan",
                    "Clip",
                    "BatchNormalization",
                    "LayerNormalization",
                    "Sqrt",
                    "Div",
                    "Pow",
                    "Exp",
                    "Log",
                }
            )
            self.assertEqual(operators.count("GRU"), len(cfg.pattern))
            self.assertEqual(operators.count("Sigmoid"), 0)
            self.assertEqual(operators.count("Tanh"), 0)
            r = audit(path, cfg)
            self.assertTrue(r["规划内存预算通过"])
            recorded = json.loads((folder / f"资源预算_{tag}.json").read_text(encoding="utf-8"))
            self.assertEqual(r["规划总内存字节"], recorded["规划总内存字节"])


if __name__ == "__main__":
    unittest.main()
