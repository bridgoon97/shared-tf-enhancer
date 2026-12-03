"""三档脏污堵孔增强与反事实探针单元测试。"""
import unittest
import torch
from .augment import BlockageAugmentConfig, TriMicBlockageAugment, run_counterfactual_probe
from .model import SharedTFEnhancerV10TriMicMax


class BlockageAugmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_prob_zero_is_strict_identity(self):
        aug = TriMicBlockageAugment(BlockageAugmentConfig(blockage_prob=0.0))
        x = torch.randn(4, 3, 2, 256, 10)
        y, meta = aug(x, return_meta=True)
        self.assertIs(y, x)
        self.assertTrue(all(m == {"blocked_mic": -1, "tier": "none"} for m in meta))

    def test_never_blocks_both_mics_and_preserves_vpu(self):
        aug = TriMicBlockageAugment(BlockageAugmentConfig(blockage_prob=1.0))
        x = torch.randn(64, 3, 2, 256, 8)
        gen = torch.Generator().manual_seed(42)
        y, meta = aug(x, generator=gen, return_meta=True)
        # VPU（通道 2）永远不被堵孔增强改动
        torch.testing.assert_close(y[:, 2], x[:, 2], atol=0.0, rtol=0.0)
        ff_cnt = sum(1 for m in meta if m["blocked_mic"] == 0)
        fb_cnt = sum(1 for m in meta if m["blocked_mic"] == 1)
        self.assertEqual(ff_cnt + fb_cnt, 64)
        self.assertGreater(ff_cnt, 15)
        self.assertGreater(fb_cnt, 15)
        # 每条样本最多只有一路麦发生改变
        for i, m in enumerate(meta):
            other = 1 if m["blocked_mic"] == 0 else 0
            torch.testing.assert_close(y[i, other], x[i, other], atol=0.0, rtol=0.0)
            self.assertFalse(torch.equal(y[i, m["blocked_mic"]], x[i, m["blocked_mic"]]))

    def test_three_tiers_physical_properties(self):
        aug = TriMicBlockageAugment(BlockageAugmentConfig(blockage_prob=1.0))
        # 白谱输入，方便检查低通特性与衰减幅度
        chan = torch.randn(2, 256, 20)
        gen = torch.Generator().manual_seed(101)

        clog = aug.apply_tier(chan, "severe_clog", generator=gen)
        low_ratio = clog[:, :16].square().mean() / chan[:, :16].square().mean()
        high_ratio = clog[:, 128:].square().mean() / chan[:, 128:].square().mean()
        # 脏污堵孔：整体大幅衰减，且高频衰减显著重于低频，同时不变成全零（保留电底噪）
        self.assertLess(low_ratio.item(), 0.05)
        self.assertLess(high_ratio.item(), low_ratio.item() * 0.1)
        self.assertGreater(clog.abs().max().item(), 1e-5)

        dead = aug.apply_tier(chan, "dead_floor", generator=gen)
        dead_ratio = dead.square().mean() / chan.square().mean()
        self.assertLess(dead_ratio.item(), 1e-3)
        self.assertGreater(dead.abs().max().item(), 1e-5)

        zeroed = aug.apply_tier(chan, "digital_zero", generator=gen)
        self.assertEqual(zeroed.count_nonzero().item(), 0)

    def test_counterfactual_probe_returns_three_views_and_restores_mode(self):
        m = SharedTFEnhancerV10TriMicMax().train()
        x = torch.randn(1, 3, 2, 256, 6)
        res = run_counterfactual_probe(m, x)
        self.assertTrue(m.training)
        self.assertEqual(set(res), {"full", "zero_fb", "zero_ff"})
        self.assertGreater((res["full"] - res["zero_fb"]).abs().max().item(), 1e-5)
        self.assertGreater((res["full"] - res["zero_ff"]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
