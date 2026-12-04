"""V10TriMicMax 数值、训练、因果 k_t=3 卷积、双麦复融合与流式等价单测。"""
import unittest
from dataclasses import replace
import torch
from .model import Config, SharedTFEnhancerV10TriMicMax, FrameExport, fold_bn


class V10ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_train_backward_and_fold_both_kt_modes(self):
        for ch_kt, pat, glb in ((1, "ABC", (0, 2)), (3, "AB", (0, 1))):
            cfg = replace(Config(), pattern=pat, channel_time_kernel=ch_kt, global_after_blocks=glb)
            m = SharedTFEnhancerV10TriMicMax(cfg).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            x = torch.randn(2, 3, 2, 256, 6)
            target = torch.randn(2, 2, 256, 6)
            initial = m.encoder.weight.detach().clone()
            for _ in range(2):
                opt.zero_grad()
                y, _ = m(x)
                (y - target).square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                opt.step()
            self.assertGreater((initial - m.encoder.weight).abs().max().item(), 0)
            m.eval()
            folded = fold_bn(m, fold_scale=False)
            self.assertFalse(any(isinstance(v, torch.nn.BatchNorm2d) for v in folded.modules()))
            y, s = m(x)
            yy, ss = folded(x)
            torch.testing.assert_close(y, yy, atol=5e-6, rtol=5e-5)
            torch.testing.assert_close(s, ss, atol=5e-6, rtol=5e-5)

    def test_streaming_causality_and_kt3_history_effect(self):
        for ch_kt, pat, glb in ((1, "ABC", (0, 2)), (3, "AB", (0, 1))):
            for mode in ("dual_complex", "single_real"):
                cfg = replace(
                    Config(),
                    pattern=pat,
                    channel_time_kernel=ch_kt,
                    global_after_blocks=glb,
                    high_fusion_mode=mode,
                )
                m = SharedTFEnhancerV10TriMicMax(cfg).eval()
                x = torch.randn(1, 3, 2, 256, 9)
                initial = torch.randn_like(m.initial_state()) * 0.1
                y, s = m(x, initial)

                # 分段流式等价（覆盖 k_t=3 跨段历史缓存传递）
                a, ss = m(x[..., :3], initial)
                b, ss = m(x[..., 3:], ss)
                torch.testing.assert_close(y, torch.cat((a, b), -1), atol=5e-6, rtol=5e-5)
                torch.testing.assert_close(s, ss, atol=5e-6, rtol=5e-5)

                # 单帧 FrameExport（opt1/2/3 + 原生 GRU）等价
                for opt in (True, False):
                    deploy = FrameExport(fold_bn(m, fold_scale=opt), use_freq_gemm=opt)
                    st = initial
                    parts = []
                    for t in range(x.shape[-1]):
                        y1, st = deploy(x[..., t : t + 1].reshape(1, 6, 256, 1), st)
                        parts.append(y1)
                    torch.testing.assert_close(y, torch.cat(parts, -1), atol=5e-6, rtol=5e-5)
                    torch.testing.assert_close(s, st, atol=5e-6, rtol=5e-5)

                # 严格因果性：扰动 t>=4 的未来帧不得影响 t<4 的任何输出
                future = x.clone()
                future[..., 4:] = torch.randn_like(future[..., 4:]) * 10
                yy, _ = m(future, initial)
                torch.testing.assert_close(y[..., :4], yy[..., :4], atol=0, rtol=0)

                # 因果 k_t=3 历史确实生效：扰动第 0 帧应影响第 2 帧输出（即使初始 GRU 权重置零也由 encoder/head k_t=3 传递）
                past_mod = x.clone()
                past_mod[..., 0] = past_mod[..., 0] + 5.0
                ym, _ = m(past_mod, initial)
                self.assertGreater((ym[..., 2] - y[..., 2]).abs().max().item(), 1e-4)

                # 兼容 B,M,257,T,2 训练布局
                spec = torch.cat((torch.randn(1, 3, 2, 1, 9), x), dim=3).permute(0, 1, 3, 4, 2)
                actual, st_ri = m.forward_spec_ri(spec, initial)
                torch.testing.assert_close(y, actual)
                torch.testing.assert_close(s, st_ri)

    def test_single_state_tensor_layout_and_aux_contract(self):
        m = SharedTFEnhancerV10TriMicMax().eval()
        layout = m.state_layout()
        self.assertEqual(layout, {"gru": 96, "encoder": 12, "channel": 0, "head": 64})
        self.assertEqual(tuple(m.initial_state(2).shape), (2, 172, 160, 1))
        x = torch.randn(1, 3, 2, 256, 5)
        y, s, aux = m(x, return_aux=True)
        self.assertEqual(tuple(y.shape), (1, 2, 256, 5))
        self.assertEqual(tuple(s.shape), (1, 172, 160, 1))
        self.assertEqual(set(aux), {"low_spectrum", "high_gain"})
        self.assertEqual(tuple(aux["high_gain"].shape), (1, 4, 128, 5))
        stats = m.output_stats(aux)
        self.assertIn("高频FF复增益模mean", stats)
        self.assertIn("高频FB复增益模mean", stats)

    def test_independent_high_head_kt3_compact_state_and_streaming(self):
        """验证 S4 主干 + 仅 high_head 启用因果 k_t=3（low_head 保持 k_t=1）的紧凑状态与流式等价。"""
        for enc_kt, expected_enc_ch in ((1, 0), (3, 12)):
            cfg = Config(
                pattern="ABC",
                freq_rank=192,
                channel_hidden=128,
                use_time_proj=False,
                global_after_blocks=(1,),
                global_proj_dim=16,
                global_dim=96,
                global_hidden=192,
                low_head_freq_rank=192,
                low_head_kernel=5,
                encoder_time_kernel=enc_kt,
                channel_time_kernel=1,
                head_time_kernel=1,
                high_head_time_kernel=3,
            )
            m = SharedTFEnhancerV10TriMicMax(cfg).eval()
            self.assertEqual(m.low_head.kt, 1)
            self.assertEqual(m.high_head_kt, 3)
            self.assertEqual(m.high_head.kernel_size, (3, 3))
            self.assertEqual(m.state_layout(), {"gru": 96, "encoder": expected_enc_ch, "channel": 0, "head": 13})
            x = torch.randn(1, 3, 2, 256, 8)
            initial = torch.randn_like(m.initial_state()) * 0.1
            y, s = m(x, initial)
            a, ss = m(x[..., :3], initial)
            b, ss = m(x[..., 3:], ss)
            torch.testing.assert_close(y, torch.cat((a, b), -1), atol=5e-6, rtol=5e-5)
            torch.testing.assert_close(s, ss, atol=5e-6, rtol=5e-5)
            deploy = FrameExport(fold_bn(m, fold_scale=True), use_freq_gemm=True)
            st = initial
            outs = []
            for t in range(x.shape[-1]):
                y1, st = deploy(x[..., t : t + 1].reshape(1, 6, 256, 1), st)
                outs.append(y1)
            torch.testing.assert_close(y, torch.cat(outs, -1), atol=5e-6, rtol=5e-5)
            torch.testing.assert_close(s, st, atol=5e-6, rtol=5e-5)
            # 严格因果性
            future = x.clone()
            future[..., 4:] = torch.randn_like(future[..., 4:]) * 10
            yy, _ = m(future, initial)
            torch.testing.assert_close(y[..., :4], yy[..., :4], atol=0, rtol=0)

    def test_split_band_encoder_compact_state_causality_and_streaming(self):
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                Config(encoder_time_kernel=1, high_encoder_time_kernel=bad)
        c = Config(
            pattern="ABC", freq_rank=192, channel_hidden=128, use_time_proj=False,
            global_after_blocks=(1,), global_proj_dim=16, global_dim=96, global_hidden=192,
            low_head_freq_rank=192, low_head_kernel=5,
            encoder_time_kernel=1, high_encoder_time_kernel=3,
            channel_time_kernel=1, head_time_kernel=1, high_head_time_kernel=3,
        )
        m = SharedTFEnhancerV10TriMicMax(c).eval()
        layout = m.state_layout()
        # 高频入口缓存 (3-1)*6=12 通道按 160/32=5 倍紧凑打包为 ceil(12/5)=3 通道
        self.assertEqual(layout, {"gru": 96, "encoder": 3, "channel": 0, "head": 13})
        self.assertEqual(m.total_state_channels(), 112)
        self.assertTrue(m.split_encoder)
        self.assertIsNotNone(m.high_encoder)

        torch.manual_seed(31)
        x = torch.randn(1, 3, 2, 256, 12)
        initial = m.initial_state(1)
        with torch.no_grad():
            # 1. 入口分频隔离：扰动 t=0 低频不得改变 t=1 低频编码，扰动 t=0 高频必须改变 t=1 高频编码
            _, enc_cache0, _, _ = m.split_state_sections(initial)
            erb_a = m.erb.encode(x.reshape(1, 6, 256, 12))
            erb_b = erb_a.clone()
            erb_b[:, :, :128, 0] += 5.0
            erb_c = erb_a.clone()
            erb_c[:, :, 128:, 0] += 5.0
            za, _ = m.encode_features(erb_a, enc_cache0, single_frame=False)
            zb, _ = m.encode_features(erb_b, enc_cache0, single_frame=False)
            zc, _ = m.encode_features(erb_c, enc_cache0, single_frame=False)
            torch.testing.assert_close(za[:, :, :128, 1:], zb[:, :, :128, 1:], atol=0, rtol=0)
            self.assertGreater((za[:, :, 128:, 1] - zc[:, :, 128:, 1]).abs().max().item(), 1e-4)

            # 2. 整段前向与单帧折叠导出严格等价
            y, final_state = m(x, initial)
            fe = FrameExport(fold_bn(m, fold_scale=True).eval(), use_freq_gemm=True).eval()
            st = initial.clone()
            outs = []
            for t in range(x.shape[-1]):
                yt, st = fe(x[..., t : t + 1].reshape(1, 6, 256, 1), st)
                outs.append(yt)
            y_stream = torch.cat(outs, dim=-1)
            self.assertLess((y - y_stream).abs().max().item(), 1e-5)
            self.assertLess((final_state - st).abs().max().item(), 1e-5)

            # 3. 严格因果性
            future = x.clone()
            future[..., 5:] = torch.randn_like(future[..., 5:]) * 10
            yy, _ = m(future, initial)
            torch.testing.assert_close(y[..., :5], yy[..., :5], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
