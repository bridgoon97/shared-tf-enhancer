"""V7MagERB 数值、无相消 ERB、双模式高频头、因果与流式等价验证。"""
import math
import unittest
from dataclasses import replace
import torch
from .model import (
    Config,
    SharedTFEnhancerV7MagERB,
    FrameExport,
    compute_high_mag_and_phase,
    split_spec_to_inputs,
    fold_bn,
)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_no_hann_window_erb_cancellation(self):
        """验证 Hann(480/512) 真实 STFT 下，旧复谱 ERB 衰减 >20 dB，新幅度 ERB 消除窗中心相消。"""
        m = SharedTFEnhancerV7MagERB().eval()
        n_fft, win_len, hop = 512, 480, 160
        win = torch.hann_window(win_len, periodic=True)
        left = (n_fft - win_len) // 2
        win_pad = torch.nn.functional.pad(win, (left, n_fft - win_len - left))

        # 1) 3 秒白噪声
        wav_noise = torch.randn(1, 48000)
        spec_noise = torch.stft(
            wav_noise, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            window=win_pad, center=False, return_complex=True,
        )[:, 1:, :]  # [1, 256, T]
        x_ri = torch.stack((spec_noise.real, spec_noise.imag), dim=1).unsqueeze(1)  # [1, 1, 2, 256, T]
        x_high = x_ri[:, :, :, 128:, :]  # [1, 1, 2, 128, T]

        # 基准功率 ERB（理论无相消）
        p_bin = x_high[:, 0, 0].square() + x_high[:, 0, 1].square()  # [1, 128, T]
        e_pow = torch.einsum("ef,bft->bet", m.erb.analysis_matrix, p_bin).mean(dim=(0, 2))

        # 旧方案：复谱实虚部直接乘 analysis_matrix
        z_old = torch.einsum("ef,bcft->bcet", m.erb.analysis_matrix, x_high[:, 0])
        e_old = (z_old[:, 0].square() + z_old[:, 1].square()).mean(dim=(0, 2))
        old_db = (10.0 * torch.log10(e_old / e_pow)).mean().item()
        self.assertLess(old_db, -20.0, "复现旧复谱 ERB 应呈现严重 Hann 窗反相相消（<-20 dB）")

        # 新方案：逐 bin 幅值再乘 analysis_matrix
        high_mag, _ = compute_high_mag_and_phase(x_high, mag_mic_indices=(0,), reference_mic=0, mode="exact")
        z_new = m.erb.encode_high(high_mag)  # [1, 1, 32, T]
        e_new = z_new[:, 0].square().mean(dim=(0, 2))
        new_db = (10.0 * torch.log10(e_new / e_pow)).mean().item()
        # 瑞利分布幅值均值 E[|X|] = sqrt(pi)/2 * RMS，平方比约 -1.05 dB（加上带内平滑约 -1.3 dB），无窗反相相消
        self.assertGreater(new_db, -2.5, f"幅度 ERB 不应出现严重相消，实得 {new_db:.2f} dB")

        # 2) 6 kHz 纯音（bin 192）
        t = torch.arange(48000, dtype=torch.float32) / 16000.0
        wav_tone = torch.sin(2.0 * math.pi * 6000.0 * t).unsqueeze(0)
        spec_tone = torch.stft(
            wav_tone, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            window=win_pad, center=False, return_complex=True,
        )[:, 1:, :]
        t_high = torch.stack((spec_tone.real, spec_tone.imag), dim=1).unsqueeze(1)[:, :, :, 128:, :]
        p_tone = t_high[:, 0, 0].square() + t_high[:, 0, 1].square()
        e_pow_t = torch.einsum("ef,bft->bet", m.erb.analysis_matrix, p_tone).mean(dim=(0, 2))
        peak_b = int(e_pow_t.argmax().item())
        z_old_t = torch.einsum("ef,bcft->bcet", m.erb.analysis_matrix, t_high[:, 0])
        e_old_t = (z_old_t[:, 0].square() + z_old_t[:, 1].square()).mean(dim=(0, 2))
        old_tone_db = (10.0 * torch.log10(e_old_t[peak_b] / e_pow_t[peak_b])).item()
        self.assertLess(old_tone_db, -20.0)

        mag_t, _ = compute_high_mag_and_phase(t_high, mag_mic_indices=(0,), reference_mic=0, mode="exact")
        z_new_t = m.erb.encode_high(mag_t)
        e_new_t = z_new_t[:, 0].square().mean(dim=(0, 2))
        new_tone_db = (10.0 * torch.log10(e_new_t[peak_b] / e_pow_t[peak_b])).item()
        # 单频纯音仅占 8-bin 三角带中约 3 个主瓣 bin，由 Jensen 不等式 (Σa|X|)^2 / Σa|X|^2 约 -2.66 dB，
        # 相比旧复谱 ERB（-28.8 dB）净恢复超过 +25 dB。
        self.assertGreater(new_tone_db, -3.5)
        self.assertGreater(new_tone_db - old_tone_db, 20.0)

    def test_dsp_alpha_beta_and_zero_safety(self):
        x = torch.randn(2, 2, 2, 128, 5)
        mag_ex, ph_ex = compute_high_mag_and_phase(x, (0,), 0, mode="exact")
        mag_ab, ph_ab = compute_high_mag_and_phase(x, (0,), 0, mode="alpha_beta")
        torch.testing.assert_close(ph_ex, ph_ab, atol=0, rtol=0)
        rel_err = ((mag_ab - mag_ex).abs() / mag_ex.clamp_min(1e-6)).max().item()
        self.assertLess(rel_err, 0.041, "alpha-max+beta-min 最大相对误差应低于 4.1%")
        # 复原恒等式：mag_ex * ph_ex == x[:, 0]
        torch.testing.assert_close(mag_ex * ph_ex, x[:, 0], atol=2e-6, rtol=1e-5)
        # 纯零输入精确归零且梯度有限
        z = torch.zeros(1, 2, 2, 128, 3, requires_grad=True)
        mz, pz = compute_high_mag_and_phase(z, (0,), 0, mode="exact")
        self.assertEqual(mz.count_nonzero().item(), 0)
        self.assertEqual(pz.count_nonzero().item(), 0)
        (mz.sum() + pz.sum()).backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_train_backward_and_fold_both_modes(self):
        for mode in ("mag_mask", "mag_map"):
            cfg = replace(Config(), high_output_mode=mode, initial_gain=0.3 if mode == "mag_mask" else 0.05)
            m = SharedTFEnhancerV7MagERB(cfg).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            x = torch.randn(2, 2, 2, 256, 5)
            target = torch.randn(2, 2, 256, 5)
            init_low = m.low_encoder.weight.detach().clone()
            init_high = m.high_encoder.weight.detach().clone()
            for _ in range(2):
                opt.zero_grad()
                y, _ = m(x)
                (y - target).square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                opt.step()
            self.assertGreater((init_low - m.low_encoder.weight).abs().max().item(), 0)
            self.assertGreater((init_high - m.high_encoder.weight).abs().max().item(), 0)
            m.eval()
            folded = fold_bn(m)
            self.assertFalse(any(isinstance(v, torch.nn.BatchNorm2d) for v in folded.modules()))
            y, s = m(x)
            yy, ss = folded(x)
            torch.testing.assert_close(y, yy, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(s, ss, atol=3e-6, rtol=3e-5)

    def test_streaming_split_inputs_and_causality(self):
        cases = (
            (2, (0,), "AA", "mag_mask"),
            (2, (0,), "ABAB", "mag_map"),
            (3, (0, 1), "AA", "mag_mask"),
            (3, (0, 1), "AB", "mag_map"),
        )
        for mics, mag_idx, pattern, mode in cases:
            cfg = replace(
                Config(),
                num_mics=mics,
                reference_mic=0,
                mag_mic_indices=mag_idx,
                high_output_mode=mode,
                initial_gain=0.3 if mode == "mag_mask" else 0.05,
                pattern=pattern,
            )
            m = SharedTFEnhancerV7MagERB(cfg).eval()
            x = torch.randn(1, mics, 2, 256, 7)
            initial = torch.randn_like(m.initial_state())
            y, s = m(x, initial)

            # 显式分频三输入与 5D 入口逐位一致
            ls, hm, hp = split_spec_to_inputs(x, mag_idx, 0, cfg.low_bins)
            y_split, s_split = m(ls, initial, high_mag=hm, high_ref_phase=hp)
            torch.testing.assert_close(y, y_split, atol=0, rtol=0)
            torch.testing.assert_close(s, s_split, atol=0, rtol=0)

            # 分段流式等价
            a, ss = m(x[..., :2], initial)
            b, ss = m(x[..., 2:], ss)
            torch.testing.assert_close(y, torch.cat((a, b), -1), atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(s, ss, atol=2e-6, rtol=2e-5)

            # FrameExport 全路径等价（含 output_high_mag_only=True DSP 侧复乘路径）
            for unfold_gru, opt, dsp_phase in (
                (False, True, False),
                (False, True, True),
                (False, False, False),
                (True, False, False),
            ):
                folded = fold_bn(m, fold_scale=opt)
                deploy = FrameExport(
                    folded, unfold_gru=unfold_gru, use_freq_gemm=opt, output_high_mag_only=dsp_phase
                )
                ss = initial
                parts = []
                for t in range(7):
                    ls_t, hm_t, hp_t = ls[..., t : t + 1], hm[..., t : t + 1], hp[..., t : t + 1]
                    if dsp_phase:
                        lo_y, hm_y, ss = deploy(ls_t, hm_t, ss)
                        y1 = torch.cat((lo_y, hm_y * hp_t), dim=2)
                    else:
                        y1, ss = deploy(ls_t, hm_t, hp_t, ss)
                    parts.append(y1)
                torch.testing.assert_close(y, torch.cat(parts, -1), atol=3e-6, rtol=3e-5)
                torch.testing.assert_close(s, ss, atol=3e-6, rtol=3e-5)

            # 严格因果性
            future = x.clone()
            future[..., 3:] = torch.randn_like(future[..., 3:]) * 10
            yy, _ = m(future, initial)
            torch.testing.assert_close(y[..., :3], yy[..., :3], atol=0, rtol=0)

            # B,M,257,T,2 兼容入口
            spec = torch.cat((torch.randn(1, mics, 2, 1, 7), x), dim=3).permute(0, 1, 3, 4, 2)
            actual, st = m.forward_spec_ri(spec, initial)
            torch.testing.assert_close(y, actual)
            torch.testing.assert_close(s, st)

    def test_vpu_high_band_is_completely_isolated_from_erb(self):
        """验证 2ch 下 VPU 在高频段扰动不影响任何输出（只对 FB 算高频幅值）。"""
        for xover in (4000, 5000):
            cfg = Config(crossover_hz=xover)
            m = SharedTFEnhancerV7MagERB(cfg).eval()
            x1 = torch.randn(1, 2, 2, 256, 5)
            x2 = x1.clone()
            x2[:, 1, :, cfg.low_bins :, :] += 100.0
            y1, s1 = m(x1)
            y2, s2 = m(x2)
            torch.testing.assert_close(y1, y2, atol=0, rtol=0)
            torch.testing.assert_close(s1, s2, atol=0, rtol=0)

    def test_crossover_4k_and_5k_erb_adaptation(self):
        """验证 crossover_hz 切换 4000/5000 自动调整 low_bins、high_bands、ERB 矩阵与流式一致。"""
        c4 = Config(crossover_hz=4000)
        self.assertEqual((c4.low_bins, c4.high_bins, c4.high_bands, c4.num_freqs, c4.freq_rank), (128, 128, 32, 160, 160))
        c5 = Config(crossover_hz=5000)
        self.assertEqual((c5.low_bins, c5.high_bins, c5.high_bands, c5.num_freqs, c5.freq_rank), (160, 96, 16, 176, 176))
        c5_32 = Config(crossover_hz=5000, high_bands=32)
        self.assertEqual((c5_32.low_bins, c5_32.high_bins, c5_32.high_bands, c5_32.num_freqs, c5_32.freq_rank), (160, 96, 32, 192, 192))
        with self.assertRaises(ValueError):
            Config(crossover_hz=5000, low_bins=128)
        with self.assertRaises(ValueError):
            Config(crossover_hz=3000)

        for cfg in (c5, replace(c5, high_output_mode="mag_map", initial_gain=0.05), c5_32):
            m = SharedTFEnhancerV7MagERB(cfg).eval()
            self.assertEqual(tuple(m.erb.analysis_matrix.shape), (cfg.high_bands, cfg.high_bins))
            self.assertEqual(tuple(m.erb.synthesis_matrix.shape), (cfg.high_bins, cfg.high_bands))
            torch.testing.assert_close(m.erb.analysis_matrix.sum(dim=1), torch.ones(cfg.high_bands))
            torch.testing.assert_close(m.erb.synthesis_matrix.sum(dim=1), torch.ones(cfg.high_bins))
            x = torch.randn(1, 2, 2, 256, 5)
            init = torch.randn_like(m.initial_state()) * 0.1
            y, s = m(x, init)
            ls, hm, hp = split_spec_to_inputs(x, cfg.mag_mic_indices, cfg.reference_mic, cfg.low_bins)
            folded = fold_bn(m, fold_scale=True)
            deploy = FrameExport(folded, unfold_gru=False, use_freq_gemm=True)
            st = init
            outs = []
            for t in range(5):
                yt, st = deploy(ls[..., t : t + 1], hm[..., t : t + 1], hp[..., t : t + 1], st)
                outs.append(yt)
            torch.testing.assert_close(y, torch.cat(outs, dim=-1), atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(s, st, atol=3e-6, rtol=3e-5)

    def test_v7xl_yaml_configs_load_and_forward(self):
        from pathlib import Path
        from .model import load_config

        root = Path(__file__).parent
        for name, expected_xover, expected_mode in (
            ("config_v7xl_4k_mask.yaml", 4000, "mag_mask"),
            ("config_v7xl_4k_map.yaml", 4000, "mag_map"),
            ("config_v7xl_5k_mask.yaml", 5000, "mag_mask"),
            ("config_v7xl_5k_map.yaml", 5000, "mag_map"),
        ):
            cfg = load_config(root / name)
            self.assertEqual(cfg.crossover_hz, expected_xover)
            self.assertEqual(cfg.high_output_mode, expected_mode)
            self.assertEqual(cfg.num_freqs, 176)
            m = SharedTFEnhancerV7MagERB(cfg).eval()
            y, s = m(torch.randn(1, 2, 2, 256, 3))
            self.assertEqual(tuple(y.shape), (1, 2, 256, 3))
            self.assertEqual(tuple(s.shape), (1, 128, 176, 1))


if __name__ == "__main__":
    unittest.main()
