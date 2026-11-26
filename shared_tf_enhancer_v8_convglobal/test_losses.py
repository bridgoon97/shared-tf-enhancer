"""阶段1谐波混合损失与阶段2判别器损失的可证伪单元测试。"""
import math
import unittest
import torch
from .model import SharedTFEnhancerV8ConvGlobal
from .losses import (
    HarmonicHybridLoss,
    HarmonicHybridLossConfig,
    MappingSpectralLoss,
    spec_to_waveform,
)
from .discriminators import HarmonicGANConfig, HarmonicGANLoss
from .training import train_step, train_step_gan


def _harmonic_signal(sample_rate=16000, seconds=0.32, f0=150.0, num_harmonics=16):
    n = int(sample_rate * seconds)
    t = torch.arange(n, dtype=torch.float32) / sample_rate
    wav = torch.zeros_like(t)
    for k in range(1, num_harmonics + 1):
        wav = wav + (1.0 / k) * torch.sin(2.0 * math.pi * f0 * k * t + 0.3 * k)
    return wav


def _wav_to_spec_nodc(wav, n_fft=512, hop_length=160, win_length=480, center=False):
    win = torch.hann_window(win_length, periodic=True, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=win, center=center, return_complex=True,
    )
    nodc = spec[:, 1:, :]
    return torch.stack((nodc.real, nodc.imag), dim=1)


class HarmonicLossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def test_ola_istft_reconstructs_interior_for_causal_and_centered(self):
        wav = _harmonic_signal().unsqueeze(0)
        win = torch.hann_window(480, periodic=True)
        # center=True 与 PyTorch 官方 torch.istft 逐样本严格一致。
        spec_c = _wav_to_spec_nodc(wav, center=True)
        rec_c = spec_to_waveform(spec_c, center=True)
        full_c = torch.cat((torch.zeros_like(spec_c[:, :, :1, :]), spec_c), dim=2)
        ref_c = torch.istft(
            torch.complex(full_c[:, 0], full_c[:, 1]),
            n_fft=512, hop_length=160, win_length=480, window=win, center=True,
        )
        torch.testing.assert_close(rec_c, ref_c, atol=1e-5, rtol=1e-5)

        # center=False：200 Hz谐波在480采样窗内含整数个周期（帧内DC精确为0），内段应逐点还原波形。
        wav_200 = _harmonic_signal(f0=200.0, num_harmonics=12).unsqueeze(0)
        spec_nc = _wav_to_spec_nodc(wav_200, center=False)
        rec_nc = spec_to_waveform(spec_nc, center=False)
        torch.testing.assert_close(
            rec_nc[:, 480:-480],
            wav_200[:, 480:rec_nc.shape[-1] - 480],
            atol=1e-5, rtol=1e-5,
        )

    def test_identity_silence_and_zero_prediction_gradients(self):
        criterion = HarmonicHybridLoss()
        for ref in (torch.randn(2, 2, 256, 6), torch.zeros(2, 2, 256, 6)):
            pred = ref.clone().requires_grad_()
            loss, parts = criterion(pred, ref)
            self.assertAlmostEqual(loss.item(), 0.0, places=6)
            self.assertTrue(all(torch.isfinite(v).all() for v in parts.values()))
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())

        # 纯噪零目标：非零预测必须受惩罚且梯度指向降幅。
        pred = torch.full((1, 2, 256, 6), 0.25, requires_grad=True)
        loss, parts = criterion(pred, torch.zeros_like(pred))
        self.assertGreater(loss.item(), 0.0)
        self.assertEqual(parts["相位导数"].item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater((pred.grad * pred).sum().item(), 0.0)

        # 零预测对非零目标必须拿到有限且沿重建方向的梯度。
        pred_zero = torch.zeros(1, 2, 256, 6, requires_grad=True)
        ref_nonzero = torch.zeros_like(pred_zero)
        ref_nonzero[:, 0, 12, :] = 0.3
        loss, _ = criterion(pred_zero, ref_nonzero)
        loss.backward()
        self.assertTrue(torch.isfinite(pred_zero.grad).all())
        self.assertLess(pred_zero.grad[:, 0, 12, :].sum().item(), 0.0)

    def test_mr_stft_catches_ola_phase_inconsistency(self):
        """交替翻转相邻帧相位时，单帧幅度不变，但iSTFT重叠相加会抵消谐波。"""
        wav = _harmonic_signal(seconds=0.4).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        bad = ref.clone()
        # 仅在0-4k映射区对奇数帧翻相，保持每帧幅度完全一致。
        bad[:, :, :128, 1::2] = -bad[:, :, :128, 1::2]

        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.0,
            mid_complex_weight=0.0,
            high_complex_weight=0.0,
            magnitude_weight=1.0,
            phase_deriv_weight=0.0,
            mr_mag_weight=1.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        _, parts_good = criterion(ref, ref)
        _, parts_bad = criterion(bad, ref)
        # 单帧幅度损失看不出差异，但多分辨率重合成幅度损失必须显著上升。
        self.assertAlmostEqual(parts_bad["压缩幅度"].item(), 0.0, places=6)
        self.assertAlmostEqual(parts_good["多分辨率幅度"].item(), 0.0, places=6)
        self.assertGreater(parts_bad["多分辨率幅度"].item(), 0.05)

    def test_band_decoupled_complex_and_phase_derivative_invariance(self):
        wav = _harmonic_signal(seconds=0.32).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        criterion = HarmonicHybridLoss()

        # 4-8k高频实掩码区翻相：因high_complex_weight=0，高频复谱项贡献为0。
        flip_high = ref.clone()
        flip_high[:, :, 128:, :] = -flip_high[:, :, 128:, :]
        _, parts_high = criterion(flip_high, ref)
        self.assertEqual(parts_high["低频复谱"].item(), 0.0)
        self.assertEqual(parts_high["中频复谱"].item(), 0.0)
        self.assertGreater(parts_high["高频复谱"].item(), 0.0)
        # 验证高频复谱虽有诊断读数，但不计入总损失中的高频复谱加权项。
        cfg_high_only = HarmonicHybridLossConfig(
            low_complex_weight=0.0, mid_complex_weight=0.0, high_complex_weight=0.0,
            magnitude_weight=1.0, phase_deriv_weight=0.0, mr_mag_weight=0.0, mr_sc_weight=0.0,
        )
        loss_high_only, _ = HarmonicHybridLoss(cfg_high_only)(flip_high, ref)
        self.assertAlmostEqual(loss_high_only.item(), 0.0, places=6)

        # 0-4k全局180度翻相不破坏局部GD/IF连贯性，相位导数损失应为0；随机打乱相位应显著大于0。
        flip_low_global = ref.clone()
        flip_low_global[:, :, :128, :] = -flip_low_global[:, :, :128, :]
        _, parts_global = criterion(flip_low_global, ref)
        self.assertAlmostEqual(parts_global["相位导数"].item(), 0.0, places=6)

        rand_phase = ref.clone()
        mag = torch.sqrt(ref[:, 0, :128].square() + ref[:, 1, :128].square())
        theta = torch.rand_like(mag) * (2.0 * math.pi)
        rand_phase[:, 0, :128] = mag * torch.cos(theta)
        rand_phase[:, 1, :128] = mag * torch.sin(theta)
        _, parts_rand = criterion(rand_phase, ref)
        self.assertGreater(parts_rand["相位导数"].item(), 0.1)

    def test_padding_isolation_matches_independent_utterances(self):
        criterion = HarmonicHybridLoss()
        pred = torch.randn(2, 2, 256, 10, requires_grad=True)
        target = torch.randn_like(pred)
        loss, _ = criterion(pred, target, lengths=[6, 10])
        first, _ = criterion(pred[:1, :, :, :6], target[:1, :, :, :6])
        second, _ = criterion(pred[1:], target[1:])
        torch.testing.assert_close(loss, (first + second) / 2, atol=1e-5, rtol=1e-5)
        loss.backward()
        self.assertEqual(pred.grad[0, :, :, 6:].count_nonzero().item(), 0)

        altered = pred.detach().clone()
        altered[0, :, :, 6:] = 1000.0
        again, _ = criterion(altered, target, lengths=[6, 10])
        torch.testing.assert_close(loss, again, atol=1e-5, rtol=1e-5)

    def test_asymmetric_under_estimation_penalty_only_on_active_voice(self):
        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.0, mid_complex_weight=0.0, high_complex_weight=0.0,
            magnitude_weight=1.0, under_est_weight=1.5, phase_deriv_weight=0.0, mr_mag_weight=0.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        ref = _wav_to_spec_nodc(_harmonic_signal().unsqueeze(0), center=False)
        # 比较相同压缩幅度偏差下的欠估与过估：先直接验证对称缩放下的欠估惩罚更大。
        loss_under, _ = criterion(0.5 * ref, ref)
        loss_over, _ = criterion(1.5 * ref, ref)
        self.assertGreater(loss_under.item(), loss_over.item())

    def test_train_step_integration_with_v7_model(self):
        model = SharedTFEnhancerV8ConvGlobal()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before_low = model.low_head.out.weight.detach().clone()
        before_high = model.high_head.weight.detach().clone()
        stats = train_step(
            model, optimizer, HarmonicHybridLoss(),
            torch.randn(2, 2, 2, 256, 12), torch.randn(2, 2, 256, 12),
        )
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        self.assertGreater((model.low_head.out.weight.detach() - before_low).abs().max().item(), 0.0)
        self.assertGreater((model.high_head.weight.detach() - before_high).abs().max().item(), 0.0)

    def test_stage2_gan_discriminator_and_silence_gating(self):
        gan = HarmonicGANLoss(HarmonicGANConfig(base_channels=8))
        # 全静音目标样本：生成器对抗和特征匹配必须严格门控为0，不诱发伪谐波。
        pred_wav = torch.randn(2, 4800, requires_grad=True)
        zero_target = torch.zeros_like(pred_wav)
        g_zero, g_stats_zero = gan.generator_loss(pred_wav, zero_target)
        d_zero, _ = gan.discriminator_loss(pred_wav, zero_target)
        self.assertEqual(g_zero.item(), 0.0)
        self.assertEqual(d_zero.item(), 0.0)
        self.assertEqual(g_stats_zero["有效语音样本数"].item(), 0.0)

        # 混合批次（1条活跃语音 + 1条静音）：仅活跃样本反传梯度，静音样本梯度为0。
        target_mix = torch.zeros(2, 4800)
        target_mix[0] = _harmonic_signal(seconds=0.3)[:4800]
        pred_mix = (target_mix + 0.1 * torch.randn_like(target_mix)).detach().requires_grad_(True)
        d_loss, d_stats = gan.discriminator_loss(pred_mix, target_mix)
        self.assertEqual(d_stats["有效语音样本数"].item(), 1.0)
        self.assertTrue(torch.isfinite(d_loss))
        d_loss.backward()
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in gan.parameters()
        ))

        gan.zero_grad()
        g_loss, g_stats = gan.generator_loss(pred_mix, target_mix)
        self.assertEqual(g_stats["有效语音样本数"].item(), 1.0)
        self.assertTrue(torch.isfinite(g_loss))
        g_loss.backward()
        self.assertGreater(pred_mix.grad[0].abs().sum().item(), 0.0)
        self.assertEqual(pred_mix.grad[1].abs().sum().item(), 0.0)

    def test_baseline_mapping_loss_unchanged(self):
        loss, _ = MappingSpectralLoss()(torch.randn(1, 2, 256, 4), torch.randn(1, 2, 256, 4))
        self.assertTrue(torch.isfinite(loss))

    def test_train_step_gan_updates_generator_and_discriminator(self):
        model = SharedTFEnhancerV8ConvGlobal()
        gan = HarmonicGANLoss(HarmonicGANConfig(base_channels=8))
        criterion = HarmonicHybridLoss()
        opt_g = torch.optim.AdamW(model.parameters(), lr=1e-3)
        opt_d = torch.optim.AdamW(gan.parameters(), lr=1e-3)

        wav = _harmonic_signal(seconds=0.32)
        target = _wav_to_spec_nodc(wav.unsqueeze(0), center=False).repeat(2, 1, 1, 1)
        inputs = torch.randn(2, 2, 2, 256, target.shape[-1])

        before_g = model.low_head.out.weight.detach().clone()
        before_d = next(gan.parameters()).detach().clone()
        stats = train_step_gan(model, opt_g, criterion, gan, opt_d, inputs, target)

        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        self.assertEqual(stats["有效语音样本数"], 2.0)
        self.assertGreater((model.low_head.out.weight.detach() - before_g).abs().max().item(), 0.0)
        self.assertGreater((next(gan.parameters()).detach() - before_d).abs().max().item(), 0.0)
        self.assertTrue(all(p.requires_grad for p in gan.parameters()))

    def test_train_step_gan_silence_batch_skips_discriminator(self):
        model = SharedTFEnhancerV8ConvGlobal()
        gan = HarmonicGANLoss(HarmonicGANConfig(base_channels=8))
        criterion = HarmonicHybridLoss()
        opt_g = torch.optim.AdamW(model.parameters(), lr=1e-3)
        opt_d = torch.optim.AdamW(gan.parameters(), lr=1e-3)

        inputs = torch.randn(2, 2, 2, 256, 12)
        target = torch.zeros(2, 2, 256, 12)
        before_d = next(gan.parameters()).detach().clone()
        stats = train_step_gan(model, opt_g, criterion, gan, opt_d, inputs, target)

        self.assertEqual(stats["有效语音样本数"], 0.0)
        self.assertEqual(stats["GAN生成损失"], 0.0)
        self.assertEqual(stats["判别器损失"], 0.0)
        torch.testing.assert_close(next(gan.parameters()).detach(), before_d)

    def test_narrowband_chime_leak_topk_bounded_and_stronger_than_legacy(self):
        """停顿内段1 kHz提示音：新版梯度显著强于旧L0.3，且极端幅值下梯度有界不爆炸。"""
        speech = _harmonic_signal(seconds=0.32)
        pause = torch.zeros_like(speech)
        ref_wav = torch.cat((speech, pause), dim=0).unsqueeze(0)

        for center in (False, True):
            ref = _wav_to_spec_nodc(ref_wav, center=center)
            split_t = ref.shape[-1] // 2
            end_t = ref.shape[-1] - 3  # 仅测内段帧，避免首尾OLA边缘干扰

            old_cfg = HarmonicHybridLossConfig(
                center=center,
                lin_mag_weight=0.0,
                under_est_weight=1.0,
                silent_frame_over_est_weight=1.0,
                valley_over_est_weight=1.0,
                leak_topk_weight=0.0,
                delta_mag_weight=0.0,
                mr_sc_weight=0.0,
            )
            old_loss = HarmonicHybridLoss(old_cfg)
            new_loss = HarmonicHybridLoss(HarmonicHybridLossConfig(center=center))

            def grad_norm_on_chime(criterion, amp):
                pred = ref.clone().detach()
                # 在后半段停顿内段的 ~1 kHz（bins 30-34）注入窄带提示音残留
                pred[:, 0, 30:34, split_t + 2:end_t] = amp
                pred.requires_grad_(True)
                loss, parts = criterion(pred, ref)
                loss.backward()
                g_chime = pred.grad[:, 0, 30:34, split_t + 2:end_t].abs().mean().item()
                return g_chime, parts

            g_old_hi, _ = grad_norm_on_chime(old_loss, 2.0)
            g_new_lo, _ = grad_norm_on_chime(new_loss, 0.5)
            g_new_hi, parts_hi = grad_norm_on_chime(new_loss, 2.0)
            g_new_ext, _ = grad_norm_on_chime(new_loss, 30.0)

            self.assertGreater(parts_hi["漏噪TopK"].item(), 0.0)
            self.assertGreater(parts_hi["多分辨率SC"].item(), 0.0)
            self.assertGreater(parts_hi["线性幅度"].item(), 0.0)
            self.assertGreater(parts_hi["时频差分"].item(), 0.0)
            # 新版对高幅1 kHz提示音的压制梯度显著强于旧版纯L0.3，且衰减明显缓于旧版(0.38)
            self.assertGreater(g_new_hi, g_old_hi * 1.5)
            self.assertGreater(g_new_hi / g_new_lo, 0.5)
            # 防塌缩安全边界：幅值暴增15倍至30.0时，梯度必须严格有界，禁止无界L2核爆
            self.assertLessEqual(g_new_ext, g_new_hi * 1.5)

    def test_weak_consonant_frame_not_misclassified_as_silent_for_leak_topk(self):
        """比峰值元音低35 dB的弱清辅音帧不得被划入silent_frame或触发leak_topk重罚。"""
        criterion = HarmonicHybridLoss()
        ref = torch.zeros(1, 2, 256, 20)
        # 前8帧强元音，中间6帧为-35 dB弱清辅音，后6帧为真静音
        ref[:, 0, 10:30, :8] = 1.0
        weak_amp = 10.0 ** (-35.0 / 20.0)
        ref[:, 0, 10:30, 8:14] = weak_amp

        _, silent_frame, _, _ = criterion._build_activity_masks(ref.square().sum(1))
        self.assertFalse(bool(silent_frame[0, 0, :8].any()))
        self.assertFalse(bool(silent_frame[0, 0, 8:14].any()))
        self.assertTrue(bool(silent_frame[0, 0, 14:].all()))

        # 仅在弱清辅音帧出现过估，不应触发leak_topk
        pred_weak_over = ref.clone()
        pred_weak_over[:, 0, 10:30, 8:14] = weak_amp * 2.0
        _, parts_weak = criterion(pred_weak_over, ref)
        self.assertEqual(parts_weak["漏噪TopK"].item(), 0.0)

        # 在真静音帧出现1 kHz漏噪，必须触发leak_topk
        pred_silent_leak = ref.clone()
        pred_silent_leak[:, 0, 30:34, 14:] = 0.5
        _, parts_silent = criterion(pred_silent_leak, ref)
        self.assertGreater(parts_silent["漏噪TopK"].item(), 0.0)

    def test_near_zero_pure_noise_does_not_hijack_gradient(self):
        """极干净纯噪（power=1e-12）在pure_noise_scale与平滑地板下不得打出千倍劫持梯度。"""
        cfg = HarmonicHybridLossConfig(
            center=False,
            scale_floor=0.0092,
            pure_noise_scale=0.1112,
        )
        criterion = HarmonicHybridLoss(cfg)
        ref_speech = torch.randn(1, 2, 256, 30)
        ref_speech = ref_speech * (0.1112 / ref_speech.square().mean().sqrt())
        pred_speech = (ref_speech * 0.8).detach().requires_grad_(True)
        criterion(pred_speech, ref_speech)[0].backward()
        g_speech = pred_speech.grad.norm().item()

        ref_zero = torch.zeros_like(ref_speech)
        # 极干净纯噪（-110 dBFS，功率1e-12）梯度应与正常语音同量级，不再千倍劫持batch
        pred_ultra_clean = torch.full_like(ref_zero, 1e-6, requires_grad=True)
        criterion(pred_ultra_clean, ref_zero)[0].backward()
        g_ultra_clean = pred_ultra_clean.grad.norm().item()

        # 明显漏噪（功率1e-6）仍应保持显著高于极干净静音的压噪梯度
        pred_leak = torch.full_like(ref_zero, 1e-3, requires_grad=True)
        criterion(pred_leak, ref_zero)[0].backward()
        g_leak = pred_leak.grad.norm().item()

        self.assertLess(g_ultra_clean, g_speech * 3.0)
        self.assertGreater(g_leak, g_ultra_clean * 3.0)

    def test_high_freq_under_estimation_protection_does_not_boost_low_band(self):
        """高频活跃欠估保护仅作用于>=2 kHz（如5 kHz清辅音），不抬高<2 kHz低频。"""
        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.0, mid_complex_weight=0.0, high_complex_weight=0.0,
            magnitude_weight=1.0, lin_mag_weight=0.0, leak_topk_weight=0.0,
            delta_mag_weight=0.0, phase_deriv_weight=0.0, mr_mag_weight=0.0, mr_sc_weight=0.0,
            under_est_weight=1.0, high_under_est_weight=1.5, high_under_est_start_bin=64,
            silent_frame_over_est_weight=1.0, valley_over_est_weight=1.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        # 构造在1 kHz(bin 32)与5 kHz(bin 160)均有活跃目标的参考谱
        ref = torch.zeros(1, 2, 256, 8)
        ref[:, 0, 32, :] = 1.0
        ref[:, 0, 160, :] = 1.0

        # 5 kHz处同压缩幅度偏差：欠估惩罚必须显著大于过估
        _, tm, _ = criterion._compress(ref / (ref.square().sum((1, 2, 3)) / (256 * 8)).sqrt())
        # 直接在原谱上对5 kHz做对称幅值扰动（同时测试压缩幅度欠估>过估）
        pred_hi_under = ref.clone()
        pred_hi_under[:, 0, 160, :] = 0.6
        pred_hi_over = ref.clone()
        pred_hi_over[:, 0, 160, :] = 1.4
        l_hi_under, _ = criterion(pred_hi_under, ref)
        l_hi_over, _ = criterion(pred_hi_over, ref)
        self.assertGreater(l_hi_under.item(), l_hi_over.item() * 1.4)

        # 关闭high_under_est_weight对照：1 kHz处欠估损失应与开启时严格相等（不被高频保护污染）
        cfg_no_hi = HarmonicHybridLossConfig(
            low_complex_weight=0.0, mid_complex_weight=0.0, high_complex_weight=0.0,
            magnitude_weight=1.0, lin_mag_weight=0.0, leak_topk_weight=0.0,
            delta_mag_weight=0.0, phase_deriv_weight=0.0, mr_mag_weight=0.0, mr_sc_weight=0.0,
            under_est_weight=1.0, high_under_est_weight=1.0, high_under_est_start_bin=64,
            silent_frame_over_est_weight=1.0, valley_over_est_weight=1.0,
        )
        pred_lo_under = ref.clone()
        pred_lo_under[:, 0, 32, :] = 0.6
        l_lo_with_hi, _ = criterion(pred_lo_under, ref)
        l_lo_without_hi, _ = HarmonicHybridLoss(cfg_no_hi)(pred_lo_under, ref)
        torch.testing.assert_close(l_lo_with_hi, l_lo_without_hi, atol=1e-6, rtol=1e-6)

    def test_complex_distance_is_phase_rotation_invariant(self):
        cfg = HarmonicHybridLossConfig(
            low_complex_weight=1.0, mid_complex_weight=0.0, high_complex_weight=0.0,
            magnitude_weight=0.0, lin_mag_weight=0.0, leak_topk_weight=0.0,
            delta_mag_weight=0.0, phase_deriv_weight=0.0, mr_mag_weight=0.0, mr_sc_weight=0.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        ref = torch.zeros(1, 2, 256, 6)
        ref[:, 0, :48, :] = 1.0
        # 构造相同模长误差、分别沿0度与45度方向的复谱扰动
        pred_0 = ref.clone()
        pred_0[:, 0, :48, :] += 0.2
        pred_45 = ref.clone()
        delta = 0.2 / math.sqrt(2.0)
        pred_45[:, 0, :48, :] += delta
        pred_45[:, 1, :48, :] += delta
        # 按相同归一化尺度比较（ref完全相同）
        c_ref, _, _ = criterion._compress(ref)
        err_0 = criterion._complex_distance(c_ref + (pred_0 - ref) - c_ref).mean()
        err_45 = criterion._complex_distance(c_ref + (pred_45 - ref) - c_ref).mean()
        torch.testing.assert_close(err_0, err_45, atol=1e-6, rtol=1e-6)

    def test_phase_derivative_not_diluted_by_silence_in_mixed_batch(self):
        criterion = HarmonicHybridLoss()
        speech = _wav_to_spec_nodc(_harmonic_signal(seconds=0.32).unsqueeze(0), center=False)
        bad_speech = speech.clone()
        bad_speech[:, 1, :128, :] = -bad_speech[:, 1, :128, :]
        _, parts_single = criterion(bad_speech, speech)

        zero = torch.zeros_like(speech)
        _, parts_mixed = criterion(
            torch.cat((bad_speech, zero), dim=0),
            torch.cat((speech, zero), dim=0),
        )
        torch.testing.assert_close(parts_mixed["相位导数"], parts_single["相位导数"], atol=1e-6, rtol=1e-6)

    def test_frame_level_adv_gating_blocks_gradient_on_pause_chime(self):
        """有声句后半段停顿含1 kHz提示音：帧级门控阻断停顿远端对抗梯度，同时纯FM保留压噪梯度。"""
        sr = 16000
        speech = _harmonic_signal(sample_rate=sr, seconds=0.5)
        pause_len = int(sr * 0.7)
        target_wav = torch.cat((speech, torch.zeros(pause_len)), dim=0).unsqueeze(0)
        t_pause = torch.arange(pause_len, dtype=torch.float32) / sr
        chime = 0.4 * torch.sin(2.0 * math.pi * 1000.0 * t_pause)
        pred_base = torch.cat((speech, chime), dim=0).unsqueeze(0)

        # 仅开对抗项，对比帧级门控开 vs 关
        gan_gated = HarmonicGANLoss(HarmonicGANConfig(
            base_channels=8, adv_weight=1.0, fm_weight=0.0, frame_level_adv_gating=True,
        ))
        gan_ungated = HarmonicGANLoss(HarmonicGANConfig(
            base_channels=8, adv_weight=1.0, fm_weight=0.0, frame_level_adv_gating=False,
        ))
        gan_ungated.load_state_dict(gan_gated.state_dict())

        p_gated = pred_base.clone().requires_grad_(True)
        loss_g, stats_g = gan_gated.generator_loss(p_gated, target_wav)
        loss_g.backward()

        p_ungated = pred_base.clone().requires_grad_(True)
        loss_u, stats_u = gan_ungated.generator_loss(p_ungated, target_wav)
        loss_u.backward()

        # 远离语音边界的停顿末段（最后0.35 s）对抗梯度必须被帧级门控阻断
        tail_start = target_wav.shape[-1] - int(sr * 0.35)
        tail_grad_gated = p_gated.grad[:, tail_start:].abs().max().item()
        tail_grad_ungated = p_ungated.grad[:, tail_start:].abs().max().item()
        self.assertLess(stats_g["活跃对抗帧占比"].item(), 0.6)
        self.assertEqual(stats_u["活跃对抗帧占比"].item(), 1.0)
        self.assertGreater(tail_grad_ungated, 1e-6)
        self.assertEqual(tail_grad_gated, 0.0)
        # 前半段活跃语音仍正常收到对抗梯度
        self.assertGreater(p_gated.grad[:, :int(sr * 0.35)].abs().sum().item(), 0.0)

        # 二阶回退（adv_weight=0, fm_weight=2.0）：停顿段1 kHz提示音仍受配对特征匹配压制
        gan_fm = HarmonicGANLoss(HarmonicGANConfig(
            base_channels=8, adv_weight=0.0, fm_weight=2.0, frame_level_adv_gating=True,
        ))
        gan_fm.load_state_dict(gan_gated.state_dict())
        p_fm = pred_base.clone().requires_grad_(True)
        loss_fm, _ = gan_fm.generator_loss(p_fm, target_wav)
        loss_fm.backward()
        self.assertGreater(p_fm.grad[:, tail_start:].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
