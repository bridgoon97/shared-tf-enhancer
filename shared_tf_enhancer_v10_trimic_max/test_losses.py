"""V9TriMic 谐波混合损失可证伪单测：FF SNR 门控、IF 传递函数不变性、STFT 自一致性与 CMVN log-Mel。"""
import math
import unittest
import torch
from .discriminators import HarmonicGANConfig, HarmonicGANLoss
from .losses import (
    HarmonicHybridLoss,
    HarmonicHybridLossConfig,
    MappingSpectralLoss,
    spec_to_waveform,
    tri_mic_s1b_loss_config,
    tri_mic_split_band_loss_config,
    tri_mic_stage1_loss_config,
)
from .model import SharedTFEnhancerV10TriMicMax
from .training import train_step, train_step_gan


def _harmonic_signal(sample_rate=16000, seconds=0.40, f0=150.0, num_harmonics=16):
    n = int(sample_rate * seconds)
    t = torch.arange(n, dtype=torch.float32) / sample_rate
    wav = torch.zeros_like(t)
    for k in range(1, num_harmonics + 1):
        wav = wav + (1.0 / k) * torch.sin(2.0 * math.pi * f0 * k * t + 0.3 * k)
    # 叠加包络调制，使 CMVN log-Mel 具备真实时变语音动态
    env = 0.3 + 0.7 * (0.5 + 0.5 * torch.sin(2.0 * math.pi * 4.5 * t))
    return wav * env


def _wav_to_spec_nodc(wav, n_fft=512, hop_length=160, win_length=480, center=False):
    win = torch.hann_window(win_length, periodic=True, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=win, center=center, return_complex=True,
    )
    nodc = spec[:, 1:, :]
    return torch.stack((nodc.real, nodc.imag), dim=1)


class TriMicLossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def test_ola_istft_reconstructs_interior(self):
        wav = _harmonic_signal().unsqueeze(0)
        win = torch.hann_window(480, periodic=True)
        spec_c = _wav_to_spec_nodc(wav, center=True)
        rec_c = spec_to_waveform(spec_c, center=True)
        full_c = torch.cat((torch.zeros_like(spec_c[:, :, :1, :]), spec_c), dim=2)
        ref_c = torch.istft(
            torch.complex(full_c[:, 0], full_c[:, 1]),
            n_fft=512, hop_length=160, win_length=480, window=win, center=True,
        )
        torch.testing.assert_close(rec_c, ref_c, atol=1e-5, rtol=1e-5)

    def test_identity_silence_and_zero_prediction_gradients_for_trimic_preset(self):
        cfg = tri_mic_stage1_loss_config()
        criterion = HarmonicHybridLoss(cfg)
        wav = _harmonic_signal(seconds=0.32).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        pred = ref.clone().requires_grad_()
        loss, parts = criterion(pred, ref, ff_noisy=ref)
        self.assertLess(loss.item(), 1e-3)
        self.assertTrue(all(torch.isfinite(v).all() for v in parts.values()))
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

        # 纯噪零目标：非零预测必须受惩罚且 CMVN_Mel / IF 干净归零无 NaN
        pred_nz = torch.full((1, 2, 256, 12), 0.2, requires_grad=True)
        zero_ref = torch.zeros_like(pred_nz)
        noisy_ff = torch.randn_like(pred_nz) * 0.5
        loss_p, parts_p = criterion(pred_nz, zero_ref, ff_noisy=noisy_ff)
        self.assertGreater(loss_p.item(), 0.0)
        self.assertEqual(parts_p["CMVN_Mel"].item(), 0.0)
        self.assertEqual(parts_p["瞬时频率IF"].item(), 0.0)
        loss_p.backward()
        self.assertTrue(torch.isfinite(pred_nz.grad).all())
        self.assertGreater((pred_nz.grad * pred_nz).sum().item(), 0.0)

    def test_ff_snr_gate_relaxes_complex_and_gd_at_low_snr_while_keeping_if_active(self):
        """FF 低信噪比时活跃区绝对复谱与 GD 应自动衰减至近零，但 IF 保持全强度不衰减。"""
        wav = _harmonic_signal(seconds=0.35, num_harmonics=25).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)

        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.35,
            mid_complex_weight=0.08,
            high_complex_weight=0.0,
            magnitude_weight=0.0,
            lin_mag_weight=0.0,
            leak_topk_weight=0.0,
            delta_mag_weight=0.0,
            mr_mag_weight=0.0,
            mr_sc_weight=0.0,
            phase_deriv_weight=0.0,
            if_weight=0.2,
            gd_weight=0.2,
            snr_gate_enabled=True,
            snr_gate_active_only=True,
            snr_gate_center_db=0.0,
            snr_gate_scale_db=3.0,
            snr_gate_apply_to_gd=True,
        )
        criterion = HarmonicHybridLoss(cfg)
        _, _, ref_pow = criterion._compress(ref / cfg.scale_floor)
        active, _, _, _ = criterion._build_activity_masks(ref_pow)
        # 仅在 0-4k 活跃语音点施加相位翻转与频域相移（模拟靠 FB 重建时的绝对相位差）
        bad = ref.clone()
        flipped = ref.clone()
        flipped[:, :, :128, 1::2] = -flipped[:, :, :128, 1::2]
        bins = torch.arange(128, dtype=ref.dtype)[None, :, None]
        rot = 0.15 * bins
        c_flip = torch.complex(flipped[:, 0, :128], flipped[:, 1, :128]) * torch.exp(1j * rot)
        flipped[:, 0, :128], flipped[:, 1, :128] = c_flip.real, c_flip.imag
        bad[:, :, :128] = torch.where(active[:, None, :128], flipped[:, :, :128], ref[:, :, :128])

        _, parts_hi = criterion(bad, ref, ff_snr_db=torch.tensor([20.0]))
        _, parts_lo = criterion(bad, ref, ff_snr_db=torch.tensor([-20.0]))

        self.assertGreater(parts_hi["FF门控均值"].item(), 0.99)
        self.assertLess(parts_lo["FF门控均值"].item(), 0.002)
        self.assertGreater(parts_hi["活跃区FF门控均值"].item(), 0.99)
        self.assertLess(parts_lo["活跃区FF门控均值"].item(), 0.002)
        # 活跃区低 SNR 时绝对复谱与 GD 应相对高 SNR 衰减超过 100 倍
        self.assertGreater(parts_hi["低频复谱"].item(), 0.05)
        self.assertLess(parts_lo["低频复谱"].item(), parts_hi["低频复谱"].item() * 0.01)
        self.assertGreater(parts_hi["群延迟GD"].item(), 0.01)
        self.assertLess(parts_lo["群延迟GD"].item(), parts_hi["群延迟GD"].item() * 0.01)
        # IF 不受 FF SNR 门控影响，低 SNR 时必须与高 SNR 逐位相等且显著大于 0
        self.assertGreater(parts_hi["瞬时频率IF"].item(), 0.1)
        self.assertAlmostEqual(parts_lo["瞬时频率IF"].item(), parts_hi["瞬时频率IF"].item(), places=6)

        # 未提供 ff_snr_db 也未提供 ff_noisy 时必须显式报错
        with self.assertRaisesRegex(ValueError, "ff_snr_db"):
            criterion(bad, ref)

    def test_active_only_gate_preserves_full_complex_suppression_on_pure_noise_and_valleys(self):
        """修复验证：纯噪段、静音帧与谐波谷底复谱门控恒为 1.0，不因 FF 低信噪比失效。"""
        base_kwargs = dict(
            low_complex_weight=0.35,
            mid_complex_weight=0.08,
            high_complex_weight=0.0,
            magnitude_weight=0.0,
            lin_mag_weight=0.0,
            leak_topk_weight=0.0,
            delta_mag_weight=0.0,
            mr_mag_weight=0.0,
            mr_sc_weight=0.0,
            phase_deriv_weight=0.0,
            if_weight=0.0,
            gd_weight=0.0,
            snr_gate_center_db=0.0,
            snr_gate_scale_db=3.0,
        )
        crit_ungated = HarmonicHybridLoss(HarmonicHybridLossConfig(snr_gate_enabled=False, **base_kwargs))
        crit_fixed = HarmonicHybridLoss(
            HarmonicHybridLossConfig(snr_gate_enabled=True, snr_gate_active_only=True, **base_kwargs)
        )
        crit_legacy = HarmonicHybridLoss(
            HarmonicHybridLossConfig(snr_gate_enabled=True, snr_gate_active_only=False, **base_kwargs)
        )

        # 1) 纯噪零目标：新门控下 lc_low 与未门控逐位一致，旧门控则会衰减到接近 0
        pred_pure = torch.full((1, 2, 256, 12), 0.2)
        zero_ref = torch.zeros_like(pred_pure)
        noisy_ff = torch.randn_like(pred_pure) * 0.5
        _, p_ungated = crit_ungated(pred_pure, zero_ref)
        _, p_fixed = crit_fixed(pred_pure, zero_ref, ff_noisy=noisy_ff)
        _, p_legacy = crit_legacy(pred_pure, zero_ref, ff_noisy=noisy_ff)
        self.assertAlmostEqual(p_fixed["复谱门控均值"].item(), 1.0, places=6)
        self.assertAlmostEqual(p_fixed["低频复谱"].item(), p_ungated["低频复谱"].item(), places=6)
        self.assertGreater(p_fixed["低频复谱"].item(), p_legacy["低频复谱"].item() * 100.0)

        # 2) 有声帧内谐波谷底漏噪：即使 FF=-20 dB，谷底复谱压噪仍与未门控完全一致
        wav = _harmonic_signal(seconds=0.35).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        _, _, ref_pow = crit_fixed._compress(ref / crit_fixed.config.scale_floor)
        active, _, valley_bin, _ = crit_fixed._build_activity_masks(ref_pow)
        self.assertTrue(bool(valley_bin[:, :128].any()))
        valley_noise = torch.randn_like(ref) * 0.3 * valley_bin[:, None, :, :].to(ref.dtype)
        pred_valley_leak = ref + valley_noise
        _, pv_ungated = crit_ungated(pred_valley_leak, ref)
        _, pv_fixed = crit_fixed(pred_valley_leak, ref, ff_snr_db=torch.tensor([-20.0]))
        _, pv_legacy = crit_legacy(pred_valley_leak, ref, ff_snr_db=torch.tensor([-20.0]))
        self.assertAlmostEqual(pv_fixed["低频复谱"].item(), pv_ungated["低频复谱"].item(), places=6)
        self.assertGreater(pv_fixed["低频复谱"].item(), pv_legacy["低频复谱"].item() * 100.0)

        # 3) 稀疏干净 0-4k 谐波语音（+40 dB）：活跃区FF门控均值接近 1.0，不被静音/谷底拖低
        wav_full = _harmonic_signal(seconds=0.35, num_harmonics=25).unsqueeze(0)
        ref_full = _wav_to_spec_nodc(wav_full, center=False)
        clean_ff = ref_full + torch.randn_like(ref_full) * (ref_full.std() * 0.005)
        _, p_clean = crit_fixed(ref_full, ref_full, ff_noisy=clean_ff)
        self.assertGreater(p_clean["活跃区FF门控均值"].item(), 0.95)
        self.assertGreater(p_clean["复谱门控均值"].item(), 0.98)

    def test_tri_mic_s1b_preset_matches_s1b_core_and_disables_diluters(self):
        cfg = tri_mic_s1b_loss_config()
        self.assertEqual(cfg, tri_mic_stage1_loss_config())
        self.assertAlmostEqual(cfg.low_complex_weight, 0.35)
        self.assertAlmostEqual(cfg.mid_complex_weight, 0.08)
        self.assertAlmostEqual(cfg.high_complex_weight, 0.0)
        self.assertAlmostEqual(cfg.magnitude_weight, 0.7)
        self.assertAlmostEqual(cfg.harmonic_band_weight, 1.5)
        self.assertAlmostEqual(cfg.mr_mag_weight, 0.6)
        self.assertAlmostEqual(cfg.if_weight, 0.15)
        self.assertAlmostEqual(cfg.gd_weight, 0.03)
        self.assertTrue(cfg.snr_gate_enabled)
        self.assertTrue(cfg.snr_gate_active_only)
        self.assertAlmostEqual(cfg.snr_gate_center_db, 0.0)
        self.assertAlmostEqual(cfg.snr_gate_scale_db, 3.0)
        self.assertAlmostEqual(cfg.stft_consistency_weight, 0.0)
        self.assertAlmostEqual(cfg.cmvn_mel_weight, 0.0)
        self.assertAlmostEqual(cfg.lin_mag_weight, 0.0)
        self.assertAlmostEqual(cfg.mr_sc_weight, 0.0)
        self.assertAlmostEqual(cfg.delta_mag_weight, 0.0)
        self.assertAlmostEqual(cfg.leak_topk_weight, 0.0)
        self.assertAlmostEqual(cfg.high_band_weight, 1.0)
        self.assertAlmostEqual(cfg.high_under_est_weight, 1.0)
        self.assertAlmostEqual(cfg.silent_frame_over_est_weight, 1.0)

    def test_ff_noisy_auto_snr_estimation_distinguishes_clean_and_windy_ff(self):
        # 构造宽带全频段活跃目标谱，测试 256 频点自动 SNR 估计
        ref = torch.randn(1, 2, 256, 20)
        criterion = HarmonicHybridLoss(tri_mic_stage1_loss_config())
        clean_ff = ref + torch.randn_like(ref) * 1e-3
        windy_ff = ref + torch.randn_like(ref) * 20.0
        _, p_clean = criterion(ref, ref, ff_noisy=clean_ff)
        _, p_wind = criterion(ref, ref, ff_noisy=windy_ff)
        self.assertGreater(p_clean["FF门控均值"].item(), 0.99)
        self.assertLess(p_wind["FF门控均值"].item(), 0.01)

    def test_if_is_invariant_to_arbitrary_time_invariant_channel_transfer_function(self):
        """给目标乘上随频率变化的复数传递函数 H(f)（模拟 FB 耳道响应与群延迟）：IF 误差严格为 0，GD 显著非零。"""
        wav = _harmonic_signal(seconds=0.35).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        bins = torch.arange(256, dtype=ref.dtype)
        amp = (0.5 + 1.5 * torch.sin(0.05 * bins).abs())[None, :, None]
        # 约 8 采样点（0.5 ms）等效群延迟 + 非线性耳道腔体相位扭曲
        phi = (2.0 * math.pi * 8.0 * bins / 512.0 + 1.2 * torch.sin(0.1 * bins))[None, :, None]
        ref_c = torch.complex(ref[:, 0], ref[:, 1])
        fb_like_c = ref_c * amp * torch.exp(1j * phi)
        fb_like = torch.stack((fb_like_c.real, fb_like_c.imag), dim=1)

        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.0,
            mid_complex_weight=0.0,
            high_complex_weight=0.0,
            magnitude_weight=0.0,
            lin_mag_weight=0.0,
            leak_topk_weight=0.0,
            delta_mag_weight=0.0,
            mr_mag_weight=0.0,
            mr_sc_weight=0.0,
            phase_deriv_weight=0.0,
            if_weight=1.0,
            gd_weight=1.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        _, parts = criterion(fb_like, ref)
        self.assertLess(parts["瞬时频率IF"].item(), 1e-6)
        self.assertGreater(parts["群延迟GD"].item(), 0.005)

    def test_stft_self_consistency_catches_phase_jumps_with_identical_magnitude(self):
        wav = _harmonic_signal(seconds=0.40).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        bad = ref.clone()
        bad[:, :, :128, 1::2] = -bad[:, :, :128, 1::2]

        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.0,
            mid_complex_weight=0.0,
            high_complex_weight=0.0,
            magnitude_weight=0.0,
            lin_mag_weight=0.0,
            leak_topk_weight=0.0,
            delta_mag_weight=0.0,
            phase_deriv_weight=0.0,
            mr_mag_weight=0.0,
            mr_sc_weight=0.0,
            stft_consistency_weight=1.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        loss_good, _ = criterion(ref, ref)
        loss_bad, _ = criterion(bad, ref)
        self.assertLess(loss_good.item(), 5e-4)
        self.assertGreater(loss_bad.item(), 0.05)

    def test_cmvn_mel_tolerates_constant_eq_tilt_but_catches_temporal_distortion(self):
        """常数平滑佩戴 EQ 偏移不触发 CMVN_Mel 大误差，但抹平时变语谱调制会显著拉高 CMVN_Mel。"""
        wav = _harmonic_signal(seconds=0.50).unsqueeze(0)
        ref = _wav_to_spec_nodc(wav, center=False)
        # 构造 +4 dB 平滑高频抬升（模拟佩戴 EQ 差异）
        bins = torch.linspace(0.0, 1.0, 256)[None, None, :, None]
        eq_gain = 10.0 ** ((4.0 * bins) / 20.0)
        eq_tilted = ref * eq_gain

        # 构造时变动态被抹平的语音（每帧替换成时间平均幅度，保留相位）
        ref_mag = torch.sqrt(ref.square().sum(1, keepdim=True) + 1e-8)
        mean_mag = ref_mag.mean(dim=-1, keepdim=True)
        flat_mod = ref * (mean_mag / ref_mag)

        cfg = HarmonicHybridLossConfig(
            low_complex_weight=0.0,
            mid_complex_weight=0.0,
            high_complex_weight=0.0,
            magnitude_weight=0.0,
            lin_mag_weight=0.0,
            leak_topk_weight=0.0,
            delta_mag_weight=0.0,
            phase_deriv_weight=0.0,
            mr_mag_weight=0.0,
            mr_sc_weight=0.0,
            cmvn_mel_weight=1.0,
        )
        criterion = HarmonicHybridLoss(cfg)
        l_eq, _ = criterion(eq_tilted, ref)
        l_flat, _ = criterion(flat_mod, ref)
        self.assertLess(l_eq.item(), 0.02)
        self.assertGreater(l_flat.item(), 0.3)
        self.assertGreater(l_flat.item(), l_eq.item() * 15.0)

    def test_split_band_supervises_low_from_fb_and_high_from_ff_without_crossover_artifact(self):
        """分频段双目标：0-3.5k 严格对齐 S_FB，4.5-8k 严格对齐 S_FF，过渡带平滑无相消。"""
        wav_low = _harmonic_signal(seconds=0.40, f0=160.0, num_harmonics=20).unsqueeze(0)  # <= 3.2 kHz
        t = torch.arange(wav_low.shape[-1], dtype=torch.float32) / 16000.0
        wav_high = (0.3 * torch.sin(2.0 * math.pi * 5500.0 * t) + 0.25 * torch.sin(2.0 * math.pi * 6800.0 * t)).unsqueeze(0)
        # S_FB：低频饱满、高频衰减 -26 dB；S_FF：低频反相且幅度减半、高频饱满
        s_fb = _wav_to_spec_nodc(wav_low + 0.05 * wav_high, center=False)
        s_ff = _wav_to_spec_nodc(-0.5 * wav_low + wav_high, center=False)
        pred_ideal = _wav_to_spec_nodc(wav_low + wav_high, center=False)

        cfg = tri_mic_split_band_loss_config()
        criterion = HarmonicHybridLoss(cfg)
        l_ideal, p_ideal = criterion(pred_ideal, s_fb, target_high=s_ff, gate_noisy=s_fb)
        l_only_fb, p_only_fb = criterion(s_fb, s_fb, target_high=s_ff, gate_noisy=s_fb)
        l_only_ff, p_only_ff = criterion(s_ff, s_fb, target_high=s_ff, gate_noisy=s_fb)

        # 理想组合谱（低频跟 FB、高频跟 FF）必须远优于纯 FB 或纯 FF
        self.assertLess(l_ideal.item(), 0.05)
        self.assertGreater(l_only_fb.item(), l_ideal.item() * 5.0)
        self.assertGreater(l_only_ff.item(), l_ideal.item() * 10.0)
        # 纯 FB 缺高频 -> 幅度与多分辨率幅度均显著偏高
        self.assertGreater(p_only_fb["压缩幅度"].item(), p_ideal["压缩幅度"].item() * 5.0)
        self.assertGreater(p_only_fb["多分辨率幅度"].item(), p_ideal["多分辨率幅度"].item() * 3.0)
        # 纯 FF 低频反相 -> 低频复谱显著偏高
        self.assertGreater(p_only_ff["低频复谱"].item(), 0.1)
        self.assertLess(p_ideal["低频复谱"].item(), 1e-3)

    def test_split_band_fb_gate_and_train_step_defaults_to_fb_channel(self):
        """分频段模式下 train_step 默认用通道 1（FB）计算门控：FF 强风噪时 FB 门控保持高，FB 堵孔时自动松开。"""
        wav = _harmonic_signal(seconds=0.35, num_harmonics=25).unsqueeze(0)
        s_fb = _wav_to_spec_nodc(wav, center=False)
        s_ff = s_fb * 0.9
        criterion = HarmonicHybridLoss(tri_mic_split_band_loss_config())

        # 场景 A：FF 充满强风噪，FB 完好 -> 活跃区门控应接近 1.0
        inputs_wind_ff = torch.stack((s_ff + torch.randn_like(s_ff) * 20.0, s_fb + torch.randn_like(s_fb) * 1e-3, s_fb), dim=1)
        model = SharedTFEnhancerV10TriMicMax()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        stats_wind = train_step(model, opt, criterion, inputs_wind_ff, s_fb, target_high=s_ff)
        self.assertTrue(all(math.isfinite(v) for v in stats_wind.values()))
        self.assertGreater(stats_wind["活跃区FF门控均值"], 0.95)

        # 场景 B：FB 堵孔（衰减 -30 dB + 电底噪），FF 完好 -> 活跃区门控应自动落近 0（放开 0-4k 绝对相位以便 FF 重建）
        clogged_fb = 0.03 * s_fb + torch.randn_like(s_fb) * (s_fb.std() * 2.0)
        inputs_clog_fb = torch.stack((s_ff, clogged_fb, s_fb), dim=1)
        stats_clog = train_step(model, opt, criterion, inputs_clog_fb, s_fb, target_high=s_ff)
        self.assertTrue(all(math.isfinite(v) for v in stats_clog.values()))
        self.assertLess(stats_clog["活跃区FF门控均值"], 0.05)

        # 场景 B2：FB 数字置零（0.0），FF 完好 -> 活跃区门控必须精确落近 0（不误判为 0 dB / 0.5）
        inputs_zero_fb = torch.stack((s_ff, torch.zeros_like(s_fb), s_fb), dim=1)
        stats_zero = train_step(model, opt, criterion, inputs_zero_fb, s_fb, target_high=s_ff)
        self.assertLess(stats_zero["活跃区FF门控均值"], 0.002)

        # 场景 C：纯噪双零目标 -> 复谱门控恒为 1.0
        zero = torch.zeros_like(s_fb)
        _, p_pure = criterion(torch.full_like(zero, 0.1), zero, target_high=zero, gate_noisy=torch.randn_like(zero))
        self.assertAlmostEqual(p_pure["复谱门控均值"].item(), 1.0, places=6)

    def test_train_step_gan_compatible_with_trimic_and_snr_gate(self):
        model = SharedTFEnhancerV10TriMicMax()
        opt_g = torch.optim.AdamW(model.parameters(), lr=1e-3)
        rec_loss = HarmonicHybridLoss(tri_mic_stage1_loss_config())
        gan_loss = HarmonicGANLoss(HarmonicGANConfig(periods=(2, 3), mrd_resolutions=((256, 64, 240),)))
        opt_d = torch.optim.AdamW(gan_loss.parameters(), lr=1e-3)
        x = torch.randn(2, 3, 2, 256, 12)
        target = torch.randn(2, 2, 256, 12)
        stats = train_step_gan(model, opt_g, rec_loss, gan_loss, opt_d, x, target)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        self.assertIn("FF门控均值", stats)


if __name__ == "__main__":
    unittest.main()
