"""固定实值 ERB 滤波器组；高频仅作用于非负幅度特征，避免复谱窗中心反相相消。"""
import torch
from torch import nn
from torch.nn import functional as F


class ERBTransform(nn.Module):
    """4–8 kHz 高频三角 ERB 滤波压缩与展开。

    输入/输出频率轴为倒数第二维，最后一维为时间。
    analysis 每行归一化（每行和为 1），仅作用于非负逐 bin 幅度特征；
    synthesis 每行归一化（每行和为 1），用于将高频带增益平滑展开到逐 bin。
    矩阵为 buffer，不参与训练；不压缩复谱实虚部，消除标准 STFT 窗中心 (-1)^k 相消。
    """

    def __init__(self, input_freqs=256, output_freqs=160, low_bins=128,
                 sample_rate=16000, n_fft=512):
        super().__init__()
        if input_freqs != n_fft // 2 or n_fft % 2:
            raise ValueError("ERB 输入必须对应去 DC 后的完整 rFFT 频点")
        if not 0 < low_bins < output_freqs < input_freqs:
            raise ValueError("ERB 必须满足 0 < low_bins < output_freqs < input_freqs")
        self.input_freqs = input_freqs
        self.output_freqs = output_freqs
        self.low_bins = low_bins
        self.high_bins = input_freqs - low_bins
        self.high_bands = output_freqs - low_bins
        if self.high_bands < 2:
            raise ValueError("高频 ERB 至少需要两个频带")
        # 去 DC 后数组第 0 位是 FFT bin 1。默认 low_bins=128 对应末点 4000 Hz。
        hz = torch.arange(low_bins + 1, input_freqs + 1, dtype=torch.float64) * sample_rate / n_fft
        erb = 21.4 * torch.log10(1 + 0.00437 * hz)
        centers = torch.linspace(erb[0], erb[-1], self.high_bands, dtype=torch.float64)
        step = centers[1] - centers[0]
        triangles = (1 - (erb[None, :] - centers[:, None]).abs() / step).clamp_min(0)
        if (triangles.sum(1) == 0).any() or (triangles.sum(0) == 0).any():
            raise ValueError("ERB 存在无覆盖频点或空频带，请减小频带数")
        analysis = triangles / triangles.sum(1, keepdim=True)
        synthesis = triangles.T / triangles.sum(0)[:, None]
        self.register_buffer("analysis_matrix", analysis.float())
        self.register_buffer("synthesis_matrix", synthesis.float())

    def encode_high(self, high_mag):
        """将 4–8 kHz 非负幅度 [..., high_bins, T] 压缩为 [..., high_bands, T]。

        训练与单帧部署共用此实现；T=1 时走零转置 opt1 路径。
        """
        if high_mag.shape[-2] != self.high_bins:
            raise ValueError(f"高频幅度输入频点数应为 {self.high_bins}，收到 {high_mag.shape[-2]}")
        lead, bins, frames = high_mag.shape[:-2], high_mag.shape[-2], high_mag.shape[-1]
        if frames == 1:
            return F.linear(high_mag.reshape(-1, bins), self.analysis_matrix).reshape(*lead, self.high_bands, 1)
        flat = high_mag.transpose(-1, -2).reshape(-1, bins)
        out = F.linear(flat, self.analysis_matrix).reshape(*lead, frames, self.high_bands)
        return out.transpose(-1, -2)

    def decode_high(self, band_val):
        """将 4–8 kHz 带级增益/包络 [..., high_bands, T] 展开为 [..., high_bins, T]。"""
        if band_val.shape[-2] != self.high_bands:
            raise ValueError(f"高频带数应为 {self.high_bands}，收到 {band_val.shape[-2]}")
        lead, bands, frames = band_val.shape[:-2], band_val.shape[-2], band_val.shape[-1]
        if frames == 1:
            return F.linear(band_val.reshape(-1, bands), self.synthesis_matrix).reshape(*lead, self.high_bins, 1)
        flat = band_val.transpose(-1, -2).reshape(-1, bands)
        out = F.linear(flat, self.synthesis_matrix).reshape(*lead, frames, self.high_bins)
        return out.transpose(-1, -2)

    def forward(self, high_mag):
        return self.encode_high(high_mag)
