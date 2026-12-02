"""固定实值 ERB 滤波器组；分别作用于复数谱的实部和虚部。"""
import torch
from torch import nn
from torch.nn import functional as F


class ERBTransform(nn.Module):
    """保留低频 bins，高频三角滤波压缩；重建不是数学意义的精确逆。

    输入/输出频率轴为倒数第二维，最后一维为时间。
    analysis 每行归一化；synthesis 每行归一化，保持常量高频谱。
    矩阵为 buffer，不参与训练；仅存高频矩阵，不存低频单位阵。
    """
    def __init__(self, input_freqs=256, output_freqs=144, low_bins=128,
                 sample_rate=16000, n_fft=512):
        super().__init__()
        if input_freqs != n_fft // 2 or n_fft % 2:
            raise ValueError("ERB 输入必须对应去 DC 后的完整 rFFT 频点")
        if not 0 < low_bins < output_freqs < input_freqs:
            raise ValueError("ERB 必须满足 0 < low_bins < output_freqs < input_freqs")
        self.input_freqs, self.output_freqs, self.low_bins = input_freqs, output_freqs, low_bins
        bands = output_freqs - low_bins
        if bands < 2:
            raise ValueError("高频 ERB 至少需要两个频带")
        # 去 DC 后数组第 0 位是 FFT bin 1。低频末点恰为 4000 Hz（默认配置）。
        hz = torch.arange(low_bins + 1, input_freqs + 1, dtype=torch.float64) * sample_rate / n_fft
        erb = 21.4 * torch.log10(1 + 0.00437 * hz)
        centers = torch.linspace(erb[0], erb[-1], bands, dtype=torch.float64)
        step = centers[1] - centers[0]
        triangles = (1 - (erb[None, :] - centers[:, None]).abs() / step).clamp_min(0)
        if (triangles.sum(1) == 0).any() or (triangles.sum(0) == 0).any():
            raise ValueError("ERB 存在无覆盖频点或空频带，请减小频带数")
        analysis = triangles / triangles.sum(1, keepdim=True)
        synthesis = triangles.T / triangles.sum(0)[:, None]
        self.register_buffer("analysis_matrix", analysis.float())
        self.register_buffer("synthesis_matrix", synthesis.float())

    def encode(self, x):
        """训练与部署共用这一个实现，不要在部署适配器里另写一份。

        把前导维与时间一起折进矩阵乘的 M 轴，单帧部署下得到一次
        [2M, bins] @ [bins, bands]，而不是 2M 次 1×bins。

        注：按供应商口径（矩阵乘只需 K/N 做 16 对齐，M 不需要），这个折叠
        在【算术上是中性的】——折与不折都是 2·2M·align(bins,16)·align(bands,16)。
        保留它的理由是两条路径共用一份实现；另外单次 GEMM 相比 2M 次 GEMV
        可能省调用与搬运开销，但那属于规格要求实测的项，本包未验证。
        """
        if x.shape[-2] != self.input_freqs:
            raise ValueError("ERB 输入频点数不匹配")
        low, high = x[..., :self.low_bins, :], x[..., self.low_bins:, :]
        lead, bins, frames = high.shape[:-2], high.shape[-2], high.shape[-1]
        if frames == 1:
            # 单帧部署零转置路径（opt1）：尾维为 1，直接 Reshape 为 [-1, bins] 做矩阵乘。
            out = F.linear(high.reshape(-1, bins), self.analysis_matrix).reshape(*lead, -1, 1)
            return torch.cat((low, out), dim=-2)
        flat = high.transpose(-1, -2).reshape(-1, bins)
        out = F.linear(flat, self.analysis_matrix).reshape(*lead, frames, -1)
        return torch.cat((low, out.transpose(-1, -2)), dim=-2)

    def decode(self, x):
        if x.shape[-2] != self.output_freqs:
            raise ValueError("ERB 重建输入频点数不匹配")
        low, high = x[..., :self.low_bins, :], x[..., self.low_bins:, :]
        high = F.linear(high.transpose(-1, -2), self.synthesis_matrix).transpose(-1, -2)
        return torch.cat((low, high), dim=-2)

    def forward(self, x):
        return self.encode(x)
