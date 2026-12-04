"""V10 TriMic-Max：1.8 MB / 10 ms 上限模型（V9 三路双麦复融合 + 因果 k_t=3 卷积 + 原生 GRU）。"""
from .model import Config, FrameExport, SharedTFEnhancerV10TriMicMax, fold_bn, load_config
from .losses import (
    HarmonicHybridLoss,
    HarmonicHybridLossConfig,
    MappingSpectralLoss,
    spec_to_waveform,
    tri_mic_s1b_loss_config,
    tri_mic_split_band_hboost_loss_config,
    tri_mic_split_band_loss_config,
    tri_mic_stage1_loss_config,
)
from .augment import BlockageAugmentConfig, TriMicBlockageAugment

__all__ = [
    "Config",
    "FrameExport",
    "SharedTFEnhancerV10TriMicMax",
    "fold_bn",
    "load_config",
    "HarmonicHybridLoss",
    "HarmonicHybridLossConfig",
    "MappingSpectralLoss",
    "spec_to_waveform",
    "tri_mic_s1b_loss_config",
    "tri_mic_split_band_hboost_loss_config",
    "tri_mic_split_band_loss_config",
    "tri_mic_stage1_loss_config",
    "BlockageAugmentConfig",
    "TriMicBlockageAugment",
]
