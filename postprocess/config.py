# Copyright 2025 ASLP Lab and Xiaomi Inc. All Rights Reserved.
# Enhancement: DSP post-processing config (conservative defaults, all OFF by default)

from dataclasses import dataclass


@dataclass
class PostProcessConfig:
    """DSP post-processing config. All stages disabled by default."""

    sample_rate: int = 44100
    enable_postprocessing: bool = False

    # Pitch stabilization
    enable_pitch_correction: bool = False
    pitch_median_filter_size: int = 5
    pitch_correction_strength: float = 0.3
    pitch_reference_hz: float = 440.0
    snap_to_scale: bool = False

    # Beat/timing alignment
    enable_beat_alignment: bool = False
    tempo_range: tuple = (60, 200)
    beat_warp_strength: float = 0.3

    # Harmonic enhancement
    enable_harmonic_enhancement: bool = False
    harmonic_boost_db: float = 1.5
    harmonic_orders: int = 6
    spectral_smoothing_window: int = 3

    # Loudness normalization
    enable_loudness_norm: bool = False
    target_lufs: float = -14.0
    true_peak_limit_dbfs: float = -1.0

    def validate(self) -> "PostProcessConfig":
        if self.enable_pitch_correction:
            assert 0.0 <= self.pitch_correction_strength <= 1.0
            assert self.pitch_median_filter_size >= 1
        if self.enable_beat_alignment:
            assert 0.0 <= self.beat_warp_strength <= 1.0
        if self.enable_harmonic_enhancement:
            assert 0.0 <= self.harmonic_boost_db <= 6.0
        if self.enable_loudness_norm:
            assert -24.0 <= self.target_lufs <= -8.0
        return self
