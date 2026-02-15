# Copyright 2025 ASLP Lab and Xiaomi Inc. All Rights Reserved.
# Enhancement: DSP post-processing pipeline (NumPy only, conservative defaults)

import math
from typing import Tuple

import numpy as np

from .config import PostProcessConfig


def estimate_pitch(
    audio: np.ndarray,
    sr: int,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate F0 contour via autocorrelation. Returns (f0, voiced_flags)."""
    num_frames = 1 + (len(audio) - frame_length) // hop_length
    f0 = np.zeros(num_frames, dtype=np.float32)
    voiced = np.zeros(num_frames, dtype=bool)

    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start : start + frame_length].copy()
        window = np.hanning(len(frame))
        frame = frame * window

        corr = np.correlate(frame, frame, mode="full")
        corr = corr[len(corr) // 2 :]

        min_lag = max(1, sr // 800)
        max_lag = min(len(corr) - 1, sr // 50)

        if max_lag <= min_lag:
            continue

        search = corr[min_lag : max_lag + 1]
        if len(search) == 0:
            continue

        peak_val = np.max(search)
        if peak_val > 0.3 * corr[0] and corr[0] > 0:
            peak_idx = np.argmax(search) + min_lag
            f0[i] = sr / peak_idx
            voiced[i] = True

    return f0, voiced


def apply_pitch_shift_psola(
    audio: np.ndarray,
    sr: int,
    cents_per_frame: np.ndarray,
    hop_length: int = 512,
) -> np.ndarray:
    """Apply time-varying pitch shift via overlap-add PSOLA."""
    frame_length = hop_length * 4
    output = np.zeros_like(audio)
    envelope = np.zeros_like(audio)
    window = np.hanning(frame_length)

    for i, cents in enumerate(cents_per_frame):
        start = i * hop_length
        end = min(start + frame_length, len(audio))
        if end <= start:
            continue

        actual_len = end - start
        win = window[:actual_len]

        if abs(cents) < 1.0:
            output[start:end] += audio[start:end] * win
            envelope[start:end] += win**2
            continue

        ratio = 2 ** (cents / 1200.0)
        frame = audio[start:end]
        new_length = max(2, int(len(frame) / ratio))
        indices = np.linspace(0, len(frame) - 1, new_length)
        resampled = np.interp(indices, np.arange(len(frame)), frame)

        if len(resampled) >= actual_len:
            output[start:end] += resampled[:actual_len] * win
        else:
            padded = np.pad(resampled, (0, actual_len - len(resampled)))
            output[start:end] += padded * win

        envelope[start:end] += win**2

    envelope = np.maximum(envelope, 1e-8)
    output = output / envelope
    return output


def stabilize_pitch(
    audio: np.ndarray, sr: int, config: PostProcessConfig
) -> np.ndarray:
    """Pitch stabilization: F0 estimate, median filter, optional snap, PSOLA."""
    if not config.enable_pitch_correction:
        return audio

    hop_length = 512
    f0, voiced = estimate_pitch(audio, sr)

    kernel = config.pitch_median_filter_size
    f0_smooth = np.copy(f0)
    for i in range(len(f0)):
        lo = max(0, i - kernel // 2)
        hi = min(len(f0), i + kernel // 2 + 1)
        voiced_vals = f0[lo:hi][voiced[lo:hi]]
        if len(voiced_vals) > 0:
            f0_smooth[i] = np.median(voiced_vals)

    if config.snap_to_scale:
        ref = config.pitch_reference_hz
        for i in range(len(f0_smooth)):
            if voiced[i] and f0_smooth[i] > 0:
                semitones = 12 * np.log2(f0_smooth[i] / ref + 1e-10)
                snapped_st = round(semitones)
                f0_smooth[i] = ref * (2 ** (snapped_st / 12))

    correction_cents = np.zeros_like(f0)
    for i in range(len(f0)):
        if voiced[i] and f0[i] > 0 and f0_smooth[i] > 0:
            ratio = f0_smooth[i] / f0[i]
            cents = 1200 * np.log2(ratio + 1e-10)
            correction_cents[i] = cents * config.pitch_correction_strength

    return apply_pitch_shift_psola(audio, sr, correction_cents, hop_length)


def detect_beats(
    audio: np.ndarray, sr: int, config: PostProcessConfig
) -> Tuple[np.ndarray, float]:
    """Detect beat times and tempo. Returns (beat_times, tempo)."""
    hop = 512
    n_fft = 2048
    num_frames = 1 + (len(audio) - n_fft) // hop

    onset_env = np.zeros(num_frames)
    prev_spec = None

    for i in range(num_frames):
        start = i * hop
        frame = audio[start : start + n_fft] * np.hanning(n_fft)
        spec = np.abs(np.fft.rfft(frame))
        if prev_spec is not None:
            onset_env[i] = np.sum(np.maximum(spec - prev_spec, 0))
        prev_spec = spec

    max_env = np.max(onset_env)
    if max_env > 0:
        onset_env = onset_env / max_env

    min_bpm, max_bpm = config.tempo_range
    min_lag = max(1, int(60 * sr / (max_bpm * hop)))
    max_lag = min(len(onset_env) - 1, int(60 * sr / (min_bpm * hop)))

    if max_lag <= min_lag:
        return np.array([0.0]), 120.0

    corr = np.correlate(onset_env, onset_env, mode="full")
    corr = corr[len(corr) // 2 :]
    search = corr[min_lag : max_lag + 1]
    if len(search) > 0:
        best_lag = np.argmax(search) + min_lag
        tempo = 60 * sr / (best_lag * hop)
    else:
        tempo = 120.0

    beat_interval_frames = max(1, int(60 / tempo * sr / hop))
    beat_frames = []
    search_radius = max(1, beat_interval_frames // 8)
    i = 0
    while i < len(onset_env):
        window_start = max(0, i - search_radius)
        window_end = min(len(onset_env), i + search_radius + 1)
        local_peak = window_start + np.argmax(onset_env[window_start:window_end])
        if (
            len(beat_frames) == 0
            or (local_peak - beat_frames[-1]) >= beat_interval_frames * 0.7
        ):
            beat_frames.append(local_peak)
            i = local_peak + int(beat_interval_frames * 0.8)
        else:
            i += search_radius

    beat_times = np.array(beat_frames) * hop / sr
    return beat_times, tempo


def time_stretch_wsola(
    audio: np.ndarray,
    sr: int,
    source_markers: np.ndarray,
    target_markers: np.ndarray,
) -> np.ndarray:
    """WSOLA time stretching to move source_markers to target_markers."""
    if len(source_markers) < 2 or len(target_markers) < 2:
        return audio

    source_samples = (source_markers * sr).astype(int)
    target_samples = (target_markers * sr).astype(int)

    ratio = target_markers[-1] / (source_markers[-1] + 1e-8)
    output_length = int(len(audio) * ratio)
    output = np.zeros(output_length, dtype=np.float32)

    for i in range(len(source_samples) - 1):
        src_start = max(0, source_samples[i])
        src_end = min(len(audio), source_samples[i + 1])
        tgt_start = max(0, target_samples[i])
        tgt_end = min(output_length, target_samples[i + 1])

        src_segment = audio[src_start:src_end]
        tgt_length = tgt_end - tgt_start

        if tgt_length <= 0 or len(src_segment) == 0:
            continue

        indices = np.linspace(0, len(src_segment) - 1, tgt_length)
        resampled = np.interp(indices, np.arange(len(src_segment)), src_segment)

        if tgt_end <= len(output):
            output[tgt_start:tgt_end] = resampled

    return output


def align_to_beat_grid(
    audio: np.ndarray, sr: int, config: PostProcessConfig
) -> np.ndarray:
    """Warp audio so beats align to a quantized grid."""
    if not config.enable_beat_alignment:
        return audio

    beat_times, tempo = detect_beats(audio, sr, config)
    if len(beat_times) < 3:
        return audio

    beat_interval = 60.0 / tempo
    ideal_beats = np.arange(
        beat_times[0], beat_times[-1] + beat_interval, beat_interval
    )

    n = min(len(beat_times), len(ideal_beats))
    detected = beat_times[:n]
    ideal = ideal_beats[:n]

    strength = config.beat_warp_strength
    target_times = detected + strength * (ideal - detected)

    return time_stretch_wsola(audio, sr, detected, target_times)


def enhance_harmonics(
    audio: np.ndarray, sr: int, config: PostProcessConfig
) -> np.ndarray:
    """Boost harmonic content via STFT spectral peak detection."""
    if not config.enable_harmonic_enhancement:
        return audio

    n_fft = 4096
    hop = n_fft // 4
    window = np.hanning(n_fft)
    boost_linear = 10 ** (config.harmonic_boost_db / 20.0)

    num_frames = 1 + (len(audio) - n_fft) // hop
    if num_frames <= 0:
        return audio

    stft = np.zeros((n_fft // 2 + 1, num_frames), dtype=complex)
    for i in range(num_frames):
        start = i * hop
        frame = audio[start : start + n_fft] * window
        stft[:, i] = np.fft.rfft(frame)

    magnitude = np.abs(stft)
    phase = np.angle(stft)

    for i in range(num_frames):
        mag = magnitude[:, i]
        peaks = []
        for k in range(2, len(mag) - 2):
            if (
                mag[k] > mag[k - 1]
                and mag[k] > mag[k + 1]
                and mag[k] > mag[k - 2]
                and mag[k] > mag[k + 2]
            ):
                peaks.append(k)

        if len(peaks) < 2:
            continue

        peak_mags = [mag[p] for p in peaks]
        threshold = max(peak_mags) * 0.1
        fund_candidates = [p for p, m in zip(peaks, peak_mags) if m > threshold]

        if not fund_candidates:
            continue

        f0_bin = fund_candidates[0]
        w = config.spectral_smoothing_window

        for h in range(1, config.harmonic_orders + 1):
            target_bin = f0_bin * h
            if target_bin >= len(mag):
                break

            lo = max(0, target_bin - w)
            hi = min(len(mag), target_bin + w + 1)

            for b in range(lo, hi):
                dist = abs(b - target_bin)
                sigma = max(w / 2, 1)
                gain = 1.0 + (boost_linear - 1.0) * math.exp(-0.5 * (dist / sigma) ** 2)
                magnitude[b, i] *= gain

    enhanced_stft = magnitude * np.exp(1j * phase)
    output = np.zeros(len(audio), dtype=np.float32)
    norm = np.zeros(len(audio), dtype=np.float32)

    for i in range(num_frames):
        start = i * hop
        frame = np.fft.irfft(enhanced_stft[:, i]).real * window
        end = min(start + n_fft, len(output))
        actual = end - start
        output[start:end] += frame[:actual]
        norm[start:end] += window[:actual] ** 2

    norm = np.maximum(norm, 1e-8)
    output = output / norm
    return output


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Simplified ITU-R BS.1770 integrated LUFS."""
    weighted = audio.copy()
    block_size = int(0.4 * sr)
    hop_size = int(0.1 * sr)

    block_powers = []
    for i in range(0, max(1, len(weighted) - block_size), hop_size):
        block = weighted[i : i + block_size]
        power = np.mean(block**2)
        if power > 0:
            block_powers.append(power)

    if not block_powers:
        return -70.0

    abs_gate = 10 ** ((-70 + 0.691) / 10)
    gated = [p for p in block_powers if p > abs_gate]
    if not gated:
        return -70.0

    ungated_mean = np.mean(gated)
    rel_gate = ungated_mean * 10 ** (-10 / 10)
    final = [p for p in gated if p > rel_gate]
    if not final:
        return -70.0

    lufs = -0.691 + 10 * np.log10(np.mean(final) + 1e-10)
    return lufs


def normalize_loudness(
    audio: np.ndarray, sr: int, config: PostProcessConfig
) -> np.ndarray:
    """Normalize to target LUFS with true-peak limiting."""
    if not config.enable_loudness_norm:
        return audio

    current_lufs = measure_lufs(audio, sr)
    if current_lufs < -60.0:
        return audio

    gain_db = config.target_lufs - current_lufs
    gain_linear = 10 ** (gain_db / 20.0)
    normalized = audio * gain_linear

    peak = np.max(np.abs(normalized))
    peak_limit = 10 ** (config.true_peak_limit_dbfs / 20.0)
    if peak > peak_limit:
        normalized = normalized * (peak_limit / peak)

    return normalized


def run_postprocessing(
    audio: np.ndarray,
    sr: int,
    config: PostProcessConfig,
    verbose: bool = True,
) -> np.ndarray:
    """
    Run DSP post-processing pipeline. Order: pitch, beat, harmonic, loudness.
    Returns processed mono waveform (1D array).
    """
    if not config.enable_postprocessing:
        return audio

    config.validate()
    if verbose:
        print("  [postprocess] Starting pipeline...")

    if config.enable_pitch_correction:
        if verbose:
            print("    pitch stabilization...")
        audio = stabilize_pitch(audio, sr, config)

    if config.enable_beat_alignment:
        if verbose:
            print("    beat alignment...")
        audio = align_to_beat_grid(audio, sr, config)

    if config.enable_harmonic_enhancement:
        if verbose:
            print("    harmonic enhancement...")
        audio = enhance_harmonics(audio, sr, config)

    if config.enable_loudness_norm:
        if verbose:
            print("    loudness normalization...")
        audio = normalize_loudness(audio, sr, config)

    if verbose:
        print("  [postprocess] Done.")
    return audio
