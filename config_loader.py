# Copyright 2025 ASLP Lab and Xiaomi Inc. All Rights Reserved.
# Phase 4: YAML config loader for pipeline parameters

from pathlib import Path
from typing import Optional


def get_defaults() -> dict:
    """Default configuration matching pipeline_config.yaml."""
    return {
        "generation": {"max_secs": 210.0},
        "sampler": {
            "steps": 16,
            "cfg_strength": 2.0,
            "dynamic_cfg": False,
            "cfg_start": 1.0,
            "cfg_end": 6.0,
            "cfg_ramp": "cosine",
        },
        "instrumental": {"enabled": False},
        "postprocess": {
            "enable": False,
            "pitch": {
                "enable": False,
                "median_filter_size": 5,
                "correction_strength": 0.3,
                "reference_hz": 440.0,
                "snap_to_scale": False,
            },
            "beat": {
                "enable": False,
                "tempo_range": [60, 200],
                "warp_strength": 0.3,
            },
            "harmonic": {
                "enable": False,
                "boost_db": 1.5,
                "orders": 6,
                "smoothing_window": 3,
            },
            "loudness": {
                "enable": False,
                "target_lufs": -14.0,
                "true_peak_limit_dbfs": -1.0,
            },
        },
    }


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override values take priority."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_pipeline_config(
    config_path: Optional[str],
    cli_overrides: Optional[dict] = None,
) -> dict:
    """
    Load YAML configuration and merge with CLI overrides.
    Priority: CLI overrides > YAML values > defaults.
    """
    import yaml

    cfg = get_defaults()

    if config_path and Path(config_path).exists():
        with open(config_path, "r") as f:
            yaml_cfg = yaml.safe_load(f)
        if yaml_cfg:
            cfg = deep_merge(cfg, yaml_cfg)
        print(f"  Config loaded from: {config_path}")

    if cli_overrides:
        cfg = deep_merge(cfg, cli_overrides)

    return cfg


def build_postprocess_config_from_dict(
    cfg: dict,
    sample_rate: int,
) -> Optional["PostProcessConfig"]:
    """Build PostProcessConfig from config dict. Returns None if postprocess disabled."""
    pp = cfg.get("postprocess", {})
    if not pp.get("enable", False):
        return None

    from postprocess import PostProcessConfig

    pitch = pp.get("pitch", {})
    beat = pp.get("beat", {})
    harmonic = pp.get("harmonic", {})
    loudness = pp.get("loudness", {})

    return PostProcessConfig(
        sample_rate=sample_rate,
        enable_postprocessing=True,
        enable_pitch_correction=pitch.get("enable", False),
        pitch_median_filter_size=pitch.get("median_filter_size", 5),
        pitch_correction_strength=pitch.get("correction_strength", 0.3),
        pitch_reference_hz=pitch.get("reference_hz", 440.0),
        snap_to_scale=pitch.get("snap_to_scale", False),
        enable_beat_alignment=beat.get("enable", False),
        tempo_range=tuple(beat.get("tempo_range", [60, 200])),
        beat_warp_strength=beat.get("warp_strength", 0.3),
        enable_harmonic_enhancement=harmonic.get("enable", False),
        harmonic_boost_db=harmonic.get("boost_db", 1.5),
        harmonic_orders=harmonic.get("orders", 6),
        spectral_smoothing_window=harmonic.get("smoothing_window", 3),
        enable_loudness_norm=loudness.get("enable", False),
        target_lufs=loudness.get("target_lufs", -14.0),
        true_peak_limit_dbfs=loudness.get("true_peak_limit_dbfs", -1.0),
    )
