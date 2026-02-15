# Copyright 2025 ASLP Lab and Xiaomi Inc. All Rights Reserved.
# Enhancement: Dynamic CFG ramp for flow matching ODE

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class DynamicCFGConfig:
    """Config for dynamic CFG ramping over ODE trajectory."""

    enable_dynamic_cfg: bool = False
    cfg_strength: float = 4.5
    cfg_start: float = 1.0
    cfg_end: float = 6.0
    ramp_type: str = "cosine"

    def validate(self) -> "DynamicCFGConfig":
        assert self.cfg_start >= 0
        assert self.cfg_end >= 0
        assert self.ramp_type in ("linear", "cosine", "sigmoid")
        return self


def get_dynamic_cfg_scale(t: float, config: DynamicCFGConfig) -> float:
    """
    CFG scale at ODE time t in [0, 1].
    t=0 is noisy (start), t=1 is clean (end).
    """
    if not config.enable_dynamic_cfg:
        return config.cfg_strength

    s, e = config.cfg_start, config.cfg_end

    if config.ramp_type == "linear":
        return s + (e - s) * t
    if config.ramp_type == "cosine":
        return s + (e - s) * (1 - math.cos(t * math.pi)) / 2
    if config.ramp_type == "sigmoid":
        k = 10.0
        sig = 1.0 / (1.0 + math.exp(-k * (t - 0.5)))
        return s + (e - s) * sig

    return config.cfg_strength
