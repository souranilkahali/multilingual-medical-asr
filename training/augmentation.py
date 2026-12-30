"""
SpecAugment-style augmentation and Gaussian noise on Whisper log-mel features.
Expected input shape: [B, n_mels, time] (e.g. B x 80 x 3000).
"""
from __future__ import annotations

import os
import torch

# Defaults (override via env)
TIME_MASK_MAX = int(os.environ.get("WHISPER_TIME_MASK_MAX", "10"))
FREQ_MASK_MAX = int(os.environ.get("WHISPER_FREQ_MASK_MAX", "8"))
NOISE_SCALE = float(os.environ.get("WHISPER_AUG_NOISE_SCALE", "0.005"))


def _random_time_mask(x: torch.Tensor, max_width: int) -> torch.Tensor:
    """x: [B, C, T]"""
    if max_width <= 0 or x.size(-1) < 2:
        return x
    b, c, t = x.shape
    out = x.clone()
    for i in range(b):
        w = torch.randint(1, min(max_width, t) + 1, (1,)).item()
        start = torch.randint(0, max(1, t - w + 1), (1,)).item()
        out[i, :, start : start + w] = 0.0
    return out


def _random_freq_mask(x: torch.Tensor, max_width: int) -> torch.Tensor:
    """x: [B, C, T]"""
    if max_width <= 0 or x.size(-2) < 2:
        return x
    b, c, t = x.shape
    out = x.clone()
    for i in range(b):
        w = torch.randint(1, min(max_width, c) + 1, (1,)).item()
        start = torch.randint(0, max(1, c - w + 1), (1,)).item()
        out[i, start : start + w, :] = 0.0
    return out


def apply_augmentation(
    input_features: torch.Tensor,
    spec_augment: bool = True,
    noise: bool = True,
    training: bool = True,
    noise_scale: float | None = None,
) -> torch.Tensor:
    """
    Apply augmentation in-place on a batch tensor of log-mel features.

    Args:
        input_features: Float tensor [B, n_mels, time]
        spec_augment: Apply time + frequency masking
        noise: Add Gaussian noise
        training: If False, return input unchanged
        noise_scale: Override default Gaussian std (relative to signal scale)
    """
    if not training:
        return input_features
    x = input_features
    if x.dim() != 3:
        return x
    if spec_augment:
        x = _random_time_mask(x, TIME_MASK_MAX)
        x = _random_freq_mask(x, FREQ_MASK_MAX)
    if noise:
        scale = noise_scale if noise_scale is not None else NOISE_SCALE
        x = x + scale * torch.randn_like(x)
    return x
