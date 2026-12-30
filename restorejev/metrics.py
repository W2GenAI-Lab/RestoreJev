"""Local image diagnostics. Use upstream scorers for the published benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ImageInput = Union[str, Path, Image.Image]


def _load_rgb_uint8(img: ImageInput) -> np.ndarray:
    pil = img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
    return np.asarray(pil, dtype=np.uint8)


def rgb_to_y_bt601(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image to BT.601 luminance Y channel in [16, 235] (BasicSR / 4KAgent convention)."""
    rgb_f = rgb.astype(np.float64)
    return (16.0 + (65.481 * rgb_f[..., 0] + 128.553 * rgb_f[..., 1] + 24.966 * rgb_f[..., 2]) / 255.0)


def compute_fidelity_metrics(gt: ImageInput, pred: ImageInput) -> Dict[str, float]:
    """Compute RGB and Y estimates using scikit-image with its default SSIM window."""
    gt_arr = _load_rgb_uint8(gt)
    pred_arr = _load_rgb_uint8(pred)
    if gt_arr.shape != pred_arr.shape:
        pred_arr = np.asarray(
            Image.fromarray(pred_arr).resize((gt_arr.shape[1], gt_arr.shape[0]), Image.BICUBIC),
            dtype=np.uint8,
        )

    psnr_rgb = float(peak_signal_noise_ratio(gt_arr, pred_arr, data_range=255))
    ssim_rgb = float(structural_similarity(gt_arr, pred_arr, channel_axis=2, data_range=255))

    gt_y = rgb_to_y_bt601(gt_arr)
    pred_y = rgb_to_y_bt601(pred_arr)
    psnr_y = float(peak_signal_noise_ratio(gt_y, pred_y, data_range=255.0))
    ssim_y = float(structural_similarity(gt_y, pred_y, data_range=255.0))

    return {
        "psnr_rgb": psnr_rgb,
        "ssim_rgb": ssim_rgb,
        "psnr_y": psnr_y,
        "ssim_y": ssim_y,
    }
