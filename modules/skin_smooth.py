"""
磨皮模块 (Skin Smoothing)

频域分离 + 引导滤波，保留皮肤自然纹理。
"""

import numpy as np
import cv2
from utils.image_utils import ensure_uint8, ensure_float32, blend_images


def skin_smooth(
    image: np.ndarray,
    skin_mask: np.ndarray,
    smooth_strength: float = 40,
    detail_preserve: float = 70,
) -> np.ndarray:
    """
    磨皮处理

    Args:
        image: BGR image
        skin_mask: Skin region mask [0, 1]
        smooth_strength: 磨皮强度 0~100
        detail_preserve: 纹理保留度 0~100

    Returns:
        处理后的图像
    """
    if smooth_strength == 0:
        return image.copy()

    strength = smooth_strength / 100.0
    detail = detail_preserve / 100.0

    # Method: Frequency separation (low + high) with selective high-frequency filtering
    result = _frequency_separation_smooth(image, skin_mask, strength, detail)

    return ensure_uint8(result)


def _frequency_separation_smooth(
    image: np.ndarray,
    skin_mask: np.ndarray,
    strength: float,
    detail_preserve: float,
) -> np.ndarray:
    """
    频域分离磨皮：
    1. 将图像分解为低频(色调) + 高频(纹理+瑕疵)
    2. 对高频层做引导滤波平滑（保留大尺度纹理，去除小尺度瑕疵）
    3. 重新合成
    """
    img_float = ensure_float32(image)

    # Step 1: Low frequency layer (Gaussian blur)
    ksize = int(5 + strength * 20)  # kernel size scales with strength
    if ksize % 2 == 0:
        ksize += 1
    sigma = ksize / 6.0

    low_freq = cv2.GaussianBlur(img_float, (ksize, ksize), sigma)

    # Step 2: High frequency layer
    high_freq = img_float - low_freq

    # Step 3: Smooth the high frequency layer with guided filter
    # Preserve large-scale texture (details), remove small-scale noise (blemishes)
    # The radius of the guided filter controls what's "large" vs "small"
    guide_radius = max(3, int(10 - detail_preserve * 8))  # smaller = more detail preserved
    eps = 0.01 + strength * 0.1

    # Apply guided filter to high-frequency layer per channel
    high_smoothed = np.zeros_like(high_freq)
    for c in range(3):
        high_smoothed[:, :, c] = cv2.ximgproc.guidedFilter(
            guide=img_float[:, :, c],
            src=high_freq[:, :, c],
            radius=guide_radius,
            eps=eps,
        )

    # Blend smoothed high-freq with original high-freq based on detail_preserve
    high_final = high_freq * detail_preserve + high_smoothed * (1 - detail_preserve)

    # Step 4: Recombine
    result_float = low_freq + high_final

    # Step 5: Apply only to skin region
    result = ensure_uint8(result_float)
    result = blend_images(image, result, skin_mask * strength)

    return result


def skin_smooth_bilateral(
    image: np.ndarray,
    skin_mask: np.ndarray,
    smooth_strength: float = 40,
) -> np.ndarray:
    """
    双边滤波磨皮（简化版备选方案）

    速度快但效果略差于频域分离法。
    """
    if smooth_strength == 0:
        return image.copy()

    strength = smooth_strength / 100.0

    # Bilateral filter parameters
    d = int(5 + strength * 15)
    if d % 2 == 0:
        d += 1
    sigma_color = 30 + strength * 50
    sigma_space = 30 + strength * 50

    # Apply bilateral filter (multiple passes for stronger effect)
    result = image.copy()
    passes = max(1, int(strength * 3))
    for _ in range(passes):
        result = cv2.bilateralFilter(result, d, sigma_color, sigma_space)

    # Blend with original using skin mask
    result = blend_images(image, result, skin_mask * strength)

    return ensure_uint8(result)
