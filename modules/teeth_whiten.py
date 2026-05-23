"""
美牙模块 (Teeth Whitening)

LAB 色彩空间去黄 + 提亮。
"""

import numpy as np
import cv2
from utils.image_utils import ensure_uint8, blend_images, get_teeth_mask


def teeth_whiten(
    image: np.ndarray,
    landmarks_106: np.ndarray,
    whiten_strength: float = 40,
    brightness: float = 30,
    yellow_remove: float = 50,
) -> np.ndarray:
    """
    美牙处理

    Args:
        image: BGR image
        landmarks_106: 106-point face landmarks
        whiten_strength: 美白强度 0~100
        brightness: 亮度提升 0~100
        yellow_remove: 去黄强度 0~100

    Returns:
        处理后的图像
    """
    if whiten_strength == 0 and brightness == 0 and yellow_remove == 0:
        return image.copy()

    # Get teeth mask
    teeth_mask = get_teeth_mask(image, landmarks_106)

    # Check if teeth are visible
    if teeth_mask.max() < 0.01:
        return image.copy()  # No teeth visible (mouth closed)

    result = image.copy()

    # 1. Yellow removal in LAB space
    if yellow_remove > 0:
        result = _remove_yellow(result, teeth_mask, yellow_remove / 100.0)

    # 2. Brightness boost
    if brightness > 0:
        result = _boost_teeth_brightness(result, teeth_mask, brightness / 100.0)

    # 3. Overall whiteness
    if whiten_strength > 0:
        result = _whiten_teeth(result, teeth_mask, whiten_strength / 100.0)

    return ensure_uint8(result)


def _remove_yellow(image: np.ndarray, teeth_mask: np.ndarray, strength: float) -> np.ndarray:
    """去黄：在 LAB 空间减少 b 通道（黄-蓝轴）值。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    # b channel: positive = yellow, negative = blue
    # Reduce yellow by pulling b toward 128 (neutral)
    b = lab[:, :, 2].astype(np.float32)
    lab[:, :, 2] = 128 + (b - 128) * (1 - strength * 0.8)

    # Also reduce a slightly (remove redness)
    a = lab[:, :, 1].astype(np.float32)
    lab[:, :, 1] = 128 + (a - 128) * (1 - strength * 0.3)

    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Apply only to teeth area
    return blend_images(image, result, teeth_mask)


def _boost_teeth_brightness(image: np.ndarray, teeth_mask: np.ndarray, strength: float) -> np.ndarray:
    """牙齿提亮：在 LAB 空间提升 L 通道。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Gamma correction on L channel for teeth area
    L = lab[:, :, 0]
    gamma = 1.0 - strength * 0.3  # gamma: 1.0 -> 0.7
    L_normalized = L / 255.0
    L_corrected = np.power(L_normalized, gamma) * 255.0

    # Apply only in teeth area
    lab[:, :, 0] = L * (1 - teeth_mask * strength) + L_corrected * (teeth_mask * strength)

    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


def _whiten_teeth(image: np.ndarray, teeth_mask: np.ndarray, strength: float) -> np.ndarray:
    """整体美白：向白色方向偏移。"""
    result = image.copy().astype(np.float32)

    # Target: pure white [255, 255, 255]
    # Blend teeth pixels toward white
    for c in range(3):
        result[:, :, c] = result[:, :, c] * (1 - teeth_mask * strength * 0.3) + 255 * (teeth_mask * strength * 0.3)

    # Cap maximum brightness to avoid "glow" teeth
    lab = cv2.cvtColor(ensure_uint8(result), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = np.minimum(lab[:, :, 0], 240)  # max L = 240 to keep natural
    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    return result
