"""
美肤模块 (Skin Beautification)

改善皮肤整体质感：肤色均匀化、去暗沉、光泽感。
基于 YCbCr + CLAHE 实现。
"""

import numpy as np
import cv2
from utils.image_utils import ensure_uint8, ensure_float32, blend_images


def skin_beautify(
    image: np.ndarray,
    skin_mask: np.ndarray,
    evenness: float = 50,
    brightness_boost: float = 30,
    glow_intensity: float = 20,
    tone_warm: float = 0,
) -> np.ndarray:
    """
    美肤处理

    Args:
        image: BGR image
        skin_mask: Skin region mask [0, 1]
        evenness: 肤色均匀度 0~100
        brightness_boost: 去暗沉强度 0~100
        glow_intensity: 光泽感强度 0~100
        tone_warm: 色调偏移 -50~50 (负=冷调, 正=暖调)

    Returns:
        处理后的图像
    """
    if evenness == 0 and brightness_boost == 0 and glow_intensity == 0 and tone_warm == 0:
        return image.copy()

    result = image.copy()

    # 1. 肤色均匀化 - 在 YCbCr 空间对 Chroma 通道做局部均值归一化
    if evenness > 0:
        result = _even_skin_tone(result, skin_mask, evenness / 100.0)

    # 2. 去暗沉 - CLAHE on L channel in LAB
    if brightness_boost > 0:
        result = _boost_brightness(result, skin_mask, brightness_boost / 100.0)

    # 3. 光泽感 - 在高频层叠加微弱 Specular
    if glow_intensity > 0:
        result = _add_glow(result, skin_mask, glow_intensity / 100.0)

    # 4. 色调偏移
    if tone_warm != 0:
        result = _shift_tone(result, skin_mask, tone_warm / 100.0)

    return ensure_uint8(result)


def _even_skin_tone(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """肤色均匀化：在 YCbCr 空间对 Cr/Cb 通道做高斯模糊后混合。"""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb).astype(np.float32)

    # 对 Cr 和 Cb 通道做高斯模糊（局部均值）
    h, w = image.shape[:2]
    ksize = max(15, min(h, w) // 10)
    if ksize % 2 == 0:
        ksize += 1

    cr_blur = cv2.GaussianBlur(ycrcb[:, :, 1], (ksize, ksize), 0)
    cb_blur = cv2.GaussianBlur(ycrcb[:, :, 2], (ksize, ksize), 0)

    # 将 Cr/Cb 向局部均值靠近
    ycrcb[:, :, 1] = ycrcb[:, :, 1] * (1 - strength) + cr_blur * strength
    ycrcb[:, :, 2] = ycrcb[:, :, 2] * (1 - strength) + cb_blur * strength

    result = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)

    # 只在皮肤区域应用
    return blend_images(image, result, skin_mask)


def _boost_brightness(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """去暗沉：CLAHE on L channel in LAB space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.uint8)

    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=2.0 + strength * 3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Blend with original based on strength
    blended = blend_images(image, result, skin_mask * strength)
    return blended


def _add_glow(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """添加光泽感：在皮肤高光区域增加微弱亮度。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_channel = lab[:, :, 0]

    # Find highlight areas (high L value in skin)
    highlight = (l_channel > 150).astype(np.float32) * skin_mask

    # Add subtle brightness to highlights
    lab[:, :, 0] = l_channel + highlight * strength * 30
    lab[:, :, 0] = np.clip(lab[:, :, 0], 0, 255)

    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


def _shift_tone(image: np.ndarray, skin_mask: np.ndarray, shift: float) -> np.ndarray:
    """色调偏移：正=暖调(加黄/红)，负=冷调(加蓝)。"""
    result = image.copy().astype(np.float32)

    if shift > 0:
        # Warm: increase R, slightly increase G, decrease B
        result[:, :, 0] -= shift * 15 * skin_mask  # B
        result[:, :, 1] += shift * 5 * skin_mask   # G
        result[:, :, 2] += shift * 15 * skin_mask   # R
    else:
        # Cool: increase B, decrease R
        result[:, :, 0] += abs(shift) * 15 * skin_mask  # B
        result[:, :, 1] += abs(shift) * 5 * skin_mask   # G
        result[:, :, 2] -= abs(shift) * 15 * skin_mask   # R

    return ensure_uint8(result)
