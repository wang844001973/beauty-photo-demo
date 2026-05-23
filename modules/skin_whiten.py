"""
美白模块 (Skin Whitening)

LAB 色彩空间处理 + 冷/暖白皮映射。
"""

import numpy as np
import cv2
from utils.image_utils import ensure_uint8, ensure_float32, blend_images


def skin_whiten(
    image: np.ndarray,
    skin_mask: np.ndarray,
    whiteness: float = 40,
    tone_style: str = "neutral",
    transparency: float = 30,
    shadow_lift: float = 20,
) -> np.ndarray:
    """
    美白处理

    Args:
        image: BGR image
        skin_mask: Skin region mask [0, 1]
        whiteness: 美白强度 0~100
        tone_style: "cool" / "neutral" / "warm"
        transparency: 通透感强度 0~100
        shadow_lift: 阴影提亮程度 0~100

    Returns:
        处理后的图像
    """
    if whiteness == 0 and transparency == 0 and shadow_lift == 0:
        return image.copy()

    result = image.copy()

    # 1. LAB 空间美白 - gamma 校正 L 通道
    if whiteness > 0:
        result = _lab_whiten(result, skin_mask, whiteness / 100.0, tone_style)

    # 2. 阴影提亮
    if shadow_lift > 0:
        result = _lift_shadows(result, skin_mask, shadow_lift / 100.0)

    # 3. 通透感
    if transparency > 0:
        result = _add_transparency(result, skin_mask, transparency / 100.0)

    return ensure_uint8(result)


def _lab_whiten(image: np.ndarray, skin_mask: np.ndarray, strength: float, tone_style: str) -> np.ndarray:
    """LAB 空间美白：gamma 校正 L 通道 + 色调调整 a/b 通道。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Gamma correction on L channel
    L = lab[:, :, 0]
    gamma = 1.0 - strength * 0.4  # gamma: 1.0 -> 0.6
    L_normalized = L / 255.0
    L_corrected = np.power(L_normalized, gamma) * 255.0

    # Tone style adjustment on a/b channels
    a = lab[:, :, 1].copy()
    b = lab[:, :, 2].copy()

    if tone_style == "cool":
        # Cool white: decrease a (less green-red), decrease b (less yellow)
        a_shift = -strength * 5
        b_shift = -strength * 10
    elif tone_style == "warm":
        # Warm white: slightly increase b (more yellow/warm)
        a_shift = strength * 2
        b_shift = strength * 5
    else:  # neutral
        a_shift = -strength * 2
        b_shift = -strength * 3

    lab[:, :, 0] = L_corrected
    lab[:, :, 1] = np.clip(a + a_shift, 0, 255)
    lab[:, :, 2] = np.clip(b + b_shift, 0, 255)

    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Blend with original using skin mask
    return blend_images(image, result, skin_mask)


def _lift_shadows(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """阴影提亮：在皮肤暗部区域增加亮度。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]

    # Identify shadow areas (low L value in skin)
    shadow_threshold = 100
    shadow_mask = ((L < shadow_threshold).astype(np.float32) * skin_mask)

    # Lift shadows
    lift = strength * 40 * shadow_mask * (1 - L / shadow_threshold)
    lab[:, :, 0] = np.clip(L + lift, 0, 255)

    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


def _add_transparency(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """通透感：增加皮肤区域对比度和饱和度微调。"""
    result = image.copy().astype(np.float32)

    # Slight contrast enhancement in skin area
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]

    # Center L value
    L_mean = np.mean(L[skin_mask > 0.5])
    contrast_boost = strength * 15

    # Increase contrast around mean
    L_new = L + (L - L_mean) * (strength * 0.3)
    lab[:, :, 0] = np.clip(L_new, 0, 255)

    # Slightly desaturate for transparency feel
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    lab[:, :, 1] = 128 + (a - 128) * (1 - strength * 0.15)
    lab[:, :, 2] = 128 + (b - 128) * (1 - strength * 0.1)

    processed = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return blend_images(image, processed, skin_mask * strength)
