"""
祛痘祛斑模块 (Blemish Removal)

Demo 版本：基于肤色异常检测 + 局部修复。
完整版需要 LaMa 修复网络 / YOLOv8 检测。
"""

import numpy as np
import cv2
from utils.image_utils import ensure_uint8, ensure_float32, blend_images, feather_mask


def blemish_remove(
    image: np.ndarray,
    skin_mask: np.ndarray,
    acne_remove: float = 60,
    spot_remove: float = 50,
) -> np.ndarray:
    """
    祛痘祛斑处理

    Demo 版本使用肤色异常检测 + 局部高斯修复。
    完整版将集成 LaMa 修复网络。

    Args:
        image: BGR image
        skin_mask: Skin region mask [0, 1]
        acne_remove: 痘痘修复强度 0~100
        spot_remove: 色斑修复强度 0~100

    Returns:
        处理后的图像
    """
    if acne_remove == 0 and spot_remove == 0:
        return image.copy()

    result = image.copy()

    # 1. Detect blemishes using skin color anomaly
    if acne_remove > 0:
        result = _remove_acne(result, skin_mask, acne_remove / 100.0)

    # 2. Remove dark spots using local contrast
    if spot_remove > 0:
        result = _remove_spots(result, skin_mask, spot_remove / 100.0)

    return ensure_uint8(result)


def _detect_blemish_mask(image: np.ndarray, skin_mask: np.ndarray, sensitivity: float) -> np.ndarray:
    """
    检测皮肤瑕疵区域（基于肤色异常）。

    通过分析皮肤区域的色彩和亮度异常来定位痘痘和斑点。
    """
    # Convert to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Only consider skin pixels
    skin_binary = (skin_mask > 0.3).astype(np.uint8)

    # Compute local mean and std for L and a channels
    ksize = 15
    L = lab[:, :, 0]
    a = lab[:, :, 1]

    L_mean = cv2.GaussianBlur(L, (ksize, ksize), 0)
    a_mean = cv2.GaussianBlur(a, (ksize, ksize), 0)

    L_std = cv2.sqrt(cv2.GaussianBlur((L - L_mean) ** 2, (ksize, ksize), 0))
    a_std = cv2.sqrt(cv2.GaussianBlur((a - a_mean) ** 2, (ksize, ksize), 0))

    # Detect anomalies: pixels that deviate significantly from local mean
    # Dark spots (low L relative to local mean)
    L_anomaly = (L < L_mean - L_std * (1.5 + (1 - sensitivity) * 2)).astype(np.float32)

    # Red spots (high a value relative to local mean - for acne)
    a_anomaly = (a > a_mean + a_std * (1.5 + (1 - sensitivity) * 2)).astype(np.float32)

    # Combine anomalies
    blemish = (L_anomaly + a_anomaly) > 0
    blemish = blemish.astype(np.uint8) * 255 * skin_binary

    # Clean up with morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    blemish = cv2.morphologyEx(blemish, cv2.MORPH_OPEN, kernel)
    blemish = cv2.morphologyEx(blemish, cv2.MORPH_CLOSE, kernel)

    return blemish


def _remove_acne(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """痘痘修复：检测红色异常区域并用周围像素修复。"""
    # Detect acne regions
    blemish_mask = _detect_blemish_mask(image, skin_mask, sensitivity=strength)
    if blemish_mask.max() == 0:
        return image.copy()

    # Inpaint blemish regions
    inpaint_mask = (blemish_mask > 128).astype(np.uint8) * 255

    # Use OpenCV inpainting (Telea method)
    inpaint_radius = int(3 + strength * 10)
    repaired = cv2.inpaint(image, inpaint_mask, inpaint_radius, cv2.INPAINT_TELEA)

    # Blend based on strength
    blend_mask = feather_mask(inpaint_mask, feather_width=5)
    result = blend_images(image, repaired, blend_mask * strength)

    return result


def _remove_spots(image: np.ndarray, skin_mask: np.ndarray, strength: float) -> np.ndarray:
    """色斑修复：使用高频层平滑去除暗斑。"""
    img_float = ensure_float32(image)

    # Frequency separation
    ksize = 11
    low_freq = cv2.GaussianBlur(img_float, (ksize, ksize), 0)
    high_freq = img_float - low_freq

    # Smooth high frequency (reduces spots while keeping texture)
    ksize_smooth = max(3, int(5 + strength * 5))
    if ksize_smooth % 2 == 0:
        ksize_smooth += 1
    high_smoothed = cv2.GaussianBlur(high_freq, (ksize_smooth, ksize_smooth), 0)

    # Blend smoothed with original high frequency
    high_final = high_freq * (1 - strength * 0.7) + high_smoothed * (strength * 0.7)

    result_float = low_freq + high_final
    result = ensure_uint8(result_float)

    # Apply only to skin
    result = blend_images(image, result, skin_mask * strength)

    return result
