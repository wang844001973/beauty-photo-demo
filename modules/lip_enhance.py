"""
丰唇模块 (Lip Enhancement)

唇形调整 + 唇色美化。
"""

import numpy as np
import cv2
from utils.mls import local_radial_warp, mls_rigid_deformation
from utils.image_utils import ensure_uint8, ensure_float32, blend_images, feather_mask
from modules.face_detect import get_mouth_center


def lip_enhance(
    image: np.ndarray,
    landmarks_106: np.ndarray,
    lip_size: float = 10,
    lip_fullness: float = 20,
    lip_color: str = None,
    lip_smooth: float = 30,
) -> np.ndarray:
    """
    丰唇处理

    Args:
        image: BGR image
        landmarks_106: 106-point face landmarks
        lip_size: 唇部大小 -50~50 (正=放大, 负=缩小)
        lip_fullness: 饱满度 0~100
        lip_color: 唇色 (hex string like "#CC6666") or None
        lip_smooth: 唇纹平滑度 0~100

    Returns:
        处理后的图像
    """
    if lip_size == 0 and lip_fullness == 0 and lip_color is None and lip_smooth == 0:
        return image.copy()

    result = image.copy()

    # 1. Lip size/fullness adjustment
    if lip_size != 0 or lip_fullness > 0:
        result = _adjust_lip_size(result, landmarks_106, lip_size, lip_fullness)

    # 2. Lip color
    if lip_color is not None:
        result = _apply_lip_color(result, landmarks_106, lip_color)

    # 3. Lip smooth
    if lip_smooth > 0:
        result = _smooth_lip_lines(result, landmarks_106, lip_smooth)

    return ensure_uint8(result)


def _adjust_lip_size(image: np.ndarray, landmarks_106: np.ndarray, size: float, fullness: float) -> np.ndarray:
    """唇部大小调整：使用径向缩放。"""
    mouth_center = get_mouth_center(landmarks_106)
    if mouth_center is None:
        return image.copy()

    # Calculate mouth size
    lip_pts = landmarks_106[84:104]
    lip_width = lip_pts[:, 0].max() - lip_pts[:, 0].min()
    lip_height = lip_pts[:, 1].max() - lip_pts[:, 1].min()
    lip_radius = max(lip_width, lip_height) / 2

    if lip_radius < 3:
        return image.copy()

    # Combined strength
    strength = size / 100.0 * 0.3 + fullness / 100.0 * 0.2

    result = local_radial_warp(
        image,
        center=mouth_center,
        radius=lip_radius * 1.8,
        strength=strength,
    )

    return result


def _apply_lip_color(image: np.ndarray, landmarks_106: np.ndarray, color_hex: str) -> np.ndarray:
    """唇色应用。"""
    # Parse hex color
    try:
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)
        target_color = np.array([b, g, r], dtype=np.float32)  # BGR
    except (ValueError, IndexError):
        return image.copy()

    h, w = image.shape[:2]

    # Create lip mask
    lip_mask = np.zeros((h, w), dtype=np.uint8)
    outer_lip = landmarks_106[84:104].astype(np.int32)
    cv2.fillPoly(lip_mask, [outer_lip], 255)

    lip_mask_float = feather_mask(lip_mask, feather_width=5)

    # Get original lip color (average within lip area)
    mask_binary = lip_mask > 128
    if not np.any(mask_binary):
        return image.copy()

    orig_color = image[mask_binary].mean(axis=0).astype(np.float32)

    # Color blend: mix original with target color
    blend_strength = 0.5  # moderate blend
    blended_color = orig_color * (1 - blend_strength) + target_color * blend_strength

    # Apply color shift
    result = image.copy().astype(np.float32)
    color_shift = blended_color - orig_color

    for c in range(3):
        result[:, :, c] += lip_mask_float * color_shift[c]

    return ensure_uint8(result)


def _smooth_lip_lines(image: np.ndarray, landmarks_106: np.ndarray, strength: float) -> np.ndarray:
    """唇纹平滑。"""
    h, w = image.shape[:2]

    # Create lip mask
    lip_mask = np.zeros((h, w), dtype=np.uint8)
    outer_lip = landmarks_106[84:104].astype(np.int32)
    cv2.fillPoly(lip_mask, [outer_lip], 255)

    lip_mask_float = feather_mask(lip_mask, feather_width=5)
    s = strength / 100.0

    # Apply bilateral filter to lip area
    ksize = int(5 + s * 10)
    if ksize % 2 == 0:
        ksize += 1
    smoothed = cv2.bilateralFilter(image, ksize, 30, 30)

    result = blend_images(image, smoothed, lip_mask_float * s)
    return result
