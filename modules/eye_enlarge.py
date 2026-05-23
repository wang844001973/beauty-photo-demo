"""
大眼模块 (Eye Enlargement)

基于径向缩放 MLS 形变。
"""

import numpy as np
import cv2
from utils.mls import local_radial_warp
from utils.image_utils import ensure_uint8
from modules.face_detect import get_left_eye_center, get_right_eye_center, get_eye_radius


def eye_enlarge(
    image: np.ndarray,
    landmarks_106: np.ndarray,
    enlarge_strength: float = 30,
    outer_corner_lift: float = 0,
    pupil_brighten: float = 0,
) -> np.ndarray:
    """
    大眼处理

    Args:
        image: BGR image
        landmarks_106: 106-point face landmarks
        enlarge_strength: 眼睛放大倍率 0~100
        outer_corner_lift: 外眼角上提 -50~50
        pupil_brighten: 瞳孔增亮 0~100

    Returns:
        处理后的图像
    """
    if enlarge_strength == 0 and outer_corner_lift == 0 and pupil_brighten == 0:
        return image.copy()

    result = image.copy()

    # Get eye centers and radii
    left_center = get_left_eye_center(landmarks_106)
    right_center = get_right_eye_center(landmarks_106)
    left_radius = get_eye_radius(landmarks_106, "left")
    right_radius = get_eye_radius(landmarks_106, "right")

    # 1. Eye enlargement using radial warp
    if enlarge_strength > 0:
        strength = enlarge_strength / 100.0 * 0.5  # max 50% enlargement

        if left_center is not None:
            result = local_radial_warp(
                result,
                center=left_center,
                radius=left_radius * 2.0,
                strength=strength,
            )

        if right_center is not None:
            result = local_radial_warp(
                result,
                center=right_center,
                radius=right_radius * 2.0,
                strength=strength,
            )

    # 2. Outer corner lift
    if outer_corner_lift != 0:
        result = _lift_outer_corner(result, landmarks_106, outer_corner_lift)

    # 3. Pupil brighten
    if pupil_brighten > 0:
        result = _brighten_pupil(result, landmarks_106, pupil_brighten)

    return ensure_uint8(result)


def _lift_outer_corner(image: np.ndarray, landmarks_106: np.ndarray, lift: float) -> np.ndarray:
    """外眼角上提。"""
    from utils.mls import mls_rigid_deformation

    h, w = image.shape[:2]
    strength = lift / 100.0

    src_points = []
    dst_points = []

    # Left eye outer corner (point ~45)
    left_outer = landmarks_106[45].copy().astype(np.float64)
    left_shift = np.array([0, -strength * 5], dtype=np.float64)
    src_points.append(left_outer)
    dst_points.append(left_outer + left_shift)

    # Right eye outer corner (point ~55)
    right_outer = landmarks_106[55].copy().astype(np.float64)
    right_shift = np.array([0, -strength * 5], dtype=np.float64)
    src_points.append(right_outer)
    dst_points.append(right_outer + right_shift)

    # Anchors
    for i in [0, 8, 16, 32, 43, 52, 67, 84]:
        if i < len(landmarks_106):
            pt = landmarks_106[i].astype(np.float64)
            src_points.append(pt)
            dst_points.append(pt)

    # Corner anchors
    for c in [[0, 0], [w, 0], [0, h], [w, h]]:
        src_points.append(np.array(c, dtype=np.float64))
        dst_points.append(np.array(c, dtype=np.float64))

    src_arr = np.array(src_points, dtype=np.float64)
    dst_arr = np.array(dst_points, dtype=np.float64)

    result = mls_rigid_deformation(image, src_arr, dst_arr, alpha=1.0)
    return result


def _brighten_pupil(image: np.ndarray, landmarks_106: np.ndarray, strength: float) -> np.ndarray:
    """瞳孔增亮。"""
    from utils.image_utils import create_gaussian_mask

    result = image.copy().astype(np.float32)
    s = strength / 100.0

    for eye_func in [get_left_eye_center, get_right_eye_center]:
        center = eye_func(landmarks_106)
        if center is None:
            continue

        radius = get_eye_radius(landmarks_106, "left" if eye_func == get_left_eye_center else "right")
        mask = create_gaussian_mask(image.shape[0], image.shape[1], center, radius * 0.8)

        # Increase brightness in pupil area
        for c in range(3):
            result[:, :, c] += mask * s * 30

    return ensure_uint8(result)
