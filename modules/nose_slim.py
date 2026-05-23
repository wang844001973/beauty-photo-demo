"""
瘦鼻模块 (Nose Slimming)

基于局部 MLS 形变 + 鼻梁高光。
"""

import numpy as np
import cv2
from utils.mls import mls_rigid_deformation
from utils.image_utils import ensure_uint8, blend_images, create_gaussian_mask


def nose_slim(
    image: np.ndarray,
    landmarks_106: np.ndarray,
    slim_strength: float = 20,
    wing_narrow: float = 20,
    bridge_highlight: float = 25,
) -> np.ndarray:
    """
    瘦鼻处理

    Args:
        image: BGR image
        landmarks_106: 106-point face landmarks
        slim_strength: 整体瘦鼻 0~100
        wing_narrow: 鼻翼缩窄 0~100
        bridge_highlight: 鼻梁高光强度 0~100

    Returns:
        处理后的图像
    """
    if slim_strength == 0 and wing_narrow == 0 and bridge_highlight == 0:
        return image.copy()

    result = image.copy()

    # 1. Nose wing narrow (MLS deformation)
    if slim_strength > 0 or wing_narrow > 0:
        result = _narrow_nose_wings(result, landmarks_106, slim_strength, wing_narrow)

    # 2. Bridge highlight
    if bridge_highlight > 0:
        result = _highlight_bridge(result, landmarks_106, bridge_highlight)

    return ensure_uint8(result)


def _narrow_nose_wings(image: np.ndarray, landmarks_106: np.ndarray, slim: float, wing: float) -> np.ndarray:
    """鼻翼缩窄：通过 MLS 形变将鼻翼两侧向中心靠拢。"""
    h, w = image.shape[:2]

    # Nose key points (InsightFace 106-point)
    # Nose bridge: ~61-66
    # Nose tip: 67
    # Nose wings (alar): ~68-70 (left), ~71-73 (right) — approximate

    # Approximate nose wing positions from landmarks
    nose_bridge_top = landmarks_106[61].astype(np.float64)
    nose_tip = landmarks_106[67].astype(np.float64)
    nose_center_x = (nose_bridge_top[0] + nose_tip[0]) / 2

    # Find left and right nose wing extremes
    # Left nose wing: landmarks around 68-70
    left_wing = landmarks_106[68:71].mean(axis=0).astype(np.float64) if len(landmarks_106) > 70 else None
    # Right nose wing: landmarks around 71-73
    right_wing = landmarks_106[71:74].mean(axis=0).astype(np.float64) if len(landmarks_106) > 73 else None

    # Fallback: estimate from face proportions
    if left_wing is None or right_wing is None:
        nose_width = abs(landmarks_106[63, 0] - landmarks_106[65, 0])
        left_wing = np.array([nose_center_x - nose_width / 2, nose_tip[1]], dtype=np.float64)
        right_wing = np.array([nose_center_x + nose_width / 2, nose_tip[1]], dtype=np.float64)

    # Deformation strength
    wing_strength = (slim / 100.0 * 0.15 + wing / 100.0 * 0.2)

    src_points = []
    dst_points = []

    # Move nose wing points inward
    # Left wing -> move right
    left_shift = (left_wing[0] - nose_center_x) * wing_strength
    new_left = np.array([left_wing[0] - left_shift, left_wing[1]], dtype=np.float64)

    # Right wing -> move left
    right_shift = (right_wing[0] - nose_center_x) * wing_strength
    new_right = np.array([right_wing[0] - right_shift, right_wing[1]], dtype=np.float64)

    src_points.append(left_wing)
    dst_points.append(new_left)
    src_points.append(right_wing)
    dst_points.append(new_right)

    # Also narrow the bridge slightly
    if slim > 0:
        bridge_pts = landmarks_106[61:67].astype(np.float64)
        bridge_strength = slim / 100.0 * 0.1
        for pt in bridge_pts:
            dx = pt[0] - nose_center_x
            new_x = pt[0] - dx * bridge_strength
            src_points.append(pt.copy())
            dst_points.append(np.array([new_x, pt[1]], dtype=np.float64))

    # Anchors: face outline + other facial features
    anchor_indices = [0, 8, 16, 32, 43, 47, 52, 56, 67, 84, 95]
    for idx in anchor_indices:
        if idx < len(landmarks_106):
            pt = landmarks_106[idx].astype(np.float64)
            src_points.append(pt)
            dst_points.append(pt)

    # Corner anchors
    for c in [[0, 0], [w, 0], [0, h], [w, h]]:
        src_points.append(np.array(c, dtype=np.float64))
        dst_points.append(np.array(c, dtype=np.float64))

    src_arr = np.array(src_points, dtype=np.float64)
    dst_arr = np.array(dst_points, dtype=np.float64)

    result = mls_rigid_deformation(image, src_arr, dst_arr, alpha=1.0)
    return ensure_uint8(result)


def _highlight_bridge(image: np.ndarray, landmarks_106: np.ndarray, strength: float) -> np.ndarray:
    """鼻梁高光：在鼻梁中线添加高光效果。"""
    result = image.copy().astype(np.float32)
    s = strength / 100.0

    # Get nose bridge points
    bridge_pts = landmarks_106[61:68]

    # Create a thin highlight along the bridge
    for i in range(len(bridge_pts) - 1):
        pt1 = tuple(bridge_pts[i].astype(int))
        pt2 = tuple(bridge_pts[i + 1].astype(int))

        # Create small Gaussian highlight at each bridge point
        center = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
        radius = max(3, int(np.linalg.norm(bridge_pts[-1] - bridge_pts[0]) * 0.08))
        mask = create_gaussian_mask(image.shape[0], image.shape[1], center, radius)

        # Add highlight (increase brightness)
        for c in range(3):
            result[:, :, c] += mask * s * 40

    return ensure_uint8(result)
