"""
瘦脸模块 (Face Slimming)

基于 MLS 形变 + 下颌轮廓关键点。
"""

import numpy as np
import cv2
from utils.mls import mls_rigid_deformation
from utils.image_utils import ensure_uint8
from modules.face_detect import get_face_size


def face_slim(
    image: np.ndarray,
    landmarks_106: np.ndarray,
    slim_strength: float = 30,
    jaw_narrow: float = 30,
    chin_shape: float = 0,
) -> np.ndarray:
    """
    瘦脸处理

    Args:
        image: BGR image
        landmarks_106: 106-point face landmarks
        slim_strength: 整体瘦脸强度 0~100
        jaw_narrow: 下颌线内收强度 0~100
        chin_shape: 下巴形状 -50~50 (负=圆润, 正=尖削)

    Returns:
        处理后的图像
    """
    if slim_strength == 0 and jaw_narrow == 0 and chin_shape == 0:
        return image.copy()

    # Get jawline points (0-32 in InsightFace 106)
    jaw_pts = landmarks_106[0:33].copy().astype(np.float64)

    # Get face center
    face_center_x = landmarks_106[0:33, 0].mean()
    face_center_y = landmarks_106[0:33, 1].mean()

    # Face size for normalization
    face_w = landmarks_106[16, 0] - landmarks_106[0, 0]  # jaw width
    face_h = landmarks_106[8, 1] - landmarks_106[27, 1]   # jaw height (chin to top)
    face_diag = np.sqrt(face_w ** 2 + face_h ** 2)

    if face_diag < 10:
        return image.copy()

    # Compute target points for MLS deformation
    src_points = []
    dst_points = []

    # 1. Jaw narrow: move jaw points inward toward face center
    jaw_strength = (slim_strength / 100.0 * 0.3 + jaw_narrow / 100.0 * 0.5)

    for i, pt in enumerate(jaw_pts):
        # Distance from face vertical midline
        dx = pt[0] - face_center_x

        # More deformation for lower jaw points
        # Weight: higher for points near the chin (index ~16)
        vertical_weight = 1.0 - abs(i - 16) / 16.0 * 0.3

        # Move horizontally toward center
        new_x = pt[0] - dx * jaw_strength * vertical_weight

        src_points.append(pt.copy())
        dst_points.append(np.array([new_x, pt[1]]))

    # 2. Chin shape adjustment
    if chin_shape != 0:
        chin_pt = landmarks_106[16].copy().astype(np.float64)  # chin point
        chin_above = landmarks_106[14:19]  # points around chin

        if chin_shape > 0:
            # Sharper chin: move chin point upward and inward
            shift_y = -chin_shape / 100.0 * face_diag * 0.05
            shift_x = 0
        else:
            # Rounder chin: move chin point downward and outward
            shift_y = -chin_shape / 100.0 * face_diag * 0.03  # negative chin_shape makes this positive
            shift_x = 0

        # Already included in jaw points above, just adjust the chin point
        # Find chin in our dst_points (index 16 is the chin point)
        chin_idx = 16
        dst_points[chin_idx] = np.array([
            dst_points[chin_idx][0] + shift_x,
            dst_points[chin_idx][1] + shift_y,
        ])

    # 3. Add anchor points (non-jaw area) to prevent unwanted deformation
    # Add forehead and side points as anchors (don't move)
    anchor_indices = list(range(33, 106, 5))  # sample every 5th non-jaw point
    for idx in anchor_indices:
        if idx < len(landmarks_106):
            src_points.append(landmarks_106[idx].astype(np.float64))
            dst_points.append(landmarks_106[idx].astype(np.float64))  # same position = anchor

    # Also add image corner anchors
    h, w = image.shape[:2]
    corners = [
        [0, 0], [w, 0], [0, h], [w, h],
        [w // 2, 0], [w // 2, h],
        [0, h // 2], [w, h // 2],
    ]
    for c in corners:
        src_points.append(np.array(c, dtype=np.float64))
        dst_points.append(np.array(c, dtype=np.float64))

    src_arr = np.array(src_points, dtype=np.float64)
    dst_arr = np.array(dst_points, dtype=np.float64)

    # Apply MLS deformation
    result = mls_rigid_deformation(image, src_arr, dst_arr, alpha=1.0)

    return ensure_uint8(result)
