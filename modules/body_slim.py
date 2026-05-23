"""
瘦身模块 (Body Slimming)

基于人体关键点的局部 MLS 形变。
Demo 版本使用人脸关键点推算肩部位置做简化处理。
"""

import numpy as np
import cv2
from utils.mls import mls_rigid_deformation
from utils.image_utils import ensure_uint8


def body_slim(
    image: np.ndarray,
    landmarks_106: np.ndarray,
    waist_slim: float = 0,
    shoulder_slim: float = 0,
) -> np.ndarray:
    """
    简化版瘦身处理

    Demo 版本：基于人脸关键点推算肩部/身体位置，做局部压缩。
    完整版需要 OpenPose/SAPIEN 人体关键点。

    Args:
        image: BGR image
        landmarks_106: 106-point face landmarks
        waist_slim: 腰部瘦身 0~100
        shoulder_slim: 肩部瘦身 0~100

    Returns:
        处理后的图像
    """
    if waist_slim == 0 and shoulder_slim == 0:
        return image.copy()

    h, w = image.shape[:2]

    # Estimate body position from face landmarks
    face_left = landmarks_106[0, 0]   # left jaw
    face_right = landmarks_106[32, 0]  # right jaw
    face_bottom = landmarks_106[16, 1]  # chin
    face_width = face_right - face_left
    face_center_x = (face_left + face_right) / 2

    if face_width < 10:
        return image.copy()

    # Estimate shoulder width (roughly 3x face width)
    shoulder_width = face_width * 3.0
    shoulder_y = face_bottom + face_width * 0.8

    # Estimate waist position
    waist_y = face_bottom + face_width * 2.5
    waist_width = face_width * 2.2

    src_points = []
    dst_points = []

    # 1. Shoulder slimming
    if shoulder_slim > 0:
        strength = shoulder_slim / 100.0 * 0.25

        # Left shoulder
        sl_x = face_center_x - shoulder_width / 2
        sr_x = face_center_x + shoulder_width / 2

        # Move shoulder points inward
        new_sl_x = sl_x + shoulder_width / 2 * strength
        new_sr_x = sr_x - shoulder_width / 2 * strength

        # Add control points for shoulder area
        for dy in [0, face_width * 0.3, face_width * 0.6]:
            src_points.append(np.array([sl_x, shoulder_y + dy], dtype=np.float64))
            dst_points.append(np.array([new_sl_x, shoulder_y + dy], dtype=np.float64))
            src_points.append(np.array([sr_x, shoulder_y + dy], dtype=np.float64))
            dst_points.append(np.array([new_sr_x, shoulder_y + dy], dtype=np.float64))

    # 2. Waist slimming
    if waist_slim > 0:
        strength = waist_slim / 100.0 * 0.2

        wl_x = face_center_x - waist_width / 2
        wr_x = face_center_x + waist_width / 2

        new_wl_x = wl_x + waist_width / 2 * strength
        new_wr_x = wr_x - waist_width / 2 * strength

        # Add control points for waist area
        for dy in [-face_width * 0.3, 0, face_width * 0.3]:
            src_points.append(np.array([wl_x, waist_y + dy], dtype=np.float64))
            dst_points.append(np.array([new_wl_x, waist_y + dy], dtype=np.float64))
            src_points.append(np.array([wr_x, waist_y + dy], dtype=np.float64))
            dst_points.append(np.array([new_wr_x, waist_y + dy], dtype=np.float64))

    # 3. Face anchors (keep face unchanged)
    for i in range(0, 33, 3):
        src_points.append(landmarks_106[i].astype(np.float64))
        dst_points.append(landmarks_106[i].astype(np.float64))

    # 4. Image corner anchors
    corners = [
        [0, 0], [w, 0], [0, h], [w, h],
        [w // 2, 0], [0, h // 2], [w, h // 2],
    ]
    for c in corners:
        src_points.append(np.array(c, dtype=np.float64))
        dst_points.append(np.array(c, dtype=np.float64))

    if len(src_points) < 4:
        return image.copy()

    src_arr = np.array(src_points, dtype=np.float64)
    dst_arr = np.array(dst_points, dtype=np.float64)

    result = mls_rigid_deformation(image, src_arr, dst_arr, alpha=1.0)
    return ensure_uint8(result)
