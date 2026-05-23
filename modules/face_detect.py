"""
Face detection and landmark extraction using InsightFace.
"""

import numpy as np
import cv2

# InsightFace singleton
_face_analyser = None


def get_face_analyser():
    """Get or create InsightFace analyser singleton."""
    global _face_analyser
    if _face_analyser is None:
        import insightface
        from insightface.app import FaceAnalysis

        _face_analyser = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        _face_analyser.prepare(ctx_id=0, det_size=(640, 640))
    return _face_analyser


def detect_faces(image: np.ndarray) -> list:
    """
    Detect faces and extract landmarks.

    Args:
        image: BGR image (numpy array)

    Returns:
        List of face info dicts:
        [
            {
                "bbox": [x1, y1, x2, y2],
                "landmark_106": np.ndarray (106, 2),
                "landmark_5": np.ndarray (5, 2),  # left_eye, right_eye, nose, left_mouth, right_mouth
                "score": float,
            },
            ...
        ]
    """
    analyser = get_face_analyser()
    faces = analyser.get(image)

    results = []
    for face in faces:
        info = {
            "bbox": face.bbox.astype(np.int32).tolist(),  # [x1, y1, x2, y2]
            "landmark_106": face.landmark_2d_106 if hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None else None,
            "landmark_5": face.kps if hasattr(face, "kps") else None,  # (5, 2)
            "score": float(face.det_score),
        }
        results.append(info)

    # Sort by face size (largest first)
    results.sort(key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]), reverse=True)

    return results


def get_face_box(face_info: dict) -> tuple:
    """Get face bounding box as (x, y, w, h)."""
    bbox = face_info["bbox"]
    x1, y1, x2, y2 = bbox
    return (int(x1), int(y1), int(x2 - x1), int(y2 - y1))


def get_face_center(face_info: dict) -> tuple:
    """Get face center point (x, y)."""
    bbox = face_info["bbox"]
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    return (cx, cy)


def get_face_size(face_info: dict) -> float:
    """Get approximate face size (diagonal of bounding box)."""
    bbox = face_info["bbox"]
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    return np.sqrt(w ** 2 + h ** 2)


def get_left_eye_center(landmarks_106: np.ndarray) -> tuple:
    """Get left eye center from 106-point landmarks."""
    if landmarks_106 is not None:
        # Left eye points: 43-51
        eye_pts = landmarks_106[43:52]
        center = eye_pts.mean(axis=0)
        return tuple(center.astype(int))
    return None


def get_right_eye_center(landmarks_106: np.ndarray) -> tuple:
    """Get right eye center from 106-point landmarks."""
    if landmarks_106 is not None:
        # Right eye points: 52-60
        eye_pts = landmarks_106[52:61]
        center = eye_pts.mean(axis=0)
        return tuple(center.astype(int))
    return None


def get_eye_radius(landmarks_106: np.ndarray, eye: str = "left") -> float:
    """Get approximate eye radius from landmarks."""
    if eye == "left":
        pts = landmarks_106[43:52]
    else:
        pts = landmarks_106[52:61]

    center = pts.mean(axis=0)
    distances = np.linalg.norm(pts - center, axis=1)
    return float(np.mean(distances))


def get_nose_center(landmarks_106: np.ndarray) -> tuple:
    """Get nose tip center."""
    if landmarks_106 is not None:
        # Nose tip: point 67
        return tuple(landmarks_106[67].astype(int))
    return None


def get_mouth_center(landmarks_106: np.ndarray) -> tuple:
    """Get mouth center."""
    if landmarks_106 is not None:
        # Mouth points: 84-103
        mouth_pts = landmarks_106[84:104]
        center = mouth_pts.mean(axis=0)
        return tuple(center.astype(int))
    return None


def get_jawline_points(landmarks_106: np.ndarray) -> np.ndarray:
    """Get jawline contour points (0-32)."""
    return landmarks_106[0:33]
