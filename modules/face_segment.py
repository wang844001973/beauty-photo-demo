"""
Face parsing / semantic segmentation using BiSeNet.

For the demo, we use a simplified approach:
- Use facial landmarks to approximate skin/lip/nose regions
- Full BiSeNet model integration is optional
"""

import numpy as np
import cv2
from utils.image_utils import (
    get_face_skin_mask,
    get_lip_mask,
    get_teeth_mask,
    get_eye_mask,
    get_nose_mask,
    feather_mask,
)


def parse_face_regions(image: np.ndarray, landmarks_106: np.ndarray) -> dict:
    """
    Parse face into semantic regions using landmarks.

    Args:
        image: Input BGR image
        landmarks_106: 106-point face landmarks

    Returns:
        Dictionary of region masks:
        {
            "skin": np.ndarray,    # Face skin (excluding eyes, brows, lips)
            "lip": np.ndarray,     # Lip region
            "teeth": np.ndarray,   # Teeth region
            "left_eye": np.ndarray,
            "right_eye": np.ndarray,
            "nose": np.ndarray,
            "face_full": np.ndarray,  # Full face outline
        }
    """
    regions = {}

    # Full face outline
    h, w = image.shape[:2]
    face_full = np.zeros((h, w), dtype=np.uint8)
    face_outline = landmarks_106[0:33].astype(np.int32)
    cv2.fillPoly(face_full, [face_outline], 255)
    regions["face_full"] = feather_mask(face_full, feather_width=15)

    # Skin region
    regions["skin"] = get_face_skin_mask(image, landmarks_106)

    # Lip region
    regions["lip"] = get_lip_mask(image, landmarks_106)

    # Teeth region
    regions["teeth"] = get_teeth_mask(image, landmarks_106)

    # Eye regions
    regions["left_eye"] = get_eye_mask(image, landmarks_106, "left")
    regions["right_eye"] = get_eye_mask(image, landmarks_106, "right")

    # Nose region
    regions["nose"] = get_nose_mask(image, landmarks_106)

    return regions
