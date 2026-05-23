"""
Image utility functions for beauty processing.
"""

import numpy as np
import cv2


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Ensure image is uint8 format."""
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).clip(0, 255).astype(np.uint8)
        else:
            image = image.clip(0, 255).astype(np.uint8)
    return image


def ensure_float32(image: np.ndarray) -> np.ndarray:
    """Ensure image is float32 in [0, 1]."""
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.max() > 1.0:
        return (image / 255.0).astype(np.float32)
    return image.astype(np.float32)


def blend_images(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Blend two images using a mask.

    Args:
        img1: First image (background)
        img2: Second image (foreground)
        mask: Blend mask, float [0, 1], same H/W as images

    Returns:
        Blended image
    """
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
    if mask.max() > 1.0:
        mask = mask / 255.0

    img1 = ensure_float32(img1)
    img2 = ensure_float32(img2)

    result = img1 * (1 - mask) + img2 * mask
    return ensure_uint8(result)


def create_gaussian_mask(h: int, w: int, center: tuple, radius: float, sigma: float = None) -> np.ndarray:
    """
    Create a Gaussian falloff mask.

    Args:
        h, w: Image dimensions
        center: (x, y) center
        radius: Mask radius
        sigma: Gaussian sigma (default: radius / 3)

    Returns:
        Float mask [0, 1], shape (h, w)
    """
    if sigma is None:
        sigma = radius / 3.0

    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dist_sq = (x - center[0]) ** 2 + (y - center[1]) ** 2
    mask = np.exp(-dist_sq / (2 * sigma ** 2))
    mask[dist_sq > radius ** 2] = 0.0
    return mask


def dilate_mask(mask: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Dilate a binary mask with smooth edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(mask, kernel, iterations=1)

    # Smooth edges with Gaussian blur
    dilated = cv2.GaussianBlur(dilated, (kernel_size, kernel_size), 0)

    if dilated.max() > 1.0:
        dilated = dilated / 255.0
    return dilated.astype(np.float32)


def feather_mask(mask: np.ndarray, feather_width: int = 20) -> np.ndarray:
    """
    Add feathered (soft) edges to a binary mask.
    """
    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
    if mask.max() > 1.0:
        mask = mask / 255.0

    # Blur to feather
    ksize = feather_width * 2 + 1
    feathered = cv2.GaussianBlur(mask, (ksize, ksize), 0)
    return feathered


def get_face_skin_mask(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """
    Create a face skin mask from facial landmarks.

    Args:
        image: Input image
        landmarks: 106-point face landmarks, shape (106, 2)

    Returns:
        Float mask [0, 1], shape (h, w)
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Face contour (outer boundary)
    # InsightFace 106-point scheme: jaw line is points 0-32
    face_outline = landmarks[0:33].astype(np.int32)

    # Fill the face outline
    cv2.fillPoly(mask, [face_outline], 255)

    # Exclude eye regions (left: ~43-51, right: ~52-60)
    left_eye = landmarks[43:52].astype(np.int32)
    right_eye = landmarks[52:61].astype(np.int32)
    cv2.fillPoly(mask, [left_eye], 0)
    cv2.fillPoly(mask, [right_eye], 0)

    # Exclude eyebrow regions
    left_brow = landmarks[33:38].astype(np.int32)
    right_brow = landmarks[38:43].astype(np.int32)
    cv2.fillPoly(mask, [left_brow], 0)
    cv2.fillPoly(mask, [right_brow], 0)

    # Exclude nose region
    nose = landmarks[61:69].astype(np.int32)
    # Don't exclude nose for skin processing

    # Exclude mouth/lip region
    mouth = landmarks[84:104].astype(np.int32)
    cv2.fillPoly(mask, [mouth], 0)

    # Feather the edges
    result = feather_mask(mask, feather_width=10)
    return result


def get_lip_mask(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Create lip mask from landmarks."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Outer lip contour (84-103 for InsightFace 106)
    outer_lip = landmarks[84:104].astype(np.int32)
    cv2.fillPoly(mask, [outer_lip], 255)

    # Inner lip (teeth area) - approximate
    inner_lip = landmarks[88:100].astype(np.int32)

    result = feather_mask(mask, feather_width=5)
    return result


def get_teeth_mask(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Create teeth mask (inner lip area)."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Inner mouth region (approximate from landmarks)
    inner_points = landmarks[88:100].astype(np.int32)
    cv2.fillPoly(mask, [inner_points], 255)

    # Exclude lip pixels (dark colored)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lip_color_mask = (hsv[:, :, 1] > 40) & (hsv[:, :, 2] < 150)
    mask[lip_color_mask] = 0

    result = feather_mask(mask, feather_width=3)
    return result


def get_eye_mask(image: np.ndarray, landmarks: np.ndarray, eye: str = "left") -> np.ndarray:
    """
    Create eye region mask.

    Args:
        eye: "left" or "right"
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if eye == "left":
        eye_pts = landmarks[43:52].astype(np.int32)
    else:
        eye_pts = landmarks[52:61].astype(np.int32)

    cv2.fillPoly(mask, [eye_pts], 255)

    result = feather_mask(mask, feather_width=5)
    return result


def get_nose_mask(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Create nose region mask."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    nose_pts = landmarks[61:69].astype(np.int32)
    cv2.fillPoly(mask, [nose_pts], 255)

    result = feather_mask(mask, feather_width=8)
    return result
