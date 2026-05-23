"""
Moving Least Squares (MLS) Image Deformation

Based on "Image Deformation Using Moving Least Squares"
by Schaefer et al. (SIGGRAPH 2006)

Supports three deformation types:
- Rigid: preserves rigidity (best for face slimming)
- Similarity: preserves angles (default, good balance)
- Affine: most flexible
"""

import numpy as np
import cv2


def mls_rigid_deformation(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Apply MLS rigid deformation to an image.

    Args:
        image: Input image (H, W, C)
        src_points: Source control points, shape (N, 2)
        dst_points: Destination control points, shape (N, 2)
        alpha: Weight parameter, controls deformation locality

    Returns:
        Deformed image
    """
    return _mls_deformation(image, src_points, dst_points, alpha, "rigid")


def mls_similarity_deformation(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Apply MLS similarity deformation to an image.
    """
    return _mls_deformation(image, src_points, dst_points, alpha, "similarity")


def mls_affine_deformation(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Apply MLS affine deformation to an image.
    """
    return _mls_deformation(image, src_points, dst_points, alpha, "affine")


def _mls_deformation(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    alpha: float,
    deform_type: str,
) -> np.ndarray:
    """
    Core MLS deformation implementation using grid-based approach for efficiency.

    Instead of per-pixel computation, we compute deformation on a coarse grid
    and use cv2.remap for the final warp.
    """
    h, w = image.shape[:2]
    n = len(src_points)

    if n == 0:
        return image.copy()

    src = src_points.astype(np.float64)
    dst = dst_points.astype(np.float64)

    # Use a grid step for speed (process every 4th pixel, interpolate the rest)
    grid_step = 4
    grid_y, grid_x = np.mgrid[0:h:grid_step, 0:w:grid_step]
    grid_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1).astype(np.float64)  # (M, 2)

    # Compute weights: w_i = 1 / |p - p_i|^(2*alpha)
    # grid_points: (M, 2), src: (N, 2)
    diff = grid_points[:, None, :] - src[None, :, :]  # (M, N, 2)
    dist_sq = np.sum(diff ** 2, axis=-1)  # (M, N)
    dist_sq = np.maximum(dist_sq, 1e-8)  # avoid division by zero

    weights = dist_sq ** (-alpha)  # (M, N)

    # Weighted centroids
    w_sum = np.sum(weights, axis=-1, keepdims=True)  # (M, 1)
    p_star = np.sum(weights[:, :, None] * src[None, :, :], axis=1) / w_sum  # (M, 2)
    q_star = np.sum(weights[:, :, None] * dst[None, :, :], axis=1) / w_sum  # (M, 2)

    # Compute deformation for each grid point
    result_points = np.zeros_like(grid_points)  # (M, 2)

    for i in range(len(grid_points)):
        wi = weights[i]  # (N,)
        pi = src - p_star[i]  # (N, 2)
        qi = dst - q_star[i]  # (N, 2)

        if deform_type == "rigid":
            # Compute the optimal rotation
            # M = sum(w_i * q_i_hat * p_i_hat^T)
            p_hat = pi * wi[:, None]  # (N, 2)
            M_mat = qi.T @ p_hat  # (2, 2)
            U, _, Vt = np.linalg.svd(M_mat)
            R = U @ Vt  # rotation matrix
            result_points[i] = R @ (grid_points[i] - p_star[i]) + q_star[i]

        elif deform_type == "similarity":
            # mu = sqrt(sum(w_i * |p_i_hat|^2))
            mu = np.sqrt(np.sum(wi * np.sum(pi ** 2, axis=-1)))
            if mu < 1e-8:
                result_points[i] = grid_points[i]
                continue
            M_mat = qi.T @ (pi * wi[:, None])
            result_points[i] = (M_mat / mu) @ (grid_points[i] - p_star[i]) + q_star[i]

        elif deform_type == "affine":
            # M = (sum(w_i * p_i_hat * p_i_hat^T))^-1 * sum(w_i * p_i_hat * q_i_hat^T)
            p_hat = pi * wi[:, None]  # (N, 2)
            A_mat = pi.T @ p_hat  # (2, 2) = sum w_i * p_i * p_i^T
            try:
                A_inv = np.linalg.inv(A_mat)
            except np.linalg.LinAlgError:
                result_points[i] = grid_points[i]
                continue
            B_mat = p_hat.T @ qi  # (2, 2)
            M_mat = A_inv @ B_mat  # (2, 2)
            result_points[i] = M_mat.T @ (grid_points[i] - p_star[i]) + q_star[i]

    # Build remap
    map_x_coarse = result_points[:, 0].reshape(grid_y.shape).astype(np.float32)
    map_y_coarse = result_points[:, 1].reshape(grid_y.shape).astype(np.float32)

    # Interpolate to full resolution
    map_x = cv2.resize(map_x_coarse, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_coarse, (w, h), interpolation=cv2.INTER_LINEAR)

    # Apply remap
    result = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    return result


def local_radial_warp(
    image: np.ndarray,
    center: tuple,
    radius: float,
    strength: float,
) -> np.ndarray:
    """
    Apply local radial warp (for eye enlargement, etc.)

    Expands/shrinks a circular region around center.

    Args:
        image: Input image
        center: (x, y) center point
        radius: Warp radius
        strength: >0 = expand, <0 = shrink

    Returns:
        Warped image
    """
    h, w = image.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = int(radius)

    # Build local coordinate map
    margin = r + 2
    y_start = max(0, cy - margin)
    y_end = min(h, cy + margin)
    x_start = max(0, cx - margin)
    x_end = min(w, cx + margin)

    # Full image remap
    map_x = np.arange(w, dtype=np.float32)
    map_y = np.arange(h, dtype=np.float32)
    map_x, map_y = np.meshgrid(map_x, map_y)

    # Distance from center
    dx = map_x - center[0]
    dy = map_y - center[1]
    dist = np.sqrt(dx ** 2 + dy ** 2)

    # Only warp within radius
    mask = dist < radius
    if not np.any(mask):
        return image.copy()

    # Normalized distance [0, 1] within radius
    norm_dist = dist / radius

    # Smooth falloff (cubic)
    weight = np.zeros_like(norm_dist)
    weight[mask] = (1 - norm_dist[mask] ** 2) ** 2  # smooth falloff

    # Warp factor: at center = 1 + strength, at edge = 1
    warp_factor = 1.0 + strength * weight

    # Apply radial warp
    map_x_warped = center[0] + dx / warp_factor
    map_y_warped = center[1] + dy / warp_factor

    map_x_warped = map_x_warped.astype(np.float32)
    map_y_warped = map_y_warped.astype(np.float32)

    result = cv2.remap(image, map_x_warped, map_y_warped, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    return result
