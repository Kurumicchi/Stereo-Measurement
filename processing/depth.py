import cv2
import numpy as np

from config import RECTIFICATION_FILE

# load
def load_reprojection_matrix(rectification_file=RECTIFICATION_FILE):
    with np.load(rectification_file) as data:
        Q = data["Q"].copy()

    return Q

# 3d
def reproject_to_3d(
    disparity,
    rectification_file=RECTIFICATION_FILE
):
    if disparity is None or disparity.ndim != 2:
        raise ValueError("Disparity must be a valid 2D array.")

    Q = load_reprojection_matrix(rectification_file)

    disparity = disparity.astype(np.float32)

    # Reconstruct 3D coordinates
    points_3d = cv2.reprojectImageTo3D(
        disparity,
        Q,
        handleMissingValues=False
    )

    # Mark invalid disparity pixels
    invalid_pixels = ~np.isfinite(disparity) | (disparity <= 0)
    points_3d[invalid_pixels] = np.nan

    return points_3d

# depth
def compute_depth(
    disparity,
    rectification_file=RECTIFICATION_FILE
):
    points_3d = reproject_to_3d(
        disparity,
        rectification_file
    )

    # Z coordinates
    depth_mm = points_3d[:, :, 2]

    # Millimeters to centimeters
    depth_cm = depth_mm / 10.0

    return depth_cm