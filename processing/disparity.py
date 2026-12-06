import cv2
import numpy as np

from config import NUM_DISPARITIES, BLOCK_SIZE


def compute_disparity(
    left_image,
    right_image,
    num_disparities=NUM_DISPARITIES,
    block_size=BLOCK_SIZE
):

    if left_image is None or right_image is None:
        raise ValueError("One or both input images are invalid.")

    if left_image.shape != right_image.shape:
        raise ValueError("Stereo images must have the same dimensions.")

    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError("num_disparities must be a positive multiple of 16.")

    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd number >= 3.")

    # Convert to grayscale
    gray_left = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)

    # Initialize StereoSGBM
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size ** 2,
        P2=32 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    # Compute disparity
    disparity = stereo.compute(
        gray_left,
        gray_right
    ).astype(np.float32) / 16.0

    return disparity


def normalize_disparity(disparity):
    valid_pixels = disparity > 0

    visualization = np.zeros(disparity.shape, dtype=np.uint8)

    if not np.any(valid_pixels):
        return visualization

    cv2.normalize(
        disparity,
        visualization,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U,
        mask=valid_pixels.astype(np.uint8)
    )

    return visualization
