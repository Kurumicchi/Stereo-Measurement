import cv2
import numpy as np
from pathlib import Path

from config import STEREO_CALIBRATION_FILE, RECTIFICATION_FILE

def normalize_translation(translation, unit):
    unit_scales = {
        "m": 1000.0,
        "cm": 10.0,
        "mm": 1.0
    }

    if unit not in unit_scales:
        raise ValueError(
            f"Unsupported translation unit: {unit}"
        )

    return translation.astype(np.float64) * unit_scales[unit]

def load_stereo_calibration(calibration_file):
    calibration_file = Path(calibration_file)

    if calibration_file.suffix.lower() == ".npz":
        with np.load(calibration_file) as data:
            calibration = {
                "camera_matrix_left": data["K_l"].copy(),
                "distortion_left": data["dist_l"].copy(),
                "camera_matrix_right": data["K_r"].copy(),
                "distortion_right": data["dist_r"].copy(),
                "rotation_matrix": data["R"].copy(),
                "translation_vector": data["T"].copy(),
                "image_size": tuple(data["img_size"].tolist())
            }

    elif calibration_file.suffix.lower() in (".yaml", ".yml"):
        fs = cv2.FileStorage(
            str(calibration_file),
            cv2.FILE_STORAGE_READ
        )

        if not fs.isOpened():
            raise ValueError(
                f"Could not open calibration file: {calibration_file}"
            )

        try:
            calibration = {
                "camera_matrix_left": fs.getNode("mtx_left").mat(),
                "distortion_left": fs.getNode("dist_left").mat(),
                "camera_matrix_right": fs.getNode("mtx_right").mat(),
                "distortion_right": fs.getNode("dist_right").mat(),
                "rotation_matrix": fs.getNode("R").mat(),
                "translation_vector": fs.getNode("T").mat(),
                "image_size": tuple(
                    fs.getNode("image_size")
                    .mat()
                    .flatten()
                    .astype(int)
                )
            }
        finally:
            fs.release()

    else:
        raise ValueError("Unsupported calibration file format.")

    if any(value is None for value in calibration.values()):
        raise ValueError("Invalid or incomplete calibration file.")

    return calibration



def generate_rectification_maps(
    calibration,
    output_file=STEREO_CALIBRATION_FILE,
    alpha=0.0
):
    image_size = calibration["image_size"]

    # Chessboard object points are measured in millimeters.
    translation_mm = normalize_translation(
        calibration["translation_vector"],
        "mm"
    )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        calibration["camera_matrix_left"],
        calibration["distortion_left"],
        calibration["camera_matrix_right"],
        calibration["distortion_right"],
        image_size,
        calibration["rotation_matrix"],
        translation_mm,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha
    )

    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        calibration["camera_matrix_left"],
        calibration["distortion_left"],
        R1,
        P1,
        image_size,
        cv2.CV_32FC1
    )

    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        calibration["camera_matrix_right"],
        calibration["distortion_right"],
        R2,
        P2,
        image_size,
        cv2.CV_32FC1
    )

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save everything into one unified archive.
    np.savez_compressed(
        output_file,

        # Camera parameters
        K_l=calibration["camera_matrix_left"],
        dist_l=calibration["distortion_left"],
        K_r=calibration["camera_matrix_right"],
        dist_r=calibration["distortion_right"],

        # Stereo parameters
        R=calibration["rotation_matrix"],
        T=translation_mm,

        # Rectification maps
        map_l_x=map_left_x,
        map_l_y=map_left_y,
        map_r_x=map_right_x,
        map_r_y=map_right_y,

        # 3D reconstruction
        Q=Q,

        # Additional metadata
        img_size=np.array(image_size),
        roi_l=np.array(roi1),
        roi_r=np.array(roi2)
    )

    print("\n========== RECTIFICATION RESULTS ==========")
    print("[PASS] Rectification maps generated")
    print("[PASS] Reprojection matrix generated")
    print(f"[PASS] Unified calibration saved to: {output_file}")

    return {
        "map_left_x": map_left_x,
        "map_left_y": map_left_y,
        "map_right_x": map_right_x,
        "map_right_y": map_right_y,
        "Q": Q,
        "image_size": image_size
    }



def rectify_image_pair(left_image, right_image, rectification_file=RECTIFICATION_FILE):
    if left_image is None or right_image is None:
        raise ValueError("One or both input images could not be read.")

    with np.load(rectification_file) as data:
        map_left_x = data["map_l_x"]
        map_left_y = data["map_l_y"]
        map_right_x = data["map_r_x"]
        map_right_y = data["map_r_y"]
        image_size = tuple(data["img_size"].tolist())

    expected_width, expected_height = image_size

    # Check that both images have the expected dimensions
    if left_image.shape[:2] != (expected_height, expected_width):
        raise ValueError("Left image dimensions do not match calibration.")

    if right_image.shape[:2] != (expected_height, expected_width):
        raise ValueError("Right image dimensions do not match calibration.")

    # Apply rectification
    rectified_left = cv2.remap(
        left_image,
        map_left_x,
        map_left_y,
        cv2.INTER_LINEAR
    )

    rectified_right = cv2.remap(
        right_image,
        map_right_x,
        map_right_y,
        cv2.INTER_LINEAR
    )

    return rectified_left, rectified_right


def create_rectification_preview(left_image, right_image, line_spacing=40):
    """
    Create a side-by-side preview with horizontal epipolar guide lines.
    Corresponding features should appear on approximately the same rows
    after rectification.
    """
    if left_image is None or right_image is None:
        raise ValueError("Both stereo images are required.")

    if left_image.shape != right_image.shape:
        raise ValueError("Stereo images must have identical dimensions.")

    if line_spacing <= 0:
        raise ValueError("line_spacing must be positive.")

    left_preview = left_image.copy()
    right_preview = right_image.copy()
    height, width = left_image.shape[:2]

    for y in range(0, height, line_spacing):
        cv2.line(left_preview, (0, y), (width - 1, y), (0, 255, 255), 1)
        cv2.line(right_preview, (0, y), (width - 1, y), (0, 255, 255), 1)

    cv2.putText(
        left_preview, "RECTIFIED LEFT", (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
    )
    cv2.putText(
        right_preview, "RECTIFIED RIGHT", (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
    )

    return np.hstack((left_preview, right_preview))


def calculate_vertical_alignment_error(left_points, right_points):
    """
    Calculate the mean absolute vertical difference between manually
    corresponding points in rectified left/right images.
    """
    left_points = np.asarray(left_points, dtype=np.float32)
    right_points = np.asarray(right_points, dtype=np.float32)

    if left_points.shape != right_points.shape:
        raise ValueError("Left and right point arrays must have the same shape.")

    if left_points.ndim != 2 or left_points.shape[1] != 2 or len(left_points) == 0:
        raise ValueError("Points must have shape (N, 2), with N > 0.")

    vertical_errors = np.abs(left_points[:, 1] - right_points[:, 1])

    return {
        "vertical_errors_px": vertical_errors,
        "mean_vertical_error_px": float(np.mean(vertical_errors)),
        "max_vertical_error_px": float(np.max(vertical_errors))
    }
