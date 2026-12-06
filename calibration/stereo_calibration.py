from pathlib import Path

import cv2
import numpy as np

from calibration.camera_calibration import (
    create_object_points,
    detect_chessboard
)


def load_camera_calibration(calibration_file):
    calibration_file = Path(calibration_file)

    if not calibration_file.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {calibration_file}"
        )

    with np.load(calibration_file) as data:
        return {
            "camera_matrix": data["camera_matrix"].copy(),
            "distortion_coefficients": (
                data["distortion_coefficients"].copy()
            ),
            "image_size": tuple(
                data["image_size"].tolist()
            )
        }


def calibrate_stereo(
    left_image_dir,
    right_image_dir,
    left_calibration_file,
    right_calibration_file,
    output_file
):
    left_image_dir = Path(left_image_dir)
    right_image_dir = Path(right_image_dir)
    output_file = Path(output_file)

    left_calibration = load_camera_calibration(
        left_calibration_file
    )
    right_calibration = load_camera_calibration(
        right_calibration_file
    )

    camera_matrix_left = left_calibration["camera_matrix"]
    dist_coeffs_left = left_calibration["distortion_coefficients"]

    camera_matrix_right = right_calibration["camera_matrix"]
    dist_coeffs_right = right_calibration["distortion_coefficients"]

    image_size = left_calibration["image_size"]

    if image_size != right_calibration["image_size"]:
        raise ValueError(
            "Left and right camera calibration image sizes differ."
        )

    # Find matching image filenames
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    left_images = {
        path.name: path
        for path in left_image_dir.iterdir()
        if path.suffix.lower() in image_extensions
    } if left_image_dir.exists() else {}

    right_images = {
        path.name: path
        for path in right_image_dir.iterdir()
        if path.suffix.lower() in image_extensions
    } if right_image_dir.exists() else {}

    common_names = sorted(
        set(left_images.keys()) & set(right_images.keys())
    )

    if not common_names:
        raise FileNotFoundError(
            "No matching stereo image pairs found."
        )

    # Prepare point collections
    object_points_list = []
    image_points_left = []
    image_points_right = []

    board_object_points = create_object_points()

    # Process synchronized image pairs
    for filename in common_names:

        left_image = cv2.imread(str(left_images[filename]))
        right_image = cv2.imread(str(right_images[filename]))

        if left_image is None or right_image is None:
            print(f"[SKIP] Cannot read image pair: {filename}")
            continue

        if left_image.shape[:2] != right_image.shape[:2]:
            print(f"[SKIP] Different image dimensions: {filename}")
            continue

        current_size = (
            left_image.shape[1],
            left_image.shape[0]
        )

        if current_size != image_size:
            print(f"[SKIP] Unexpected image resolution: {filename}")
            continue

        _, corners_left, found_left = detect_chessboard(
            left_image
        )

        _, corners_right, found_right = detect_chessboard(
            right_image
        )

        if found_left and found_right:

            object_points_list.append(
                board_object_points.copy()
            )

            image_points_left.append(corners_left)
            image_points_right.append(corners_right)

            print(f"[OK] Stereo pair detected: {filename}")

        else:
            print(f"[SKIP] Chessboard not found in pair: {filename}")

    # Validate detected pairs
    if len(object_points_list) < 3:
        raise ValueError(
            "Not enough valid stereo pairs. "
            "Please provide at least 3 valid pairs."
        )

    print(
        f"\nStereo calibration using "
        f"{len(object_points_list)} image pairs..."
    )

    # Set calibration criteria
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-5
    )

    flags = cv2.CALIB_FIX_INTRINSIC

    # Perform stereo calibration
    (
        rms_error,
        camera_matrix_left,
        dist_coeffs_left,
        camera_matrix_right,
        dist_coeffs_right,
        rotation_matrix,
        translation_vector,
        essential_matrix,
        fundamental_matrix
    ) = cv2.stereoCalibrate(
        object_points_list,
        image_points_left,
        image_points_right,
        camera_matrix_left,
        dist_coeffs_left,
        camera_matrix_right,
        dist_coeffs_right,
        image_size,
        criteria=criteria,
        flags=flags
    )

    # Save results
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_file,
        camera_matrix_left=camera_matrix_left,
        distortion_coefficients_left=dist_coeffs_left,
        camera_matrix_right=camera_matrix_right,
        distortion_coefficients_right=dist_coeffs_right,
        rotation_matrix=rotation_matrix,
        translation_vector=translation_vector,
        essential_matrix=essential_matrix,
        fundamental_matrix=fundamental_matrix,
        image_size=np.array(image_size),
        rms_error=rms_error
    )

    # Display results
    print("\n========== STEREO CALIBRATION RESULTS ==========")

    print("\nRotation Matrix (R):")
    print(rotation_matrix)

    print("\nTranslation Vector (T) in millimeters:")
    print(translation_vector)

    print("\nEssential Matrix (E):")
    print(essential_matrix)

    print("\nFundamental Matrix (F):")
    print(fundamental_matrix)

    print(f"\nStereo RMS Error: {rms_error:.4f}")

    print(f"\nResults saved to: {output_file}")

    return {
        "rotation_matrix": rotation_matrix,
        "translation_vector": translation_vector,
        "essential_matrix": essential_matrix,
        "fundamental_matrix": fundamental_matrix,
        "rms_error": rms_error,
        "image_size": image_size
    }
