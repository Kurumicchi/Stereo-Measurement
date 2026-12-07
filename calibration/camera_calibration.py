import cv2
import numpy as np
from pathlib import Path

from config import (
    CHESSBOARD_SIZE,
    SQUARE_SIZE_MM,
    SUBPIX_WINDOW_SIZE,
    SUBPIX_ZERO_ZONE,
    SUBPIX_CRITERIA
)


def create_object_points():
    columns, rows = CHESSBOARD_SIZE

    object_points = np.zeros(
        (rows * columns, 3),
        dtype=np.float32
    )

    object_points[:, :2] = np.mgrid[
        0:columns,
        0:rows
    ].T.reshape(-1, 2)

    object_points *= SQUARE_SIZE_MM

    return object_points


def detect_chessboard(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray,
        CHESSBOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if found:
        corners = cv2.cornerSubPix(
            gray,
            corners,
            SUBPIX_WINDOW_SIZE,
            SUBPIX_ZERO_ZONE,
            SUBPIX_CRITERIA
        )

    return gray, corners, found


def draw_chessboard(image, corners, found):
    result = image.copy()

    if found:
        cv2.drawChessboardCorners(
            result,
            CHESSBOARD_SIZE,
            corners,
            found
        )

    return result




def calibrate_camera(image_dir, output_file=None):
    image_dir = Path(image_dir)
    output_file = Path(output_file)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in image_extensions
    ) if image_dir.exists() else []

    if not image_paths:
        raise FileNotFoundError(
            f"No calibration images found in: {image_dir}"
        )

    object_points_list = []
    image_points_list = []

    image_size = None

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipping unreadable image: {image_path.name}")
            continue

        gray, corners, found = detect_chessboard(image)

        current_size = (gray.shape[1], gray.shape[0])

        if image_size is None:
            image_size = current_size

        elif current_size != image_size:
            print(f"Skipping different image size: {image_path.name}")
            continue

        if found:
            object_points_list.append(
                create_object_points().copy()
            )

            image_points_list.append(corners)

            print(f"[OK] Chessboard detected: {image_path.name}")

        else:
            print(f"[SKIP] Chessboard not found: {image_path.name}")

    if len(object_points_list) < 3:
        raise ValueError(
            "Not enough valid calibration images. "
            "Please provide at least 3 images with detected chessboards."
        )

    print(f"\nCalibrating camera using {len(object_points_list)} images...")

    rms_error, camera_matrix, distortion_coefficients, rvecs, tvecs = (
        cv2.calibrateCamera(
            object_points_list,
            image_points_list,
            image_size,
            None,
            None
        )
    )

    total_error = 0

    for i in range(len(object_points_list)):

        projected_points, _ = cv2.projectPoints(
            object_points_list[i],
            rvecs[i],
            tvecs[i],
            camera_matrix,
            distortion_coefficients
        )

        error = cv2.norm(
            image_points_list[i],
            projected_points,
            cv2.NORM_L2
        ) / len(projected_points)

        total_error += error

    mean_error = total_error / len(object_points_list)

    if output_file is not None:
        output_file = Path(output_file)

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            output_file,
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion_coefficients,
            image_size=np.array(image_size),
            rms_error=rms_error,
            mean_reprojection_error=mean_error
        )

        print(f"\nResults saved to: {output_file}")

    np.savez_compressed(
        output_file,
        camera_matrix=camera_matrix,
        distortion_coefficients=distortion_coefficients,
        image_size=np.array(image_size),
        rms_error=rms_error,
        mean_reprojection_error=mean_error
    )

    print("\n========== CALIBRATION RESULTS ==========")

    print("\nCamera Matrix:")
    print(camera_matrix)

    print("\nDistortion Coefficients:")
    print(distortion_coefficients)

    print(f"\nRMS Reprojection Error: {rms_error:.4f}")
    print(f"Mean Reprojection Error: {mean_error:.4f}")

    return {
        "camera_matrix": camera_matrix,
        "distortion_coefficients": distortion_coefficients,
        "image_size": image_size,
        "rms_error": rms_error,
        "mean_reprojection_error": mean_error
    }