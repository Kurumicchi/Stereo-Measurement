import argparse
from pathlib import Path

from calibration.camera_calibration import calibrate_camera
from calibration.stereo_calibration import calibrate_stereo
from calibration.rectification import generate_rectification_maps
from config import (
    LEFT_IMAGES_DIR,
    RIGHT_IMAGES_DIR,
    STEREO_LEFT_IMAGES_DIR,
    STEREO_RIGHT_IMAGES_DIR,
    CALIBRATION_RESULTS_DIR,
)


def main():
    parser = argparse.ArgumentParser(
        description="Run individual camera calibration, stereo calibration and rectification."
    )
    parser.add_argument("--left-images", default=str(LEFT_IMAGES_DIR))
    parser.add_argument("--right-images", default=str(RIGHT_IMAGES_DIR))
    parser.add_argument("--stereo-left", default=str(STEREO_LEFT_IMAGES_DIR))
    parser.add_argument("--stereo-right", default=str(STEREO_RIGHT_IMAGES_DIR))
    args = parser.parse_args()

    results_dir = Path(CALIBRATION_RESULTS_DIR)
    left_file = results_dir / "left_camera.npz"
    right_file = results_dir / "right_camera.npz"
    stereo_file = results_dir / "stereo_calibration.npz"
    rectification_file = results_dir / "rectification_maps.npz"

    calibrate_camera(args.left_images, left_file)
    calibrate_camera(args.right_images, right_file)

    calibrate_stereo(
        args.stereo_left,
        args.stereo_right,
        left_file,
        right_file,
        stereo_file
    )

    generate_rectification_maps(
        stereo_file,
        rectification_file,
        # The calibration object points are generated in millimeters
        # from SQUARE_SIZE_MM, so OpenCV returns T in millimeters.
        translation_unit="mm"
    )

    print("\\nCalibration pipeline completed.")
    print(f"Rectification maps: {rectification_file}")


if __name__ == "__main__":
    main()
