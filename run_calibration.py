import argparse

from calibration.camera_calibration import calibrate_camera
from calibration.stereo_calibration import calibrate_stereo
from calibration.rectification import generate_rectification_maps

from config import (
    LEFT_IMAGES_DIR,
    RIGHT_IMAGES_DIR,
    STEREO_LEFT_IMAGES_DIR,
    STEREO_RIGHT_IMAGES_DIR,
    STEREO_CALIBRATION_FILE
)


def main():
    parser = argparse.ArgumentParser(
        description="Run complete stereo camera calibration."
    )

    parser.add_argument(
        "--left-images",
        default=str(LEFT_IMAGES_DIR)
    )

    parser.add_argument(
        "--right-images",
        default=str(RIGHT_IMAGES_DIR)
    )

    parser.add_argument(
        "--stereo-left",
        default=str(STEREO_LEFT_IMAGES_DIR)
    )

    parser.add_argument(
        "--stereo-right",
        default=str(STEREO_RIGHT_IMAGES_DIR)
    )

    args = parser.parse_args()

    print("\n========== LEFT CAMERA CALIBRATION ==========")

    left_calibration = calibrate_camera(
        args.left_images
    )

    print("\n========== RIGHT CAMERA CALIBRATION ==========")

    right_calibration = calibrate_camera(
        args.right_images
    )

    print("\n========== STEREO CALIBRATION ==========")

    stereo_calibration = calibrate_stereo(
        args.stereo_left,
        args.stereo_right,
        left_calibration,
        right_calibration
    )

    print("\n========== RECTIFICATION ==========")

    generate_rectification_maps(
        stereo_calibration,
        STEREO_CALIBRATION_FILE
    )

    print("\n========== CALIBRATION COMPLETED ==========")
    print(f"Final output: {STEREO_CALIBRATION_FILE}")


if __name__ == "__main__":
    main()