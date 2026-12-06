import argparse
from pathlib import Path

import cv2
import numpy as np

from config import RECTIFICATION_FILE
from calibration.rectification import (
    rectify_image_pair,
    create_rectification_preview,
)
from processing.disparity import compute_disparity, normalize_disparity
from processing.depth import reproject_to_3d
from processing.measurement import measure_region


def open_stereo_sources(args):
    if args.left_video and args.right_video:
        left_cap = cv2.VideoCapture(args.left_video)
        right_cap = cv2.VideoCapture(args.right_video)
        if not left_cap.isOpened() or not right_cap.isOpened():
            left_cap.release()
            right_cap.release()
            raise RuntimeError("Could not open both left/right video files.")
        return left_cap, right_cap, "separate"

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        return cap, None, "side_by_side"

    raise ValueError("Provide --video OR both --left-video and --right-video.")


def read_stereo_pair(left_cap, right_cap, source_mode):
    ok_left, left = left_cap.read()
    if not ok_left:
        return None, None

    if source_mode == "separate":
        ok_right, right = right_cap.read()
        if not ok_right:
            return None, None
    else:
        frame = left
        height, width = frame.shape[:2]
        if width % 2:
            raise ValueError(
                "Side-by-side video width must be even. "
                "Check the camera recording layout."
            )
        half = width // 2
        left, right = frame[:, :half], frame[:, half:]

    if left.shape != right.shape:
        raise ValueError("Left and right frames must have matching dimensions.")

    return left, right


def select_measurement_regions(left_image):
    print("\\nSelect the PERSON region, then press ENTER or SPACE.")
    person = cv2.selectROI(
        "Select PERSON - press ENTER to confirm",
        left_image,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyWindow("Select PERSON - press ENTER to confirm")

    print("Select the OBJECT region, then press ENTER or SPACE.")
    obj = cv2.selectROI(
        "Select OBJECT - press ENTER to confirm",
        left_image,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyWindow("Select OBJECT - press ENTER to confirm")

    person = tuple(map(int, person))
    obj = tuple(map(int, obj))

    if person[2] <= 0 or person[3] <= 0:
        raise ValueError("Person ROI selection was cancelled or empty.")
    if obj[2] <= 0 or obj[3] <= 0:
        raise ValueError("Object ROI selection was cancelled or empty.")

    return person, obj


def crop_3d_region(points_3d, bbox):
    x, y, width, height = bbox
    return points_3d[y:y + height, x:x + width]


def draw_measurement(frame, bbox, label, result, color):
    x, y, width, height = bbox
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)

    if label == "PERSON":
        line = f"Height (camera Y): {result['y_cm']:.1f} cm"
    else:
        line = (
            f"X/Y/Z: {result['x_cm']:.1f}/"
            f"{result['y_cm']:.1f}/{result['z_cm']:.1f} cm"
        )

    cv2.putText(
        frame, label, (x, max(20, y - 28)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2
    )
    cv2.putText(
        frame, line, (x, max(42, y - 7)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2
    )


def main():
    parser = argparse.ArgumentParser(
        description="Measure a person and a held object using stereo video."
    )
    parser.add_argument("--video", help="One side-by-side stereo video.")
    parser.add_argument("--left-video", help="Left camera video (use with --right-video).")
    parser.add_argument("--right-video", help="Right camera video (use with --left-video).")
    parser.add_argument(
        "--rectification",
        default=str(RECTIFICATION_FILE),
        help="Path to your own rectification_maps.npz."
    )
    parser.add_argument(
        "--save-output",
        default="",
        help="Optional path for an annotated output video."
    )
    parser.add_argument(
        "--show-rectification",
        action="store_true",
        help="Show rectified stereo images with horizontal guide lines."
    )
    args = parser.parse_args()

    if bool(args.video) == bool(args.left_video or args.right_video):
        parser.error("Choose --video OR the pair --left-video and --right-video.")
    if bool(args.left_video) != bool(args.right_video):
        parser.error("Both --left-video and --right-video are required together.")

    rectification_file = Path(args.rectification)
    if not rectification_file.exists():
        raise FileNotFoundError(
            f"Rectification file not found: {rectification_file}\\n"
            "Run your own camera/stereo calibration and rectification first."
        )

    left_cap, right_cap, source_mode = open_stereo_sources(args)
    writer = None

    try:
        left_raw, right_raw = read_stereo_pair(
            left_cap, right_cap, source_mode
        )
        if left_raw is None:
            raise RuntimeError("The input video contains no readable frames.")

        left_rect, right_rect = rectify_image_pair(
            left_raw, right_raw, rectification_file
        )

        if args.show_rectification:
            preview = create_rectification_preview(left_rect, right_rect)
            cv2.imshow("Rectification check - corresponding points should align by row", preview)
            cv2.waitKey(0)
            cv2.destroyWindow(
                "Rectification check - corresponding points should align by row"
            )

        person_roi, object_roi = select_measurement_regions(left_rect)

        frame_index = 0
        current_pair = (left_rect, right_rect)

        while current_pair[0] is not None:
            left_rect, right_rect = current_pair

            disparity = compute_disparity(left_rect, right_rect)
            points_3d = reproject_to_3d(disparity, rectification_file)

            display = left_rect.copy()
            try:
                person_result = measure_region(
                    crop_3d_region(points_3d, person_roi)
                )
                object_result = measure_region(
                    crop_3d_region(points_3d, object_roi)
                )

                draw_measurement(
                    display, person_roi, "PERSON", person_result, (0, 255, 0)
                )
                draw_measurement(
                    display, object_roi, "OBJECT", object_result, (255, 150, 0)
                )

                cv2.putText(
                    display,
                    f"Person depth: {person_result['depth_cm']:.1f} cm",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
                )
                cv2.putText(
                    display,
                    f"Object depth: {object_result['depth_cm']:.1f} cm",
                    (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
                )

                print(
                    f"Frame {frame_index}: "
                    f"person height={person_result['y_cm']:.2f} cm, "
                    f"person distance={person_result['depth_cm']:.2f} cm, "
                    f"object X/Y/Z={object_result['x_cm']:.2f}/"
                    f"{object_result['y_cm']:.2f}/{object_result['z_cm']:.2f} cm"
                )

            except ValueError as error:
                cv2.putText(
                    display,
                    "Measurement unavailable - check ROI/disparity",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                )
                print(f"Frame {frame_index}: measurement unavailable: {error}")

            disparity_view = normalize_disparity(disparity)
            cv2.imshow("Stereo measurement", display)
            cv2.imshow("Disparity", disparity_view)

            if args.save_output:
                if writer is None:
                    output_path = Path(args.save_output)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    fps = left_cap.get(cv2.CAP_PROP_FPS)
                    if source_mode == "separate":
                        fps = left_cap.get(cv2.CAP_PROP_FPS)
                    if not np.isfinite(fps) or fps <= 0:
                        fps = 25.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(output_path), fourcc, fps,
                        (display.shape[1], display.shape[0])
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create output video: {output_path}")
                writer.write(display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            current_pair = read_stereo_pair(
                left_cap, right_cap, source_mode
            )
            if current_pair[0] is not None:
                current_pair = rectify_image_pair(
                    current_pair[0], current_pair[1], rectification_file
                )
            frame_index += 1

    finally:
        left_cap.release()
        if right_cap is not None:
            right_cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
