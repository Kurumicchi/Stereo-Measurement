import cv2
import numpy as np

from typing import Sequence


# Bounding box (x, y, width, height)
BBox = tuple[int, int, int, int]


# BRG input
def validate_frame(frame: np.ndarray) -> None:
    if frame is None:
        raise ValueError("Input frame cannot be None.")

    if not isinstance(frame, np.ndarray):
        raise ValueError("Input frame must be a NumPy array.")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Input frame must be a BGR image.")

    if frame.dtype != np.uint8:
        raise ValueError("Input frame must have uint8 data type.")


def validate_bbox(
    bbox: Sequence[float],
    frame_shape: Sequence[int]
) -> bool:
    if bbox is None or len(bbox) != 4:
        return False

    if len(frame_shape) < 2:
        return False

    if not all(np.isfinite(value) for value in bbox):
        return False

    x, y, width, height = bbox

    frame_height, frame_width = frame_shape[:2]

    if width <= 0 or height <= 0:
        return False

    if x < 0 or y < 0:
        return False

    if x + width > frame_width:
        return False

    if y + height > frame_height:
        return False

    return True


def filter_boxes(
    boxes: Sequence[Sequence[float]],
    frame_shape: Sequence[int],
    min_width: int = 1,
    min_height: int = 1,
    min_area: int = 0
) -> list[BBox]:
    filtered_boxes = []

    for box in boxes:

        if not validate_bbox(box, frame_shape):
            continue

        x, y, width, height = map(int, box)

        if width < min_width:
            continue

        if height < min_height:
            continue

        if width * height < min_area:
            continue

        filtered_boxes.append((x, y, width, height))

    return filtered_boxes


def draw_boxes(
    frame: np.ndarray,
    boxes: Sequence[Sequence[float]],
    labels: Sequence[str | None] | None = None,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    validate_frame(frame)

    if labels is not None and len(labels) != len(boxes):
        raise ValueError("Number of labels must match number of boxes.")

    if thickness < 1:
        raise ValueError("Thickness must be at least 1.")

    output = frame.copy()

    for index, box in enumerate(boxes):

        if not validate_bbox(box, frame.shape):
            continue

        x, y, width, height = map(int, box)

        top_left = (x, y)
        bottom_right = (x + width, y + height)

        cv2.rectangle(
            output,
            top_left,
            bottom_right,
            color,
            thickness
        )

        if labels is not None and labels[index]:

            cv2.putText(
                output,
                labels[index],
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return output