import cv2
import numpy as np


def select_stereo_points(
    left_image: np.ndarray,
    right_image: np.ndarray,
    labels: list[str],
    window_name: str = "Stereo Point Selection",
    max_display_width: int = 1600,
) -> dict | None:
    """
    Selection order:
        1. Click a point in the left image.
        2. Click the same physical point in the right image.
        3. Repeat for every label.

        Enter     - Confirm selection
        Backspace - Undo last point
        Esc       - Cancel selection
    """

    # Validate inputs
    if left_image is None or right_image is None:
        raise ValueError("Stereo images cannot be None.")

    if not isinstance(left_image, np.ndarray):
        raise ValueError("Left image must be a NumPy array.")

    if not isinstance(right_image, np.ndarray):
        raise ValueError("Right image must be a NumPy array.")

    if left_image.dtype != np.uint8 or right_image.dtype != np.uint8:
        raise ValueError("Images must use uint8 data type.")

    if left_image.ndim != 3 or right_image.ndim != 3:
        raise ValueError("Images must be BGR images.")

    if left_image.shape[2] != 3 or right_image.shape[2] != 3:
        raise ValueError("Images must have three color channels.")

    if left_image.shape != right_image.shape:
        raise ValueError("Left and right images must have matching dimensions.")

    if not labels:
        raise ValueError("At least one point label is required.")

    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("All labels must be non-empty strings.")

    if len(set(labels)) != len(labels):
        raise ValueError("Point labels must be unique.")

    if max_display_width <= 0:
        raise ValueError("Maximum display width must be positive.")

    image_height, image_width = left_image.shape[:2]

    # Resize images to fit the display
    scale = min(1.0, max_display_width / (2 * image_width))

    display_width = max(1, round(image_width * scale))
    display_height = max(1, round(image_height * scale))

    scale_x = display_width / image_width
    scale_y = display_height / image_height

    left_display = cv2.resize(
        left_image,
        (display_width, display_height)
    )

    right_display = cv2.resize(
        right_image,
        (display_width, display_height)
    )

    # Store selected coordinates
    selected = []

    state = {
        "status": "Select the first point in the LEFT image."
    }

    def render() -> np.ndarray:
        canvas = np.hstack([
            left_display.copy(),
            right_display.copy()
        ])

        # Draw selected points
        for index, (side, x, y) in enumerate(selected):
            display_x = round(x * scale_x)
            display_y = round(y * scale_y)

            if side == "right":
                display_x += display_width

            cv2.circle(
                canvas,
                (display_x, display_y),
                6,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                canvas,
                f"{labels[index // 2]}",
                (display_x + 8, display_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        # Determine the next expected selection
        point_index = len(selected) // 2

        if point_index < len(labels):
            if len(selected) % 2 == 0:
                instruction = (
                    f"LEFT: Select {labels[point_index]}"
                )
            else:
                instruction = (
                    f"RIGHT: Select {labels[point_index]}"
                )
        else:
            instruction = "All points selected. Press ENTER to confirm."

        cv2.putText(
            canvas,
            instruction,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            canvas,
            state["status"],
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Image labels
        cv2.putText(
            canvas,
            "LEFT CAMERA",
            (15, display_height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            canvas,
            "RIGHT CAMERA",
            (display_width + 15, display_height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return canvas

    def mouse_callback(event, x, y, flags, param):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        point_index = len(selected) // 2

        if point_index >= len(labels):
            return

        expected_side = (
            "left" if len(selected) % 2 == 0 else "right"
        )

        if x < display_width:
            clicked_side = "left"
            local_x = x
        else:
            clicked_side = "right"
            local_x = x - display_width

        if clicked_side != expected_side:
            state["status"] = (
                f"Please select this point in the {expected_side.upper()} image."
            )
            return

        original_x = round(local_x / scale_x)
        original_y = round(y / scale_y)

        # Keep coordinates inside the original image
        original_x = int(np.clip(original_x, 0, image_width - 1))
        original_y = int(np.clip(original_y, 0, image_height - 1))

        selected.append((
            clicked_side,
            original_x,
            original_y
        ))

        if clicked_side == "left":
            state["status"] = (
                f"Now select {labels[point_index]} in the RIGHT image."
            )
        else:
            next_index = point_index + 1

            if next_index < len(labels):
                state["status"] = (
                    f"Next point: {labels[next_index]} in the LEFT image."
                )
            else:
                state["status"] = "All points selected."

    # Open selection window
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, mouse_callback)

    result = None

    try:
        while True:
            cv2.imshow(window_name, render())

            key = cv2.waitKey(20) & 0xFF

            # Escape: cancel selection
            if key == 27:
                break

            # Backspace: undo last selection
            elif key in (8, 127):
                if selected:
                    selected.pop()
                    state["status"] = "Last point removed."

            # Enter: confirm selection
            elif key in (10, 13):
                if len(selected) == len(labels) * 2:
                    left_points = np.array(
                        [point[1:] for point in selected[::2]],
                        dtype=np.float32
                    )

                    right_points = np.array(
                        [point[1:] for point in selected[1::2]],
                        dtype=np.float32
                    )

                    result = {
                        "labels": tuple(labels),
                        "left": left_points,
                        "right": right_points,
                    }

                    break

                state["status"] = "Please select all points first."

    finally:
        cv2.destroyWindow(window_name)

    return result
