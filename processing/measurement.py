import numpy as np

MM_TO_CM = 10.0

def filter_valid_points(points_3d):
    points = np.asarray(points_3d, dtype=np.float32)

    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError("3D points must have shape (..., 3).")

    points = points.reshape(-1, 3)

    valid_mask = (
        np.all(np.isfinite(points), axis=1)
        & (points[:, 2] > 0)
    )

    return points[valid_mask]


def validate_point(point):
    point = np.asarray(point, dtype=np.float64)

    if point.shape != (3,):
        raise ValueError("A 3D point must contain exactly 3 coordinates.")

    if not np.all(np.isfinite(point)):
        raise ValueError("3D point contains invalid values.")

    if point[2] <= 0:
        raise ValueError("Point depth must be positive.")

    return point


# Position estimation
def estimate_3d_position(points_3d):
    valid_points = filter_valid_points(points_3d)

    if len(valid_points) == 0:
        raise ValueError("No valid 3D points available.")

    return np.median(valid_points, axis=0)

def calculate_distance(point_a, point_b):
    point_a = validate_point(point_a)
    point_b = validate_point(point_b)

    distance_mm = np.linalg.norm(point_b - point_a)

    return float(distance_mm / MM_TO_CM)


def measure_height(top_point, bottom_point):
    return calculate_distance(top_point, bottom_point)


# Dimensions measurement
def measure_dimensions(points_3d):
    valid_points = filter_valid_points(points_3d)

    if len(valid_points) == 0:
        raise ValueError("No valid 3D points available.")

    min_coordinates = np.min(valid_points, axis=0)
    max_coordinates = np.max(valid_points, axis=0)

    dimensions_mm = max_coordinates - min_coordinates

    return {
        "x_cm": float(dimensions_mm[0] / MM_TO_CM),
        "y_cm": float(dimensions_mm[1] / MM_TO_CM),
        "z_cm": float(dimensions_mm[2] / MM_TO_CM),
    }

def measure_region(points_3d, percentile=1.0):
    """
    Measure a selected image region using reconstructed 3D points.

    The percentile range reduces the influence of a small number of
    foreground/background disparity outliers. Coordinates and dimensions
    are returned in centimeters, assuming Q was generated with a baseline
    expressed in millimeters.
    """
    if not 0 <= percentile < 50:
        raise ValueError("percentile must be in the range [0, 50).")

    valid_points = filter_valid_points(points_3d)

    if len(valid_points) < 10:
        raise ValueError(
            "Not enough valid 3D points in this region. "
            "Try a larger ROI or check the disparity."
        )

    lower = np.percentile(valid_points, percentile, axis=0)
    upper = np.percentile(valid_points, 100.0 - percentile, axis=0)
    dimensions_cm = (upper - lower) / MM_TO_CM
    center_cm = np.median(valid_points, axis=0) / MM_TO_CM

    return {
        "x_cm": float(dimensions_cm[0]),
        "y_cm": float(dimensions_cm[1]),
        "z_cm": float(dimensions_cm[2]),
        "depth_cm": float(center_cm[2]),
        "valid_points": int(len(valid_points))
    }
