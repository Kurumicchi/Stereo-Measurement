from pathlib import Path

# ========================= PATHS =========================

PROJECT_ROOT = Path(__file__).resolve().parent

CALIBRATION_DIR = PROJECT_ROOT / "calibration"
DATA_DIR = PROJECT_ROOT / "data"

CALIBRATION_IMAGES_DIR = DATA_DIR / "calibration_images"
LEFT_IMAGES_DIR = CALIBRATION_IMAGES_DIR / "left"
RIGHT_IMAGES_DIR = CALIBRATION_IMAGES_DIR / "right"

CALIBRATION_RESULTS_DIR = DATA_DIR / "calibration_results"

STEREO_LEFT_IMAGES_DIR = CALIBRATION_IMAGES_DIR / "stereo_left"
STEREO_RIGHT_IMAGES_DIR = CALIBRATION_IMAGES_DIR / "stereo_right"

# ========================= CALIBRATION =========================

STEREO_CALIBRATION_FILE = (
    CALIBRATION_RESULTS_DIR / "stereo_calibration.npz"
)

RECTIFICATION_FILE = STEREO_CALIBRATION_FILE

# ========================= DISPARITY =========================

NUM_DISPARITIES = 128 # divisible by 16
BLOCK_SIZE = 5 # odd number >= 1

DISPARITY_RESULTS_DIR = DATA_DIR / "disparity_results"
DISPARITY_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================= CHESSBOARD =========================

# Inner corners (columns, rows)
CHESSBOARD_SIZE = (9, 6) # Placeholder

# Millimeters
SQUARE_SIZE_MM = 25.0 # Placeholder


# ========================= IMAGE PROCESSING =========================

SUBPIX_WINDOW_SIZE = (11, 11)
SUBPIX_ZERO_ZONE = (-1, -1)

SUBPIX_CRITERIA = (
    3,  # EPS + MAX_ITER
    30,
    0.001
)
