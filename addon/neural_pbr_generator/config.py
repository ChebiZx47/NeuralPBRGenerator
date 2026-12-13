
from pathlib import Path
import os

# Root directory of the installed Blender add-on.
ADDON_DIR = Path(__file__).resolve().parent

# Neural network engine.
ENGINE_DIR = ADDON_DIR / "engine"
INFERENCE_SCRIPT = ENGINE_DIR / "inference.py"
BOOTSTRAP_SCRIPT = ENGINE_DIR / "bootstrap.py"

# Final trained model.
CHECKPOINT = (
    ADDON_DIR
    / "models"
    / "multitask_unet_1024_groupnorm_full_best.pth"
)

# User-writable application directory.
LOCAL_APP_DATA = Path(
    os.environ.get("LOCALAPPDATA", str(Path.home()))
)

APP_DATA_DIR = LOCAL_APP_DATA / "NeuralPBRGenerator"

# Python packages are installed separately from Blender.
PACKAGES_DIR = APP_DATA_DIR / "PythonPackages"

# Default output directory.
OUTPUT_DIR = APP_DATA_DIR / "Output"

# Model settings.
EXPECTED_SIZE = 1024

MAP_FILENAMES = {
    "albedo": "albedo.png",
    "normal": "normal.png",
    "roughness": "roughness.png",
    "height": "height.png",
}

# Dependency versions tested with Blender Python 3.13.
TORCH_VERSION = "2.15.0"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu132"
OPENCV_VERSION = "5.1.0.95"
