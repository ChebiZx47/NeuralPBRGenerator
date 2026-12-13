
import argparse
import os
import subprocess
import sys
from pathlib import Path


TORCH_VERSION = "2.15.0"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu132"
OPENCV_VERSION = "5.1.0.95"


def log(message):
    print(f"[Neural PBR] {message}", flush=True)


def run_command(command, description):
    log(description)

    result = subprocess.run(
        command,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{description} failed with exit code "
            f"{result.returncode}."
        )


def check_dependencies(packages_dir):
    """Check whether all required packages can be imported."""

    code = (
        "import torch, cv2, numpy; "
        "print('Torch:', torch.__version__); "
        "print('OpenCV:', cv2.__version__); "
        "print('NumPy:', numpy.__version__)"
    )

    env = os.environ.copy()
    old_path = env.get("PYTHONPATH", "")

    env["PYTHONPATH"] = (
        str(packages_dir)
        + (os.pathsep + old_path if old_path else "")
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0:
        log("Required libraries are already installed.")
        log(result.stdout.strip())
        return True

    return False


def install_dependencies(packages_dir):
    """Install PyTorch, its dependencies and OpenCV."""

    packages_dir.mkdir(parents=True, exist_ok=True)

    pip_base = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--target",
        str(packages_dir),
        "--upgrade",
        "--no-warn-script-location",
    ]

    # Install CUDA-enabled PyTorch without automatic dependencies.
    run_command(
        pip_base
        + [
            "--no-deps",
            "--index-url",
            TORCH_INDEX_URL,
            f"torch=={TORCH_VERSION}",
        ],
        "Downloading and installing PyTorch with CUDA support...",
    )

    # Install PyTorch dependencies from PyPI.
    run_command(
        pip_base
        + [
            "filelock",
            "typing_extensions",
            "sympy",
            "networkx",
            "jinja2",
            "fsspec",
            "setuptools",
        ],
        "Installing PyTorch dependencies...",
    )

    # Install OpenCV without changing Blender's NumPy.
    run_command(
        pip_base
        + [
            "--no-deps",
            f"opencv-python=={OPENCV_VERSION}",
        ],
        "Downloading and installing OpenCV...",
    )

    if not check_dependencies(packages_dir):
        raise RuntimeError(
            "Dependency installation finished, "
            "but required libraries cannot be imported."
        )

    log("All dependencies have been installed successfully.")


def run_inference(args, packages_dir):
    """Launch the neural network inference process."""

    env = os.environ.copy()
    old_path = env.get("PYTHONPATH", "")

    env["PYTHONPATH"] = (
        str(packages_dir)
        + (os.pathsep + old_path if old_path else "")
    )

    command = [
        sys.executable,
        str(args.inference),
        "--input",
        str(args.input),
        "--checkpoint",
        str(args.checkpoint),
        "--output-dir",
        str(args.output_dir),
        "--size",
        str(args.size),
        "--device",
        "auto",
    ]

    log("Starting PBR generation...")

    result = subprocess.run(
        command,
        cwd=str(args.engine),
        env=env,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Inference failed with exit code {result.returncode}."
        )

    log("PBR generation completed successfully.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--inference", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--packages", required=True)
    parser.add_argument("--size", type=int, default=1024)

    args = parser.parse_args()

    packages_dir = Path(args.packages).resolve()

    if not Path(args.input).is_file():
        raise FileNotFoundError(
            f"Input image not found: {args.input}"
        )

    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {args.checkpoint}"
        )

    if not Path(args.inference).is_file():
        raise FileNotFoundError(
            f"Inference script not found: {args.inference}"
        )

    if not check_dependencies(packages_dir):
        install_dependencies(packages_dir)

    run_inference(args, packages_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"ERROR: {exc}")
        raise
