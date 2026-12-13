
"""
Run inference with the trained MultiHeadUNet.

Example:
python neural_engine/inference.py --input dataset/processed/Fabric023/albedo.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import MultiHeadUNet


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "multitask_unet_1024_groupnorm_full_best.pth"
)

DEFAULT_SIZE = 1024


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate PBR maps from an Albedo image."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input Albedo image."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the trained model checkpoint."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "inference",
        help="Directory for generated maps."
    )

    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help="Expected square input resolution. Default: 1024."
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device."
    )

    return parser.parse_args()


def get_device(device_name):
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but it is unavailable."
            )
        return torch.device("cuda")

    if device_name == "cpu":
        return torch.device("cpu")

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def extract_state_dict(checkpoint):
    """Extract model weights from a checkpoint."""

    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict()

    if not isinstance(checkpoint, dict):
        raise TypeError("Unsupported checkpoint format.")

    possible_keys = (
        "model_state_dict",
        "state_dict",
        "model",
        "model_state",
        "weights",
    )

    for key in possible_keys:
        value = checkpoint.get(key)

        if isinstance(value, torch.nn.Module):
            return value.state_dict()

        if isinstance(value, dict):
            return value

    if checkpoint and all(
        isinstance(value, torch.Tensor)
        for value in checkpoint.values()
    ):
        return checkpoint

    raise KeyError(
        "Could not find model weights in checkpoint. "
        f"Available keys: {list(checkpoint.keys())}"
    )


def load_model(checkpoint_path, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print(f"Loading checkpoint: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    state_dict = extract_state_dict(checkpoint)

    if state_dict and all(
        key.startswith("module.")
        for key in state_dict.keys()
    ):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    model = MultiHeadUNet(base_channels=32).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Model loaded successfully.")

    return model


def load_input_image(image_path, size):
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    image_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image_bgr is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    original_height, original_width = image_rgb.shape[:2]

    if original_width != size or original_height != size:
        raise ValueError(
            f"Expected an image of {size}x{size}, "
            f"but received {original_width}x{original_height}. "
            "Resize or prepare the image using the dataset "
            "preprocessing pipeline first."
        )

    image_float = image_rgb.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        image_float.transpose(2, 0, 1).copy()
    ).unsqueeze(0)

    return tensor, image_rgb


def save_rgb(path, image_rgb):
    image = np.clip(
        image_rgb * 255.0,
        0,
        255
    ).astype(np.uint8)

    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    if not cv2.imwrite(str(path), image_bgr):
        raise RuntimeError(
            f"Could not save image: {path}"
        )


def save_gray(path, image):
    image = np.clip(
        image * 255.0,
        0,
        255
    ).astype(np.uint8)

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(
            f"Could not save image: {path}"
        )


def save_height16(path, image):
    image = np.clip(
        image,
        0.0,
        1.0
    )

    image = np.round(
        image * 65535.0
    ).astype(np.uint16)

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(
            f"Could not save height map: {path}"
        )


def generate_maps(model, input_tensor, device, output_dir):
    input_tensor = input_tensor.to(device)

    with torch.inference_mode():
        predictions = model(input_tensor)

    required_maps = {
        "albedo",
        "normal",
        "roughness",
        "height",
    }

    if not isinstance(predictions, dict):
        raise TypeError(
            "Model output must be a dictionary of PBR maps."
        )

    missing = required_maps - set(predictions.keys())

    if missing:
        raise KeyError(
            f"Model output is missing maps: {sorted(missing)}"
        )

    # Albedo: RGB, values in [0, 1].
    albedo = predictions["albedo"][0]
    albedo = albedo.clamp(0.0, 1.0)
    albedo = albedo.permute(1, 2, 0).cpu().numpy()

    # Normal: model predicts values in [-1, 1].
    # Normalize vectors before encoding them into RGB.
    normal = predictions["normal"]

    normal = F.normalize(
        normal,
        p=2,
        dim=1,
        eps=1e-6
    )

    normal = normal[0].clamp(-1.0, 1.0)
    normal = (normal + 1.0) * 0.5
    normal = normal.permute(1, 2, 0).cpu().numpy()

    # Roughness: grayscale, values in [0, 1].
    roughness = predictions["roughness"][0, 0]
    roughness = roughness.clamp(0.0, 1.0)
    roughness = roughness.cpu().numpy()

    # Height: 16-bit grayscale output.
    height = predictions["height"][0, 0]
    height = height.clamp(0.0, 1.0)
    height = height.cpu().numpy()

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_rgb(
        output_dir / "albedo.png",
        albedo
    )

    save_rgb(
        output_dir / "normal.png",
        normal
    )

    save_gray(
        output_dir / "roughness.png",
        roughness
    )

    save_height16(
        output_dir / "height.png",
        height
    )

    return {
        "albedo": output_dir / "albedo.png",
        "normal": output_dir / "normal.png",
        "roughness": output_dir / "roughness.png",
        "height": output_dir / "height.png",
    }


def main():
    args = parse_args()

    device = get_device(args.device)

    print("=" * 60)
    print("NEURAL PBR TEXTURE GENERATION")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Input: {args.input}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Resolution: {args.size}x{args.size}")

    model = load_model(
        args.checkpoint,
        device
    )

    input_tensor, _ = load_input_image(
        args.input,
        args.size
    )

    print("Generating PBR maps...")

    output_paths = generate_maps(
        model,
        input_tensor,
        device,
        args.output_dir
    )

    print("\nGenerated maps:")

    for map_name, path in output_paths.items():
        print(f"  {map_name:12s}: {path}")

    print("\nGeneration completed successfully.")


if __name__ == "__main__":
    main()
