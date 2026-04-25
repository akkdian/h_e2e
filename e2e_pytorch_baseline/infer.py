from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import EndToEndControlModel
from utils import resolve_device


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for one image sequence.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image_paths", type=str, nargs="+", required=True)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_config = checkpoint.get("config", checkpoint.get("args", {}))
    sequence_length = int(checkpoint_config.get("sequence_length", len(args.image_paths)))

    if len(args.image_paths) != sequence_length:
        raise ValueError(
            f"Expected {sequence_length} image paths based on checkpoint config, but got {len(args.image_paths)}."
        )

    device = resolve_device(args.device)
    model = EndToEndControlModel(
        backbone_name="resnet18",
        temporal_name="gru",
        pretrained_backbone=False,
        gru_hidden_dim=int(checkpoint_config.get("gru_hidden_dim", 256)),
        gru_num_layers=int(checkpoint_config.get("gru_num_layers", 1)),
        dropout=float(checkpoint_config.get("dropout", 0.0)),
        output_dim=2,
        freeze_backbone=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = build_transform(args.image_size)
    frames = []
    for image_path in args.image_paths:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as image:
            frames.append(transform(image.convert("RGB")))

    input_tensor = torch.stack(frames, dim=0).unsqueeze(0).to(device)
    with torch.no_grad():
        prediction = model(input_tensor).squeeze(0).cpu()

    print(f"Predicted linear_x: {prediction[0].item():.6f}")
    print(f"Predicted angular_z: {prediction[1].item():.6f}")


if __name__ == "__main__":
    main()
