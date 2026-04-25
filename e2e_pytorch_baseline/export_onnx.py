from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import EndToEndControlModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export GRU baseline checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic_batch", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config", checkpoint.get("args", {}))

    model = EndToEndControlModel(
        backbone_name="resnet18",
        temporal_name="gru",
        pretrained_backbone=False,
        gru_hidden_dim=int(checkpoint_config.get("gru_hidden_dim", 256)),
        gru_num_layers=int(checkpoint_config.get("gru_num_layers", 1)),
        dropout=float(checkpoint_config.get("dropout", 0.0)),
        output_dim=2,
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    sequence_length = int(checkpoint_config.get("sequence_length", 4))
    image_size = int(checkpoint_config.get("image_size", 224))
    dummy_input = torch.randn(1, sequence_length, 3, image_size, image_size, dtype=torch.float32)

    output_path = Path(args.output) if args.output else checkpoint_path.with_suffix(".onnx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {
            "images": {0: "batch"},
            "outputs": {0: "batch"},
        }

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["outputs"],
        dynamic_axes=dynamic_axes,
    )
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
