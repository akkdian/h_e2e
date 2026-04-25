from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

from dataset import build_sequence_samples


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ONNX GRU baseline on a sequence dataset.")
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--sequence_length", type=int, default=4)
    parser.add_argument("--max_gap_factor", type=float, default=1.8)
    parser.add_argument("--output_csv", type=str, default="")
    parser.add_argument("--output_plot", type=str, default="")
    parser.add_argument("--providers", type=str, nargs="*", default=["CPUExecutionProvider"])
    return parser.parse_args()


def preprocess_image(image_path: str | Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((image_size, image_size))
        image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.transpose(image_array, (2, 0, 1))
    image_array = (image_array - IMAGENET_MEAN) / IMAGENET_STD
    return image_array


def compute_mae(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def save_prediction_plot(rows: list[dict], output_plot: Path) -> None:
    if not rows:
        return

    output_plot.parent.mkdir(parents=True, exist_ok=True)
    x = range(len(rows))

    target_linear_x = [row["target_linear_x"] for row in rows]
    pred_linear_x = [row["pred_linear_x"] for row in rows]
    target_angular_z = [row["target_angular_z"] for row in rows]
    pred_angular_z = [row["pred_angular_z"] for row in rows]

    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(x, target_linear_x, label="target_linear_x", linewidth=1.2)
    axes[0].plot(x, pred_linear_x, label="pred_linear_x", linewidth=1.2)
    axes[0].set_ylabel("linear_x")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(x, target_angular_z, label="target_angular_z", linewidth=1.2)
    axes[1].plot(x, pred_angular_z, label="pred_angular_z", linewidth=1.2)
    axes[1].set_ylabel("angular_z")
    axes[1].set_xlabel("sample index")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    figure.suptitle("ONNX Prediction vs Target")
    figure.tight_layout()
    figure.savefig(output_plot, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    onnx_path = Path(args.onnx)
    dataset_root = Path(args.dataset_root)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    session = ort.InferenceSession(str(onnx_path), providers=args.providers)
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    image_size = int(input_shape[3])

    samples = build_sequence_samples(
        dataset_root=dataset_root,
        sequence_length=args.sequence_length,
        max_gap_factor=args.max_gap_factor,
    )

    output_csv = Path(args.output_csv) if args.output_csv else onnx_path.with_name(
        f"{onnx_path.stem}_{dataset_root.name}_eval.csv"
    )
    output_plot = Path(args.output_plot) if args.output_plot else output_csv.with_suffix(".png")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    linear_errors: list[float] = []
    angular_errors: list[float] = []

    for sample in samples:
        frames = [preprocess_image(image_path, image_size) for image_path in sample.image_paths]
        inputs = np.stack(frames, axis=0)[np.newaxis, ...].astype(np.float32)
        outputs = session.run(None, {input_name: inputs})[0][0]

        pred_linear_x = float(outputs[0])
        pred_angular_z = float(outputs[1])
        target_linear_x = float(sample.target[0])
        target_angular_z = float(sample.target[1])
        linear_error = abs(pred_linear_x - target_linear_x)
        angular_error = abs(pred_angular_z - target_angular_z)

        linear_errors.append(linear_error)
        angular_errors.append(angular_error)
        rows.append(
            {
                "recording_id": sample.recording_id,
                "frame_1": Path(sample.image_paths[0]).name,
                "frame_2": Path(sample.image_paths[1]).name,
                "frame_3": Path(sample.image_paths[2]).name,
                "frame_4": Path(sample.image_paths[3]).name,
                "target_linear_x": target_linear_x,
                "pred_linear_x": pred_linear_x,
                "abs_err_linear_x": linear_error,
                "target_angular_z": target_angular_z,
                "pred_angular_z": pred_angular_z,
                "abs_err_angular_z": angular_error,
            }
        )

    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    save_prediction_plot(rows, output_plot)
    print(f"saved={output_csv}")
    print(f"plot={output_plot}")
    print(f"num_samples={len(rows)}")
    print(f"linear_x_mae={compute_mae(linear_errors):.6f}")
    print(f"angular_z_mae={compute_mae(angular_errors):.6f}")


if __name__ == "__main__":
    main()
