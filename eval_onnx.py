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
    parser = argparse.ArgumentParser(description="Evaluate ONNX GRU v1.2 on a sequence dataset.")
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--sequence_length", type=int, default=4)
    parser.add_argument("--max_gap_factor", type=float, default=1.8)
    parser.add_argument("--min_abs_linear", type=float, default=1e-6)
    parser.add_argument("--output_csv", type=str, default="")
    parser.add_argument("--output_plot", type=str, default="")
    parser.add_argument(
        "--providers",
        type=str,
        nargs="*",
        default=["CUDAExecutionProvider", "CPUExecutionProvider"],
        help="ONNX Runtime providers in priority order. Default prefers CUDA and falls back to CPU.",
    )
    return parser.parse_args()


def preprocess_image(image_path: str | Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((image_size, image_size))
        image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.transpose(image_array, (2, 0, 1))
    image_array = (image_array - IMAGENET_MEAN) / IMAGENET_STD
    return image_array


def save_prediction_plot(rows: list[dict], output_plot: Path) -> None:
    if not rows:
        return
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    x = range(len(rows))
    target_angular_z = [row["target_angular_z"] for row in rows]
    pred_angular_z = [row["pred_angular_z"] for row in rows]
    plt.figure(figsize=(14, 6))
    plt.plot(x, target_angular_z, label="target_angular_z", linewidth=1.2)
    plt.plot(x, pred_angular_z, label="pred_angular_z", linewidth=1.2)
    plt.xlabel("sample index")
    plt.ylabel("angular_z")
    plt.title("ONNX Prediction vs Target")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_plot, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    onnx_path = Path(args.onnx)
    dataset_root = Path(args.dataset_root)
    available_providers = ort.get_available_providers()
    providers = [provider for provider in args.providers if provider in available_providers]
    if not providers:
        raise RuntimeError(
            f"No requested providers are available. requested={args.providers}, available={available_providers}"
        )
    if args.providers and args.providers[0] == "CUDAExecutionProvider" and providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "CUDAExecutionProvider is not available. Please install a CUDA-enabled ONNX Runtime "
            "(onnxruntime-gpu) and ensure CUDA/cuDNN are correctly configured."
        )

    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    image_size = int(input_shape[3])

    samples = build_sequence_samples(args.dataset_root, args.sequence_length, args.max_gap_factor, args.min_abs_linear)
    output_csv = Path(args.output_csv) if args.output_csv else onnx_path.with_name(f"{onnx_path.stem}_{dataset_root.name}_eval.csv")
    output_plot = Path(args.output_plot) if args.output_plot else output_csv.with_suffix(".png")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    angular_errors: list[float] = []
    for sample in samples:
        frames = [preprocess_image(image_path, image_size) for image_path in sample.image_paths]
        inputs = np.stack(frames, axis=0)[np.newaxis, ...].astype(np.float32)
        pred_angular_z = float(session.run(None, {input_name: inputs})[0][0][0])
        error = abs(pred_angular_z - sample.angular_z)
        angular_errors.append(error)
        rows.append(
            {
                "recording_id": sample.recording_id,
                "frame_1": Path(sample.image_paths[0]).name,
                "frame_2": Path(sample.image_paths[1]).name,
                "frame_3": Path(sample.image_paths[2]).name,
                "frame_4": Path(sample.image_paths[3]).name,
                "target_angular_z": sample.angular_z,
                "pred_angular_z": pred_angular_z,
                "abs_err_angular_z": error,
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
    print(f"providers={session.get_providers()}")
    print(f"num_samples={len(rows)}")
    print(f"angular_z_mae={float(np.mean(angular_errors)) if angular_errors else float('nan'):.6f}")


if __name__ == "__main__":
    main()
