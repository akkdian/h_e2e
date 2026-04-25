from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot prediction vs target curves from inference CSV.")
    parser.add_argument("--csv", type=str, required=True, help="Path to sampled inference CSV.")
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional output PNG path. Defaults to CSV path with .png suffix.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Prediction vs Target Curves",
        help="Plot title.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    dataframe = pd.read_csv(csv_path)
    if dataframe.empty:
        raise ValueError(f"No rows found in CSV: {csv_path}")

    output_path = Path(args.output) if args.output else csv_path.with_suffix(".png")

    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    x = range(len(dataframe))

    axes[0].plot(x, dataframe["pred_linear_x"], label="pred_linear_x", linewidth=1.5)
    if "target_linear_x" in dataframe.columns:
        axes[0].plot(x, dataframe["target_linear_x"], label="target_linear_x", linewidth=1.2)
    axes[0].set_ylabel("linear_x")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(x, dataframe["pred_angular_z"], label="pred_angular_z", linewidth=1.5)
    if "target_angular_z" in dataframe.columns:
        axes[1].plot(x, dataframe["target_angular_z"], label="target_angular_z", linewidth=1.2)
    axes[1].set_ylabel("angular_z")
    axes[1].set_xlabel("sample index")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    figure.suptitle(args.title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
