from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


REQUIRED_COLUMNS = {"image_file", "linear_x", "angular_z"}
SORT_CANDIDATES = ("image_stamp_ns", "image_receive_time_ns")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class SequenceSample:
    recording_id: str
    image_paths: List[str]
    linear_x: float
    angular_z: float
    timestamps_ns: List[int]


def discover_recording_dirs(dataset_root: str | Path) -> List[Path]:
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if (root / "frames.csv").exists() and (root / "images").exists():
        return [root]

    recording_dirs = [
        path
        for path in sorted(root.iterdir())
        if path.is_dir() and (path / "frames.csv").exists() and (path / "images").exists()
    ]
    if not recording_dirs:
        raise FileNotFoundError(f"No recording folder with frames.csv and images/ found under: {root}")
    return recording_dirs


def _resolve_image_path(images_dir: Path, image_file: str) -> Optional[Path]:
    raw_name = str(image_file).strip()
    if not raw_name:
        return None

    candidate = images_dir / raw_name
    if candidate.exists():
        return candidate

    stem = Path(raw_name).stem if Path(raw_name).suffix else raw_name
    for extension in IMAGE_EXTENSIONS:
        fallback = images_dir / f"{stem}{extension}"
        if fallback.exists():
            return fallback
    return None


def _is_readable_image(image_path: Path, cache: dict[Path, bool]) -> bool:
    cached = cache.get(image_path)
    if cached is not None:
        return cached

    try:
        with Image.open(image_path) as image:
            image.verify()
        cache[image_path] = True
    except (OSError, ValueError):
        cache[image_path] = False
    return cache[image_path]


def _load_frames_csv(recording_dir: Path) -> tuple[pd.DataFrame, str]:
    frames_path = recording_dir / "frames.csv"
    dataframe = pd.read_csv(frames_path, dtype={"image_file": str})

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"{frames_path} is missing required columns: {sorted(missing_columns)}")

    sort_key = next((column for column in SORT_CANDIDATES if column in dataframe.columns), None)
    if sort_key is None:
        raise ValueError(f"{frames_path} must contain one of {SORT_CANDIDATES} for time ordering.")

    dataframe = dataframe.copy()
    dataframe["linear_x"] = pd.to_numeric(dataframe["linear_x"], errors="coerce")
    dataframe["angular_z"] = pd.to_numeric(dataframe["angular_z"], errors="coerce")
    dataframe[sort_key] = pd.to_numeric(dataframe[sort_key], errors="coerce")
    dataframe = dataframe.dropna(subset=["image_file", "linear_x", "angular_z", sort_key])
    dataframe = dataframe.sort_values(sort_key).reset_index(drop=True)
    dataframe[sort_key] = dataframe[sort_key].astype(np.int64)
    return dataframe, sort_key


def build_sequence_samples(
    dataset_root: str | Path,
    sequence_length: int = 4,
    max_gap_factor: float = 1.8,
    min_abs_linear: float = 1e-6,
) -> List[SequenceSample]:
    samples: List[SequenceSample] = []
    image_validity_cache: dict[Path, bool] = {}
    for recording_dir in discover_recording_dirs(dataset_root):
        dataframe, sort_key = _load_frames_csv(recording_dir)
        if len(dataframe) < sequence_length:
            continue

        timestamps = dataframe[sort_key].to_numpy(dtype=np.int64)
        deltas = np.diff(timestamps)
        positive_deltas = deltas[deltas > 0]
        expected_gap = float(np.median(positive_deltas)) if len(positive_deltas) > 0 else None
        images_dir = recording_dir / "images"

        for end_index in range(sequence_length - 1, len(dataframe)):
            start_index = end_index - sequence_length + 1
            window = dataframe.iloc[start_index : end_index + 1]
            window_timestamps = timestamps[start_index : end_index + 1]
            gap_deltas = np.diff(window_timestamps)

            if len(gap_deltas) > 0 and np.any(gap_deltas <= 0):
                continue
            if (
                expected_gap is not None
                and expected_gap > 0
                and len(gap_deltas) > 0
                and np.any(gap_deltas > expected_gap * max_gap_factor)
            ):
                continue

            last_row = window.iloc[-1]
            linear_x = float(last_row["linear_x"])
            if abs(linear_x) <= min_abs_linear:
                continue

            image_paths: List[str] = []
            valid_window = True
            for image_file in window["image_file"].tolist():
                image_path = _resolve_image_path(images_dir, image_file)
                if image_path is None or not _is_readable_image(image_path, image_validity_cache):
                    valid_window = False
                    break
                image_paths.append(str(image_path))
            if not valid_window:
                continue

            samples.append(
                SequenceSample(
                    recording_id=recording_dir.name,
                    image_paths=image_paths,
                    linear_x=linear_x,
                    angular_z=float(last_row["angular_z"]),
                    timestamps_ns=window_timestamps.tolist(),
                )
            )

    if not samples:
        raise RuntimeError("No valid sequence samples were built.")
    return samples


class ImageSequenceDataset(Dataset):
    def __init__(self, samples: Sequence[SequenceSample], transform: Optional[Callable] = None) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        frames: List[torch.Tensor] = []
        for image_path in sample.image_paths:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                if self.transform is None:
                    raise ValueError("A transform must be provided.")
                frames.append(self.transform(image))
        frame_tensor = torch.stack(frames, dim=0)
        target_tensor = torch.tensor([sample.angular_z], dtype=torch.float32)
        return frame_tensor, target_tensor
