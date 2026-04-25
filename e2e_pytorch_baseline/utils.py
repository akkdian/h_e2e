from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from dataset import SequenceSample


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.value = 0.0
        self.average = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.value = value
        self.sum += value * n
        self.count += n
        self.average = self.sum / max(self.count, 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def split_samples(
    samples: Sequence[SequenceSample],
    val_ratio: float,
    seed: int,
) -> tuple[list[SequenceSample], list[SequenceSample]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    grouped_samples: dict[str, list[SequenceSample]] = defaultdict(list)
    for sample in samples:
        grouped_samples[sample.recording_id].append(sample)

    recording_ids = sorted(grouped_samples.keys())
    rng = random.Random(seed)

    if len(recording_ids) == 1:
        single_group = grouped_samples[recording_ids[0]]
        split_index = int(len(single_group) * (1.0 - val_ratio))
        split_index = min(max(split_index, 1), len(single_group) - 1)
        train_samples = single_group[:split_index]
        val_samples = single_group[split_index:]
        return train_samples, val_samples

    shuffled_ids = recording_ids[:]
    rng.shuffle(shuffled_ids)
    val_count = int(round(len(shuffled_ids) * val_ratio))
    val_count = min(max(val_count, 1), len(shuffled_ids) - 1)

    val_ids = set(shuffled_ids[:val_count])
    train_samples = [sample for sample in samples if sample.recording_id not in val_ids]
    val_samples = [sample for sample in samples if sample.recording_id in val_ids]
    return train_samples, val_samples


def weighted_huber_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    criterion: torch.nn.Module,
    angular_weight: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    linear_loss = criterion(predictions[:, 0], targets[:, 0])
    angular_loss = criterion(predictions[:, 1], targets[:, 1])
    total_loss = linear_loss + angular_weight * angular_loss
    return total_loss, linear_loss.detach(), angular_loss.detach()


def compute_mae(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    errors = torch.abs(predictions - targets)
    return {
        "linear_x_mae": errors[:, 0].mean().item(),
        "angular_z_mae": errors[:, 1].mean().item(),
    }


def save_json(data: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def save_checkpoint(state: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)
