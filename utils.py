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


def split_samples(samples: Sequence[SequenceSample], val_ratio: float, seed: int):
    grouped_samples: dict[str, list[SequenceSample]] = defaultdict(list)
    for sample in samples:
        grouped_samples[sample.recording_id].append(sample)

    recording_ids = sorted(grouped_samples.keys())
    rng = random.Random(seed)
    if len(recording_ids) == 1:
        single_group = grouped_samples[recording_ids[0]]
        split_index = int(len(single_group) * (1.0 - val_ratio))
        split_index = min(max(split_index, 1), len(single_group) - 1)
        return single_group[:split_index], single_group[split_index:]

    shuffled_ids = recording_ids[:]
    rng.shuffle(shuffled_ids)
    val_count = int(round(len(shuffled_ids) * val_ratio))
    val_count = min(max(val_count, 1), len(shuffled_ids) - 1)
    val_ids = set(shuffled_ids[:val_count])
    train_samples = [sample for sample in samples if sample.recording_id not in val_ids]
    val_samples = [sample for sample in samples if sample.recording_id in val_ids]
    return train_samples, val_samples


def angular_huber_loss(predictions: torch.Tensor, targets: torch.Tensor, criterion: torch.nn.Module):
    loss = criterion(predictions[:, 0], targets[:, 0])
    return loss, loss.detach()


def compute_mae(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    return {"angular_z_mae": torch.abs(predictions[:, 0] - targets[:, 0]).mean().item()}


def save_json(data: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def save_checkpoint(state: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)
