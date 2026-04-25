from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    dataset_root: str = r"D:\dachuang\test_6\datasets"
    sequence_length: int = 4
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 20
    num_workers: int = 0
    image_size: int = 224
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    experiment_name: str = "resnet18_gru_seq4"
    val_ratio: float = 0.2
    seed: int = 42
    device: str = "auto"
    angular_weight: float = 2.0
    weight_decay: float = 1e-4
    huber_delta: float = 1.0
    gru_hidden_dim: int = 256
    gru_num_layers: int = 1
    dropout: float = 0.0
    max_gap_factor: float = 1.8
    scheduler: str = "plateau"
    early_stopping_patience: int = 8
    min_delta: float = 1e-4
    resume: str = ""
    eval_only: bool = False
    use_augmentation: bool = False
    disable_tensorboard: bool = False
    pretrained_backbone: bool = False
    freeze_backbone: bool = False
    require_nonzero_linear: bool = True
    require_nonzero_angular: bool = False
    min_abs_linear: float = 1e-6
    min_abs_angular: float = 1e-6

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint_dir) / self.experiment_name

    @property
    def log_path(self) -> Path:
        return Path(self.log_dir) / self.experiment_name

    def to_dict(self) -> dict:
        return asdict(self)


def namespace_to_config(args) -> TrainingConfig:
    return TrainingConfig(**vars(args))
