from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from config import TrainingConfig, namespace_to_config
from dataset import ImageSequenceDataset, build_sequence_samples
from model import EndToEndControlModel
from utils import (
    AverageMeter,
    compute_mae,
    resolve_device,
    save_checkpoint,
    save_json,
    set_seed,
    split_samples,
    weighted_huber_loss,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> TrainingConfig:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(
        description="Train a minimal end-to-end control baseline in a config-driven style."
    )
    parser.add_argument(
        "--dataset_root",
        "--data_dir",
        dest="dataset_root",
        type=str,
        default=defaults.dataset_root,
        help="Single recording directory or a parent directory containing multiple recordings.",
    )
    parser.add_argument("--sequence_length", type=int, default=defaults.sequence_length)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning_rate", "--lr", dest="learning_rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--num_epochs", "--epochs", dest="num_epochs", type=int, default=defaults.num_epochs)
    parser.add_argument("--num_workers", type=int, default=defaults.num_workers)
    parser.add_argument("--image_size", type=int, default=defaults.image_size)
    parser.add_argument("--checkpoint_dir", "--save_dir", dest="checkpoint_dir", type=str, default=defaults.checkpoint_dir)
    parser.add_argument("--log_dir", type=str, default=defaults.log_dir)
    parser.add_argument("--experiment_name", "--model_name", dest="experiment_name", type=str, default=defaults.experiment_name)
    parser.add_argument("--val_ratio", type=float, default=defaults.val_ratio)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--angular_weight", type=float, default=defaults.angular_weight)
    parser.add_argument("--weight_decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--huber_delta", type=float, default=defaults.huber_delta)
    parser.add_argument("--gru_hidden_dim", type=int, default=defaults.gru_hidden_dim)
    parser.add_argument("--gru_num_layers", type=int, default=defaults.gru_num_layers)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--max_gap_factor", type=float, default=defaults.max_gap_factor)
    parser.add_argument("--scheduler", choices=["none", "plateau", "cosine"], default=defaults.scheduler)
    parser.add_argument("--early_stopping_patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--min_delta", type=float, default=defaults.min_delta)
    parser.add_argument("--resume", type=str, default=defaults.resume)
    parser.add_argument("--eval_only", "--validate_only", dest="eval_only", action="store_true")
    parser.add_argument("--use_augmentation", action="store_true")
    parser.add_argument("--disable_tensorboard", action="store_true")
    parser.add_argument("--pretrained_backbone", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--require_nonzero_linear", dest="require_nonzero_linear", action="store_true")
    parser.add_argument("--allow_zero_linear", dest="require_nonzero_linear", action="store_false")
    parser.add_argument("--require_nonzero_angular", dest="require_nonzero_angular", action="store_true")
    parser.add_argument("--allow_zero_angular", dest="require_nonzero_angular", action="store_false")
    parser.add_argument("--min_abs_linear", type=float, default=defaults.min_abs_linear)
    parser.add_argument("--min_abs_angular", type=float, default=defaults.min_abs_angular)
    parser.set_defaults(
        require_nonzero_linear=defaults.require_nonzero_linear,
        require_nonzero_angular=defaults.require_nonzero_angular,
    )
    return namespace_to_config(parser.parse_args())


def build_transforms(image_size: int, use_augmentation: bool) -> tuple[transforms.Compose, transforms.Compose]:
    resize = transforms.Resize((image_size, image_size))
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_ops = [resize]
    if use_augmentation:
        train_ops.append(
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05)
        )
    train_ops.extend([transforms.ToTensor(), normalize])

    eval_ops = [resize, transforms.ToTensor(), normalize]
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def filter_sequence_samples(config: TrainingConfig, samples):
    filtered_samples = []
    for sample in samples:
        linear_x, angular_z = sample.target
        if config.require_nonzero_linear and abs(linear_x) <= config.min_abs_linear:
            continue
        if config.require_nonzero_angular and abs(angular_z) <= config.min_abs_angular:
            continue
        filtered_samples.append(sample)
    if not filtered_samples:
        raise RuntimeError(
            "No samples remain after filtering. Check the dataset or relax "
            "--allow_zero_linear / --allow_zero_angular."
        )
    return filtered_samples


def create_dataloaders(config: TrainingConfig) -> tuple[DataLoader, DataLoader, int, int]:
    all_samples = build_sequence_samples(
        dataset_root=config.dataset_root,
        sequence_length=config.sequence_length,
        max_gap_factor=config.max_gap_factor,
    )
    raw_count = len(all_samples)
    all_samples = filter_sequence_samples(config, all_samples)
    print(
        "Filtered samples:",
        f"{len(all_samples)}/{raw_count}",
        f"(require_nonzero_linear={config.require_nonzero_linear},",
        f"require_nonzero_angular={config.require_nonzero_angular})",
    )
    train_samples, val_samples = split_samples(all_samples, val_ratio=config.val_ratio, seed=config.seed)

    train_transform, eval_transform = build_transforms(
        image_size=config.image_size,
        use_augmentation=config.use_augmentation,
    )
    train_dataset = ImageSequenceDataset(train_samples, transform=train_transform)
    val_dataset = ImageSequenceDataset(val_samples, transform=eval_transform)

    pin_memory = torch.cuda.is_available() and resolve_device(config.device).type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, len(train_samples), len(val_samples)


def create_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig):
    if config.scheduler == "none":
        return None
    if config.scheduler == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    if config.scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=config.num_epochs)
    raise ValueError(f"Unsupported scheduler: {config.scheduler}")


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    angular_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)

    total_loss_meter = AverageMeter()
    linear_loss_meter = AverageMeter()
    angular_loss_meter = AverageMeter()
    all_predictions = []
    all_targets = []

    progress_bar = tqdm(dataloader, leave=False, dynamic_ncols=True)
    for images, targets in progress_bar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            predictions = model(images)
            total_loss, linear_loss, angular_loss = weighted_huber_loss(
                predictions=predictions,
                targets=targets,
                criterion=criterion,
                angular_weight=angular_weight,
            )
            if training:
                total_loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss_meter.update(total_loss.item(), batch_size)
        linear_loss_meter.update(linear_loss.item(), batch_size)
        angular_loss_meter.update(angular_loss.item(), batch_size)
        all_predictions.append(predictions.detach().cpu())
        all_targets.append(targets.detach().cpu())
        progress_bar.set_postfix(loss=f"{total_loss_meter.average:.4f}")

    predictions_cpu = torch.cat(all_predictions, dim=0)
    targets_cpu = torch.cat(all_targets, dim=0)
    mae_metrics = compute_mae(predictions_cpu, targets_cpu)

    return {
        "loss": total_loss_meter.average,
        "loss_linear": linear_loss_meter.average,
        "loss_angular": angular_loss_meter.average,
        **mae_metrics,
    }


def maybe_create_writer(config: TrainingConfig):
    if config.disable_tensorboard or SummaryWriter is None:
        return None
    config.log_path.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(config.log_path))


def resolve_resume_path(config: TrainingConfig) -> Path | None:
    if config.resume:
        return Path(config.resume)
    default_best = config.checkpoint_path / "best.pt"
    if config.eval_only and default_best.exists():
        return default_best
    return None


def save_training_state(
    config: TrainingConfig,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    best_val_loss: float,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    is_best: bool,
) -> None:
    config.checkpoint_path.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": best_val_loss,
        "config": config.to_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }
    save_checkpoint(state, config.checkpoint_path / "latest.pt")
    if is_best:
        save_checkpoint(state, config.checkpoint_path / "best.pt")


def log_metrics(prefix: str, epoch: int, metrics: dict[str, float]) -> None:
    print(
        f"[{prefix}] epoch={epoch} "
        f"loss={metrics['loss']:.4f} "
        f"linear_loss={metrics['loss_linear']:.4f} "
        f"angular_loss={metrics['loss_angular']:.4f} "
        f"linear_x_mae={metrics['linear_x_mae']:.4f} "
        f"angular_z_mae={metrics['angular_z_mae']:.4f}"
    )


def main() -> None:
    config = parse_args()
    set_seed(config.seed)
    device = resolve_device(config.device)
    config.checkpoint_path.mkdir(parents=True, exist_ok=True)
    save_json(config.to_dict(), config.checkpoint_path / "config.json")

    train_loader, val_loader, train_count, val_count = create_dataloaders(config)
    print(f"Using device: {device}")
    print(f"Experiment: {config.experiment_name}")
    print(f"Train samples: {train_count} | Val samples: {val_count}")

    model = EndToEndControlModel(
        backbone_name="resnet18",
        temporal_name="gru",
        pretrained_backbone=config.pretrained_backbone,
        gru_hidden_dim=config.gru_hidden_dim,
        gru_num_layers=config.gru_num_layers,
        dropout=config.dropout,
        output_dim=2,
        freeze_backbone=config.freeze_backbone,
    ).to(device)

    criterion = nn.HuberLoss(delta=config.huber_delta)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = create_scheduler(optimizer, config)
    writer = maybe_create_writer(config)

    start_epoch = 1
    best_val_loss = float("inf")
    resume_path = resolve_resume_path(config)

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state"])
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        if not config.eval_only:
            if checkpoint.get("optimizer_state") is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            if scheduler is not None and checkpoint.get("scheduler_state") is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state"])
            start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Loaded checkpoint: {resume_path}")

    if config.eval_only:
        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            angular_weight=config.angular_weight,
            optimizer=None,
        )
        log_metrics("val", 0, val_metrics)
        return

    epochs_without_improvement = 0

    for epoch in range(start_epoch, config.num_epochs + 1):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            device=device,
            angular_weight=config.angular_weight,
            optimizer=optimizer,
        )
        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            angular_weight=config.angular_weight,
            optimizer=None,
        )

        log_metrics("train", epoch, train_metrics)
        log_metrics("val", epoch, val_metrics)

        if writer is not None:
            for split_name, metrics in (("train", train_metrics), ("val", val_metrics)):
                for metric_name, metric_value in metrics.items():
                    writer.add_scalar(f"{split_name}/{metric_name}", metric_value, epoch)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], epoch)

        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_metrics["loss"])
            else:
                scheduler.step()

        current_val_loss = val_metrics["loss"]
        is_best = current_val_loss < (best_val_loss - config.min_delta)
        if is_best:
            best_val_loss = current_val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        save_training_state(
            config=config,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_loss=best_val_loss,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            is_best=is_best,
        )

        if epochs_without_improvement >= config.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
