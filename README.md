# h_e2e

`h_e2e` is a lightweight PyTorch end-to-end control baseline for sequence-based steering prediction.

This repository is based on a `ResNet18 + GRU` architecture and uses **4 consecutive RGB frames** to predict **only `angular_z`**. Compared with the earlier two-head baseline, this version focuses on steering-angle regression and filters out samples with `linear_x == 0` by default.

## Included Projects

- Root project: current `ResNet18 + GRU` angular-only baseline
- Legacy baseline: `e2e_pytorch_baseline/` with dual-output `linear_x + angular_z`

## Features

- `ResNet18` image backbone
- `GRU` temporal modeling over frame sequences
- Single-target regression for `angular_z`
- Training, validation, inference, ONNX export, and ONNX evaluation scripts
- Checkpoint saving with `best.pt` and `latest.pt`
- Optional TensorBoard logging, scheduler, augmentation, and early stopping

## Repository Structure

```text
h_e2e/
├── config.py
├── dataset.py
├── eval_onnx.py
├── export_onnx.py
├── infer.py
├── model.py
├── train.py
├── utils.py
├── requirements.txt
└── README.md
```

## Model Overview

- Input: `4` consecutive frames
- Image size: default `224 x 224`
- Backbone: `ResNet18`
- Temporal module: `GRU`
- Output: `angular_z`

The dataset target is the `angular_z` value from the **last frame** in each valid sequence window.

## Dataset Layout

The project supports either:

1. A single recording directory
2. A parent directory containing multiple recordings

Expected layout for one recording:

```text
recording_dir/
├── images/
├── frames.csv
```

Required columns in `frames.csv`:

- `image_file`
- `linear_x`
- `angular_z`

For time ordering, one of these columns must also exist:

- `image_stamp_ns`
- `image_receive_time_ns`

## Sample Filtering Rules

During sequence construction:

- sequences with missing images are skipped
- sequences with non-increasing timestamps are skipped
- sequences with unusually large frame gaps are skipped
- samples with `abs(linear_x) <= min_abs_linear` are skipped

This means the default training set excludes stationary or near-stationary samples.

## Installation

Recommended Python version: `3.10+`

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training

Default config lives in `config.py`.

Basic training example:

```powershell
python train.py `
  --data_dir "D:\path\to\datasets" `
  --batch_size 8 `
  --epochs 30 `
  --lr 1e-4 `
  --sequence_length 4 `
  --image_size 224 `
  --model_name "resnet18_gru_angular_only_v1.2" `
  --save_dir ".\checkpoints" `
  --log_dir ".\logs"
```

Useful arguments:

- `--data_dir` or `--dataset_root`
- `--epochs` or `--num_epochs`
- `--lr` or `--learning_rate`
- `--model_name` or `--experiment_name`
- `--save_dir` or `--checkpoint_dir`
- `--validate_only` or `--eval_only`
- `--use_augmentation`
- `--pretrained_backbone`
- `--freeze_backbone`

## Validation

Validate with the best checkpoint saved under the experiment directory:

```powershell
python train.py `
  --data_dir "D:\path\to\datasets" `
  --model_name "resnet18_gru_angular_only_v1.2" `
  --save_dir ".\checkpoints" `
  --validate_only
```

Or explicitly specify a checkpoint:

```powershell
python train.py `
  --data_dir "D:\path\to\datasets" `
  --resume ".\checkpoints\resnet18_gru_angular_only_v1.2\best.pt" `
  --validate_only
```

## Inference

Run inference on one sequence:

```powershell
python infer.py `
  --checkpoint ".\checkpoints\resnet18_gru_angular_only_v1.2\best.pt" `
  --image_paths `
  "D:\path\to\frame1.jpg" `
  "D:\path\to\frame2.jpg" `
  "D:\path\to\frame3.jpg" `
  "D:\path\to\frame4.jpg"
```

Output:

```text
Predicted angular_z: ...
```

## Export to ONNX

```powershell
python export_onnx.py `
  --checkpoint ".\checkpoints\resnet18_gru_angular_only_v1.2\best.pt" `
  --output ".\checkpoints\resnet18_gru_angular_only_v1.2\best.onnx" `
  --dynamic_batch
```

## Evaluate ONNX

```powershell
python eval_onnx.py `
  --onnx ".\checkpoints\resnet18_gru_angular_only_v1.2\best.onnx" `
  --dataset_root "D:\path\to\dataset_or_recording"
```

Generated outputs:

- evaluation CSV
- prediction plot PNG
- terminal summary with `angular_z_mae`

## Training Outputs

For experiment name `resnet18_gru_angular_only_v1.2`, outputs are stored like this:

```text
checkpoints/
└── resnet18_gru_angular_only_v1.2/
    ├── best.pt
    ├── latest.pt
    └── config.json

logs/
└── resnet18_gru_angular_only_v1.2/
```

## Notes

- The default `dataset_root` in `config.py` is a local Windows path and should usually be overridden from the command line.
- This repo ignores checkpoints, logs, caches, and exported model artifacts by default.
- The current model predicts only `angular_z`; it does not regress `linear_x`.

## License

This project is released under the MIT License. See `LICENSE`.
