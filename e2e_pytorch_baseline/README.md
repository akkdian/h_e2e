# Minimal PyTorch End-to-End Car Control Baseline

这是一个最小可用的 PyTorch 训练框架，用于根据前视摄像头连续 4 帧图像预测 2 维控制量：

- `linear_x`
- `angular_z`

模型结构为：

- 图像编码器：`ResNet18`
- 时序模块：`GRU`
- 回归头：输出 `[linear_x, angular_z]`

当前版本保留你的 `4 帧时序 + ResNet18 + GRU` 需求，同时把训练入口整理成更接近 `CarlaAutonomousDriving` 的风格：

- 增加 `config.py` 作为默认训练配置
- `train.py` 支持更像该仓库的 CLI 写法，如 `--epochs`、`--lr`
- checkpoint 和日志按实验名分目录保存

参考仓库：
- https://github.com/Vitaee/CarlaAutonomousDriving

## 目录结构

```text
e2e_pytorch_baseline/
├── config.py
├── dataset.py
├── model.py
├── train.py
├── infer.py
├── utils.py
├── requirements.txt
└── README.md
```

支持两种 `dataset_root` 形式：

1. 单个采集序列目录：

```text
dataset_root/
├── images/
├── frames.csv
├── control.csv
└── meta.txt
```

2. 多个采集序列的父目录：

```text
dataset_root/
├── e2e_20260411_211419/
│   ├── images/
│   ├── frames.csv
│   ├── control.csv
│   └── meta.txt
├── e2e_20260411_211505/
└── e2e_20260411_211538/
```

你当前的数据可以直接把 `dataset_root` 指向：

```text
D:\dachuang\test_6\datasets
```

## 数据假设

当前 baseline 只依赖 `frames.csv` 中的以下字段：

- `image_file`
- `linear_x`
- `angular_z`

另外还要求有一个时间排序字段，用于生成时序窗口：

- 优先使用 `image_stamp_ns`
- 如果没有，则使用 `image_receive_time_ns`

### `frames.csv` 假设

代码默认认为：

- 每一行表示一张图像与一个控制标签的对齐结果
- `image_file` 是 `images/` 下的文件名
- 标签取窗口最后一帧对应的 `linear_x` 和 `angular_z`
- 样本按时间排序后，用长度为 `sequence_length` 的滑动窗口生成
- 如果窗口里某一帧图片不存在，则跳过该样本
- 如果窗口内时间戳不递增，或帧间隔明显大于该序列的中位帧间隔（默认 `1.8x`），则视为不连续并跳过

### 图像格式说明

- 当前优先按 `image_file` 直接读取
- 如果文件名没有后缀或原路径不存在，会自动尝试：
  - `.jpg`
  - `.jpeg`
  - `.png`

## 依赖安装

建议使用 Python 3.10+。

```powershell
conda activate yolov10
pip install -r requirements.txt
```

## 配置方式

默认配置放在 `config.py`。

如果你想像参考仓库那样直接在命令行里调参数，`train.py` 支持这些风格：

- `--epochs` 等价于 `--num_epochs`
- `--lr` 等价于 `--learning_rate`
- `--data_dir` 等价于 `--dataset_root`
- `--save_dir` 等价于 `--checkpoint_dir`
- `--model_name` 等价于 `--experiment_name`
- `--validate_only` 等价于 `--eval_only`

## 训练命令

### 方式 1：更接近参考仓库的风格

```powershell
cd D:\dachuang\test_6\e2e_pytorch_baseline
python train.py `
  --data_dir "D:\dachuang\test_6\datasets" `
  --batch_size 8 `
  --epochs 20 `
  --lr 1e-4 `
  --sequence_length 4 `
  --image_size 224 `
  --model_name "resnet18_gru_seq4" `
  --save_dir ".\checkpoints" `
  --log_dir ".\logs"
```

### 方式 2：原始参数名

```powershell
cd D:\dachuang\test_6\e2e_pytorch_baseline
python train.py `
  --dataset_root "D:\dachuang\test_6\datasets" `
  --sequence_length 4 `
  --batch_size 8 `
  --learning_rate 1e-4 `
  --num_epochs 20 `
  --num_workers 0 `
  --image_size 224 `
  --experiment_name "resnet18_gru_seq4" `
  --checkpoint_dir ".\checkpoints" `
  --log_dir ".\logs"
```

## 验证 / Evaluate 命令

训练完成后，使用最佳模型做验证：

```powershell
python train.py `
  --data_dir "D:\dachuang\test_6\datasets" `
  --model_name "resnet18_gru_seq4" `
  --save_dir ".\checkpoints" `
  --validate_only
```

如果你想显式指定 checkpoint：

```powershell
python train.py `
  --data_dir "D:\dachuang\test_6\datasets" `
  --resume ".\checkpoints\resnet18_gru_seq4\best.pt" `
  --validate_only
```

验证输出会包含：

- `loss`
- `linear_x_mae`
- `angular_z_mae`

## 推理命令

给 4 张连续图像做一次推理：

```powershell
python infer.py --checkpoint ".\checkpoints\resnet18_gru_seq4\best.pt" --image_paths `
  "D:\path\to\frame1.jpg" `
  "D:\path\to\frame2.jpg" `
  "D:\path\to\frame3.jpg" `
  "D:\path\to\frame4.jpg"
```

## ONNX 导出与检验

如果你希望像单帧 Carla-style 那样，把 GRU 版本导出为 ONNX 并在指定数据集上检验：

### 导出 ONNX

```powershell
python export_onnx.py --checkpoint ".\checkpoints\resnet18_gru_seq4\best.pt" --output ".\checkpoints\resnet18_gru_seq4\best.onnx" --dynamic_batch
```

### 在指定数据集上评估 ONNX

```powershell
python eval_onnx.py --onnx ".\checkpoints\resnet18_gru_seq4\best.onnx" --dataset_root "D:\dachuang\test_6\e2e_20260412_145513"
```

输出内容包括：

- 逐样本评估 CSV
- 预测 / 真值曲线图 PNG
- 终端里的 `linear_x_mae` 与 `angular_z_mae`

## 输入输出张量含义

### Dataset 输出

单个样本返回：

- 图像张量：`[T, C, H, W]`
  - `T = sequence_length`
  - `C = 3`
  - `H = image_size`
  - `W = image_size`
- 标签张量：`[2]`
  - `target[0] = linear_x`
  - `target[1] = angular_z`

### 模型输入输出

- 模型输入：`[B, T, C, H, W]`
- 模型输出：`[B, 2]`
  - 第 0 维：`linear_x`
  - 第 1 维：`angular_z`

## 训练细节

- 损失函数：`HuberLoss`
- 总损失：

```text
total_loss = loss_linear + 2.0 * loss_angular
```

- 支持：
  - CPU / GPU 自动选择
  - train / val 划分
  - batch 训练
  - `best.pt` 和 `latest.pt`
  - TensorBoard 日志
  - 早停
  - 学习率调度器
  - 轻量数据增强（`--use_augmentation`）

## 样本过滤规则

当前默认训练时会过滤掉：

- `linear_x == 0` 的样本

也就是默认只训练：

- 线速度非零的样本
- 即使 `angular_z == 0`，只要 `linear_x != 0` 也会参与训练

如果你想取消过滤，可以显式加：

```powershell
--allow_zero_linear
```

## 输出目录

当 `--model_name resnet18_gru_seq4` 时：

```text
checkpoints/
└── resnet18_gru_seq4/
    ├── best.pt
    ├── latest.pt
    └── config.json

logs/
└── resnet18_gru_seq4/
```

## 如何替换成自己的数据集路径

只需要替换命令里的 `--data_dir` 或 `--dataset_root`：

```powershell
python train.py --data_dir "D:\your_dataset_root"
```

如果你的目录下是多个采集序列子目录，直接指向父目录即可；如果只有单个采集序列，也可以直接指向该序列目录。

## 代码说明

- `config.py`：默认训练配置与实验目录定义
- `dataset.py`：读取 `frames.csv`，按时间排序并构建滑动窗口样本
- `model.py`：ResNet18 + GRU + 回归头
- `train.py`：训练、验证、checkpoint、日志、早停、调度器
- `infer.py`：单次序列推理
- `utils.py`：设备、随机种子、指标、checkpoint 等通用工具

## 备注

- 我参考了 `CarlaAutonomousDriving` README 里的训练入口风格与 `config.py` 组织方式，但没有改动你的核心模型目标
- 也就是说：训练方式更像它，但模型仍然是你指定的 `ResNet18 + GRU + 4-frame` baseline
- 默认不启用 ImageNet 预训练，避免首次运行时因下载权重失败而中断
- 当前 baseline 先只使用 `image_file`、`linear_x`、`angular_z`
- 如果 sequence 内某一帧缺失，会跳过该样本
