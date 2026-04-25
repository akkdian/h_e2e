# GRU Angular-Only v1.2

这是独立于原版 `e2e_pytorch_baseline` 的 `v1.2` 版本。

- 目录：`D:\dachuang\test_6\e2e_pytorch_baseline_v1.2`
- 模型：`ResNet18 + GRU`
- 输入：连续 `4` 帧图像
- 输出：仅 `angular_z`

## 训练规则

- 只训练 `angular_z`
- `linear_x == 0` 的样本全部过滤
- 只要 `linear_x != 0`，无论 `angular_z` 是否为 `0` 都参与训练

## 训练命令

```powershell
cd D:\dachuang\test_6\e2e_pytorch_baseline_v1.2
python train.py --data_dir "D:\dachuang\test_6\datasets" --batch_size 8 --epochs 30 --lr 1e-4 --sequence_length 4 --image_size 224 --model_name "resnet18_gru_angular_only_v1.2" --save_dir ".\checkpoints" --log_dir ".\logs"
```

## 验证

```powershell
python train.py --data_dir "D:\dachuang\test_6\datasets" --model_name "resnet18_gru_angular_only_v1.2" --save_dir ".\checkpoints" --validate_only
```

## 推理

```powershell
python infer.py --checkpoint ".\checkpoints\resnet18_gru_angular_only_v1.2\best.pt" --image_paths `
  "D:\path\to\frame1.jpg" `
  "D:\path\to\frame2.jpg" `
  "D:\path\to\frame3.jpg" `
  "D:\path\to\frame4.jpg"
```

## ONNX

```powershell
python export_onnx.py --checkpoint ".\checkpoints\resnet18_gru_angular_only_v1.2\best.pt" --output ".\checkpoints\resnet18_gru_angular_only_v1.2\best.onnx" --dynamic_batch
python eval_onnx.py --onnx ".\checkpoints\resnet18_gru_angular_only_v1.2\best.onnx" --dataset_root "D:\dachuang\test_6\e2e_20260412_145513"
```
