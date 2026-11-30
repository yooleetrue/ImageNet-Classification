# ImageNet-1K Image Classification

基于 ResNet-50 的 ImageNet-1K 图像分类项目，包含 16-GPU
分布式训练、正则化消融实验、独立验证、类别级错误分析、
图片推理和交互式 Dashboard。

## 1. 项目成果

| Experiment | Top-1 | Top-5 |
|---|---:|---:|
| Baseline | 76.934% | 93.354% |
| Label Smoothing | 77.158% | 93.520% |
| Mixup | 76.840% | 93.506% |
| Combined | 76.932% | 93.546% |

以上数据来自同一套独立验证程序，使用完整 50,000 张
ImageNet-1K validation images。

- Best Top-1: Label Smoothing, 77.158%
- Best Top-5: Combined, 93.546%
- Architecture: ResNet-50
- Dataset: ImageNet-1K
- Classes: 1,000
- Training: 90 epochs
- Distributed training: 16 GPUs, PyTorch DDP
- Global batch size: 1,024

## 2. 实验配置

| Experiment | Label Smoothing | Mixup Alpha |
|---|---:|---:|
| Baseline | 0 | 0 |
| E1 | 0.1 | 0 |
| E2 | 0 | 0.2 |
| E3 | 0.1 | 0.2 |

其他主要配置：

- Per-GPU batch size: 64
- Optimizer: SGD
- Momentum: 0.9
- Learning rate: 0.4
- Weight decay: 0.0001
- Warmup: 5 epochs
- Scheduler: Cosine
- Precision: BF16

## 3. 环境

测试环境记录于 `environment_snapshot.json`。

已验证的主要软件版本：

- Python 3.12
- PyTorch 2.10.0+cu128
- Torchvision 0.25.0+cu128
- Streamlit 1.67.0
- Plotly 7.1.0
- Pandas 2.3.2
- PyArrow 21.0.0
- Protobuf 6.33.6

安装说明：

1. 首先安装与机器 CUDA 环境匹配的 PyTorch 和 Torchvision。
2. 安装其余依赖：

```bash
pip install -r requirements.txt
```

## 4. 数据集

原始 ImageNet-1K Parquet 数据集不包含在项目 ZIP 中。

需要将数据放置在：

```text
datasets/hf_parquet/train/
datasets/hf_parquet/validation/
```

训练集包含 1,281,167 张图片，验证集包含 50,000 张图片。

类别名称映射位于：

```text
metadata/imagenet_class_names.json
```

## 5. 启动 Dashboard

```bash
streamlit run scripts/dashboard_app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true
```

通过 SSH 端口转发访问 8501 端口。

Dashboard 包含：

- Overview
- Training Curves
- Ablation Study
- Evaluation
- Evaluation Analytics
- Cross-Model Evaluation
- Image Inference
- Model Management

## 6. 单张图片推理

默认使用 E1：

```bash
python inference/inference.py \
  --image path/to/image.jpg \
  --experiment E1 \
  --topk 5
```

支持：

- baseline
- E1
- E2
- E3

## 7. 完整验证

```bash
python scripts/evaluate_full.py \
  --model E1 \
  --batch-size 128 \
  --workers 8
```

支持 baseline、E1、E2、E3。

输出包括：

- summary.json
- predictions.csv
- misclassified.csv
- per_class_accuracy.csv
- confusion_matrix.npy
- confusion_matrix_normalized.npy
- top_confusions.csv

## 8. 误分类图片分析

```bash
python scripts/export_misclassified.py \
  --model E1 \
  --limit 24
```

四组模型均已生成 24 张高置信度 Top-1 错误案例。

## 9. 报告

正式报告位于：

```text
reports/final_submission/
```

包括：

- ImageNet_Experiment_Report.md
- ImageNet_Experiment_Report.docx
- ImageNet_Experiment_Report.pdf
- figures/

## 10. 模型权重

每组模型保留最佳 Checkpoint：

```text
checkpoints/baseline_2node/best.pth
checkpoints/E1_label_smoothing/best.pth
checkpoints/E2_mixup/best.pth
checkpoints/E3_combined/best.pth
```

## 11. 实验局限性

1. 每组实验只训练一次，未进行多随机种子重复实验。
2. 尚未进行统计显著性检验。
3. E1 的类别级详细分析不代表其他三个模型的类别表现。
4. 训练日志和独立验证指标分别保留，不混用。
5. 外部上传图片没有 Ground Truth 时，只作为推理演示，不计入验证准确率。

## Baseline 网络实现与代码来源

本项目的 ResNet-50 网络通过 Torchvision 官方 API 构建：
`torchvision.models.resnet50` 和 `ResNet50_Weights`。

- 官方仓库：https://github.com/pytorch/vision
- 官方许可证：BSD-3-Clause
- ResNet-50 API：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html

本项目设置 `pretrained=false`，从头训练。

本组自行实现的部分包括：
- ImageNet Parquet 数据读取
- PyTorch DDP 分布式训练
- 训练器与实验配置
- Label Smoothing 和 Mixup 消融实验
- 完整验证与类别级评估
- 图片推理和 Streamlit Dashboard

说明：Torchvision 的 BSD-3-Clause 许可证适用于其对应代码，不代表本项目自研代码自动采用该许可证。本项目目前没有单独声明项目级许可证。ImageNet 数据集使用条件需另行遵守。
