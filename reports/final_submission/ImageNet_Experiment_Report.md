# ImageNet-1K 图像分类实验报告

## 摘要

本项目基于 ResNet-50 和 ImageNet-1K 数据集，使用 16 张 NVIDIA A100 80GB GPU 进行分布式训练。设计 Baseline、Label Smoothing、Mixup 和联合改进四组实验，并在统一的 50,000 张验证集上进行独立评估。

独立验证最佳 Top-1 为 77.158%，来自 Label Smoothing；最佳 Top-5 为 93.546%，来自 Combined。

## 1. 实验目标

1. 实现 ResNet-50 的 ImageNet-1K 图像分类。
2. 实现多 GPU 分布式训练。
3. 分析 Label Smoothing 和 Mixup 对分类性能的影响。
4. 使用独立验证、类别级准确率和混淆矩阵分析模型。
5. 实现单张图片 Top-5 推理及交互式 Dashboard。

## 2. 数据集与模型

- 数据集：ImageNet-1K。
- 训练集：1,281,167 张图片。
- 验证集：50,000 张图片。
- 类别：1,000 类。
- 数据格式：Hugging Face Parquet。
- 模型：ResNet-50。
- 输入分辨率：224 × 224。
- 预处理：Resize、Center Crop、Normalize。

## 3. 分布式训练配置

| 参数 | 配置 |
|---|---|
| GPU | 16 × A100 80GB |
| 训练方式 | PyTorch DDP |
| Epoch | 90 |
| Batch Size / GPU | 64 |
| Global Batch Size | 1024 |
| Optimizer | SGD + Nesterov |
| Learning Rate | 0.4 |
| Momentum | 0.9 |
| Weight Decay | 0.0001 |
| Warmup | 5 Epochs |
| Scheduler | Cosine |
| Precision | BF16 |

## 4. 消融实验设计

| 实验 | Label Smoothing | Mixup Alpha |
|---|---:|---:|
| Baseline | 0 | 0 |
| E1 | 0.1 | 0 |
| E2 | 0 | 0.2 |
| E3 | 0.1 | 0.2 |

## 5. 四组模型独立验证

所有模型均使用相同的独立评估脚本和 50,000 张验证图片。

| 实验 | Top-1 | Top-5 | Top-1 增益(pp) | Top-5 增益(pp) |
|---|---:|---:|---:|---:|
| Baseline | 76.934% | 93.354% | +0.000 | +0.000 |
| Label Smoothing | 77.158% | 93.520% | +0.224 | +0.166 |
| Mixup | 76.840% | 93.506% | -0.094 | +0.152 |
| Combined | 76.932% | 93.546% | -0.002 | +0.192 |

### 5.1 Top-1 对比

![Top-1](figures/top1_comparison.png)

### 5.2 Top-5 对比

![Top-5](figures/top5_comparison.png)

## 6. E1 类别级错误分析

E1 在完整验证集上的 Top-1 为 77.158%，Top-5 为 93.520%。类别级统计显示，不同类别之间存在明显的识别难度差异。

### 6.1 最难识别类别

| Class | Top-1 | Top-5 |
|---|---:|---:|
| velvet | 18.0% | 58.0% |
| tiger cat | 20.0% | 96.0% |
| sunglass | 20.0% | 76.0% |
| screen, CRT screen | 20.0% | 78.0% |
| spotlight, spot | 22.0% | 62.0% |
| maillot | 22.0% | 92.0% |
| laptop, laptop computer | 24.0% | 92.0% |
| letter opener, paper knife, paperknife | 26.0% | 62.0% |
| water jug | 26.0% | 86.0% |
| overskirt | 26.0% | 84.0% |
| Appenzeller | 32.0% | 100.0% |
| sidewinder, horned rattlesnake, Crotalus cerastes | 32.0% | 90.0% |
| cassette player | 32.0% | 96.0% |
| space bar | 32.0% | 90.0% |
| chiffonier, commode | 34.0% | 70.0% |
| chain | 34.0% | 86.0% |
| Windsor tie | 34.0% | 72.0% |
| monitor | 34.0% | 88.0% |
| hook, claw | 34.0% | 72.0% |
| missile | 34.0% | 86.0% |

![Hardest Classes](figures/hardest_classes.png)

### 6.2 高频混淆类别

| 真实类别 | 预测类别 | 数量 |
|---|---|---:|
| maillot | maillot, tank suit | 30 |
| laptop, laptop computer | notebook, notebook computer | 29 |
| sidewinder, horned rattlesnake, Crotalus cerastes | horned viper, cerastes, sand viper, horned asp, Cerastes cornutus | 25 |
| cassette player | tape player | 22 |
| projectile, missile | missile | 22 |
| Appenzeller | Greater Swiss Mountain dog | 21 |
| academic gown, academic robe, judge's robe | mortarboard | 20 |
| breastplate, aegis, egis | cuirass | 20 |
| ear, spike, capitulum | corn | 20 |
| sunglass | sunglasses, dark glasses, shades | 19 |
| missile | projectile, missile | 18 |
| mushroom | agaric | 18 |
| green lizard, Lacerta viridis | American chameleon, anole, Anolis carolinensis | 17 |
| bighorn, bighorn sheep, cimarron, Rocky Mountain bighorn, Rocky Mountain sheep, Ovis canadensis | ram, tup | 17 |
| tub, vat | bathtub, bathing tub, bath, tub | 17 |

![Confusions](figures/confusion_pairs.png)

## 7. 误分类样本分析

每个模型选取 24 张 Top-1 误分类且预测分数较高的图片，共形成 96 张案例。高 Softmax 分数不保证预测正确，部分错误集中在视觉或语义相近的类别之间。

## 8. 图片推理演示

已实现 ResNet-50 单张图片推理，支持四组模型切换、Top-K 预测和 JSON 结果导出。

ImageNet 验证样例曾正确识别为 Coucal，真实标签编号与预测编号均为 91。

另一个外部上传的金毛图片被预测为 Golden Retriever，Class ID 207，Softmax 分数 78.9729%。该图片没有人工 Ground Truth，不计入验证准确率。

## 9. 结论

1. E1 获得最高独立 Top-1：77.158%。
2. E3 获得最高独立 Top-5：93.546%。
3. Mixup 单独使用没有提高 Top-1，但提高了 Top-5。
4. 联合使用两种方法没有表现出明确的 Top-1 协同收益。
5. 类别级分析发现模型在细粒度相似类别之间存在混淆。

## 10. 实验局限性

1. 每组实验仅进行一次训练，未进行多随机种子重复实验。
2. 尚未进行统计显著性检验。
3. E1 的训练日志与独立评估存在小幅指标差异，报告分别保留两种来源，不将其混合。
4. E1 的类别级分析不能直接代表其他三个模型的类别表现。

## 附录：独立验证运行效率

| 实验 | 耗时(s) | Throughput(img/s) |
|---|---:|---:|
| Baseline | 51.67 | 967.7 |
| Label Smoothing | 52.96 | 944.2 |
| Mixup | 50.49 | 990.3 |
| Combined | 51.85 | 964.4 |