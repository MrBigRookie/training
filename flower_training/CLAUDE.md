# CLAUDE.md

此文件为 Claude Code 在此仓库中工作时提供指导。本项目用于 PyTorch 入门学习。

## 常用命令

```bash
# 安装依赖
python3 -m pip install -r requirements.txt

# 查看配置参数
python3 config.py

# 验证数据加载模块（首次运行下载 Flowers102 数据集，约 300MB）
python3 dataset.py

# 验证模型构建（打印参数量）
python3 model.py

# 完整训练（自动下载预训练权重约 45MB，生成 training_curves.png 和模型文件）
python3 train.py

# 单张图片推理
python3 predict.py <图片路径> [top_k]
```

## 架构

项目通过迁移学习实现图像分类，用 torchvision 内置的 Flowers102 数据集训练。

**模块依赖链：** `config.py` 是所有模块的参数中心，`dataset.py` / `model.py` 均从它导入配置常量。`train.py` 组合 `dataset.load_data()` + `model.build_model()` 完成训练。`predict.py` 独立使用 `model.build_model()` + `model.get_predict_probs()` 做推理。

**数据流（训练）：** 原始图片 → `transforms.Resize(224)` → `transforms.ToTensor()` → `transforms.Normalize(ImageNet均值/方差)` → DataLoader → ResNet18 前向 → CrossEntropyLoss → Adam 优化器更新分类头权重。

**数据流（推理）：** 输入图片 → 相同预处理管道 → 模型前向 → `softmax(logits, dim=1)` → Top-K 概率输出。

**关键设计：**
- `FREEZE_BACKBONE = True`：冻结 ResNet18 卷积层，只训练 `model.fc`（全连接分类头），大幅减少训练参数和显存占用
- `config.py` 中 `DATASET_NAME` 预留 `"garbage"` 选项，切换垃圾分类数据集时只需在 `dataset.py` 添加对应的 `elif` 分支
- 训练只保存验证准确率最高的模型（`best_model.pth`），不会每轮都覆盖
- 预处理中的归一化参数必须与预训练模型训练时一致（ImageNet 标准值），否则模型表现会显著下降
