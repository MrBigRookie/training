"""
模型构建模块：加载 torchvision 预训练模型，替换分类头。
"""

import torch.nn as nn
import torchvision.models as models

from config import MODEL_NAME, NUM_CLASSES, FREEZE_BACKBONE


def build_model():
    """
    构建分类模型。

    步骤:
        1. 加载 ImageNet 预训练的 ResNet18
        2. 冻结卷积层参数（可选，默认开启）
        3. 替换最后的全连接层，输出 NUM_CLASSES 个类别

    返回:
        model: nn.Module 实例
    """
    # 加载预训练模型（首次运行会自动下载权重，约 45MB）
    if MODEL_NAME == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif MODEL_NAME == "resnet34":
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    elif MODEL_NAME == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"不支持的模型: {MODEL_NAME}")

    # 冻结 backbone：不更新卷积层的参数，只训练最后的全连接分类头
    if FREEZE_BACKBONE:
        for param in model.parameters():
            param.requires_grad = False

    # 获取原全连接层的输入特征数（ResNet 系列为 512）
    in_features = model.fc.in_features

    # 替换分类头：输出 NUM_CLASSES 个 logits
    model.fc = nn.Linear(in_features, NUM_CLASSES)

    return model


def get_predict_probs(logits):
    """
    将模型输出的 logits 转为概率分布（Softmax）。

    参数:
        logits: 模型原始输出，形状 (batch, num_classes)

    返回:
        probs: Softmax 概率，形状 (batch, num_classes)，每行之和为 1
    """
    return nn.functional.softmax(logits, dim=1)


if __name__ == "__main__":
    model = build_model()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型: {MODEL_NAME}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"分类头: {model.fc}")
