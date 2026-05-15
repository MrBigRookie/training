"""
训练脚本：包含训练循环、验证、模型保存。
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from config import DEVICE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MODEL_SAVE_PATH
from dataset import load_data
from model import build_model


def train_one_epoch(model, loader, criterion, optimizer):
    """训练一个 epoch，返回平均 loss 和准确率。"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def validate(model, loader, criterion):
    """在验证集或测试集上评估，返回平均 loss 和准确率。"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train():
    """完整的训练流程。"""
    print(f"使用设备: {DEVICE}")

    # 1. 加载数据
    print("加载数据...")
    train_loader, val_loader, test_loader, _ = load_data()
    print(f"训练集样本数: {len(train_loader.dataset)}")
    print(f"验证集样本数: {len(val_loader.dataset)}")
    print(f"测试集样本数: {len(test_loader.dataset)}")

    # 2. 构建模型
    print(f"\n构建模型...")
    model = build_model()
    model = model.to(DEVICE)

    # 3. 损失函数与优化器
    criterion = nn.CrossEntropyLoss()
    # 只优化 requires_grad=True 的参数（分类头）
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # 4. 训练循环
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"\n开始训练 (共 {EPOCHS} 轮):")
    print("-" * 60)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_acc = validate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:2d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # 保存验证集上准确率最高的模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  ↑ 保存最佳模型 (val_acc={val_acc:.2f}%)")

    print("-" * 60)
    print(f"训练完成！最佳验证准确率: {best_val_acc:.2f}%")

    # 5. 在测试集上评估最佳模型
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    test_loss, test_acc = validate(model, test_loader, criterion)
    print(f"\n测试集结果 → Loss: {test_loss:.4f} | Accuracy: {test_acc:.2f}%")

    # 6. 绘制训练曲线
    plot_history(history)


def plot_history(history):
    """绘制训练/验证的 loss 和 accuracy 曲线。"""
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss 曲线")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Accuracy")
    plt.plot(history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy 曲线")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    print("训练曲线已保存至 training_curves.png")
    plt.show()


if __name__ == "__main__":
    train()
