"""
单张图片推理脚本：加载训练好的模型，对任意图片进行分类预测。
输出 Top-K 类别及对应的 Softmax 概率。
"""

from typing import List, Tuple

import torch
import torchvision.transforms as transforms
from PIL import Image

from config import DEVICE, IMAGE_SIZE, NUM_CLASSES, MODEL_SAVE_PATH
from model import build_model, get_predict_probs


def load_model(model_path=MODEL_SAVE_PATH):
    """
    加载训练好的模型权重。

    参数:
        model_path: 模型权重文件路径

    返回:
        model: 已加载权重的模型（eval 模式）
    """
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model


def preprocess_image(image_path: str) -> torch.Tensor:
    """
    对输入图片做与训练时一致的预处理：缩放 → 转张量 → 归一化。

    参数:
        image_path: 图片文件路径

    返回:
        tensor: 形状 (1, 3, 224, 224)，可直接送入模型
    """
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    image = Image.open(image_path).convert("RGB")  # 确保是 RGB 三通道
    tensor = transform(image)
    # 增加 batch 维度： (3, 224, 224) → (1, 3, 224, 224)
    tensor = tensor.unsqueeze(0)
    return tensor


def predict(image_path: str, model=None, top_k: int = 5):
    """
    对一张图片进行分类预测。

    参数:
        image_path: 图片文件路径
        model: 模型实例（None 则自动加载）
        top_k: 返回前 K 个最可能的类别

    返回:
        list[tuple]: [(类别ID, 概率), ...]，概率从高到低排列
    """
    if model is None:
        model = load_model()

    # 预处理图片
    image_tensor = preprocess_image(image_path)
    image_tensor = image_tensor.to(DEVICE)

    # 推理（不计算梯度，节省显存）
    with torch.no_grad():
        logits = model(image_tensor)          # 模型原始输出
        probs = get_predict_probs(logits)     # Softmax → 概率

    # 取 Top-K
    topk_probs, topk_indices = torch.topk(probs, k=top_k, dim=1)

    results = []
    for idx, prob in zip(
        topk_indices.squeeze().cpu().tolist(),
        topk_probs.squeeze().cpu().tolist(),
    ):
        results.append((idx, prob))

    return results


def print_results(image_path: str, results: List[Tuple[int, float]]):
    """格式化打印预测结果。"""
    print(f"\n📷 图片: {image_path}")
    print("-" * 40)
    print(f"{'排名':<6} {'类别ID':<10} {'概率':<12} {'柱状图'}")
    print("-" * 40)
    for rank, (class_id, prob) in enumerate(results, 1):
        bar = "█" * int(prob * 50)
        print(f"{rank:<6} {class_id:<10} {prob:.4f}      {bar}")
    print("-" * 40)
    print(f"最可能: 类别 {results[0][0]} (置信度 {results[0][1]*100:.1f}%)")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python predict.py <图片路径> [top_k]")
        print("示例: python predict.py flower.jpg 5")
        sys.exit(1)

    img_path = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    results = predict(img_path, top_k=k)
    print_results(img_path, results)
