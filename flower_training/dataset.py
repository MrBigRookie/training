"""
数据加载与预处理模块。
核心流程：读取图片 → 缩放 → 中心裁剪 → 转张量 → 归一化
"""

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, DATASET_NAME, NUM_CLASSES


def get_transforms(train: bool = True) -> transforms.Compose:
    """
    构建数据预处理流水线。

    参数:
        train: True 表示训练集（含数据增强），False 表示验证/测试集

    返回:
        torchvision.transforms.Compose 对象
    """
    if train:
        # 训练集：加入随机水平翻转做数据增强，提升模型泛化能力
        transform_list = [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),  # 缩放到 224x224
            transforms.RandomHorizontalFlip(p=0.5),        # 50% 概率水平翻转
            transforms.ToTensor(),                         # 转为张量，值域 [0, 1]
            transforms.Normalize(                          # 归一化（ImageNet 标准值）
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ]
    else:
        # 验证/测试集：不需要数据增强，保持原图做评估
        transform_list = [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ]
    return transforms.Compose(transform_list)


def load_data():
    """
    加载数据集并创建 DataLoader。

    返回:
        train_loader, val_loader, test_loader, class_names
        class_names: 类别名称列表（Flowers102 用序号代替）
    """
    train_transform = get_transforms(train=True)
    val_transform = get_transforms(train=False)

    if DATASET_NAME == "flowers102":
        # Flowers102 数据集：torchvision 内置，首次运行自动下载（约 300MB）
        train_dataset = datasets.Flowers102(
            root=DATA_DIR, split="train", download=True, transform=train_transform
        )
        val_dataset = datasets.Flowers102(
            root=DATA_DIR, split="val", download=True, transform=val_transform
        )
        test_dataset = datasets.Flowers102(
            root=DATA_DIR, split="test", download=True, transform=val_transform
        )
        # Flowers102 没有自带类别名，用编号代替
        class_names = [str(i) for i in range(NUM_CLASSES)]

    else:
        # 垃圾分类等自定义数据集预留接口
        raise ValueError(f"不支持的数据集: {DATASET_NAME}。"
                         f"目前支持: flowers102")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )

    return train_loader, val_loader, test_loader, class_names


if __name__ == "__main__":
    # 测试数据加载是否正常
    train_loader, val_loader, test_loader, class_names = load_data()
    images, labels = next(iter(train_loader))
    print(f"训练集批次数: {len(train_loader)}")
    print(f"验证集批次数: {len(val_loader)}")
    print(f"测试集批次数: {len(test_loader)}")
    print(f"图片张量形状: {images.shape}")    # 应为 [batch, 3, 224, 224]
    print(f"标签形状: {labels.shape}")        # 应为 [batch]
    print(f"类别总数: {len(class_names)}")
