import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse


def split_dtd(
        root_dir: str = "datasets/dtd",
        train_ratio: float = 0.8,
        seed: int = 42,
        use_symlink: bool = False
):
    """
    为 DTD 数据集创建 train/ 和 val/ 文件夹，按类别随机拆分图片。

    参数:
        root_dir: 数据集根目录，例如 "datasets/dtd"
        train_ratio: 训练集比例 (默认 0.8)
        seed: 随机种子
        use_symlink: 如果为 True，则使用符号链接而不是复制文件（节省空间）
    """
    random.seed(seed)

    # 原始图片目录
    images_dir = Path(root_dir) / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"未找到 images 目录: {images_dir}")

    # 创建 train 和 val 目录
    train_dir = Path(root_dir) / "train"
    val_dir = Path(root_dir) / "val"

    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)

    # 获取所有类别文件夹
    class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
    print(f"找到 {len(class_dirs)} 个类别")

    total_train = total_val = 0

    for class_dir in class_dirs:
        class_name = class_dir.name
        # 收集该类别所有图片（支持 jpg, jpeg, png）
        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
        ]

        if not images:
            print(f"类别 {class_name} 没有图片，跳过")
            continue

        # 拆分
        train_imgs, val_imgs = train_test_split(
            images,
            train_size=train_ratio,
            random_state=seed,
            shuffle=True
        )

        # 创建类别子目录
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)

        # 复制或链接文件
        def copy_or_link(src, dst_dir):
            dst = dst_dir / class_name / src.name
            if use_symlink:
                if not dst.exists():
                    os.symlink(src.absolute(), dst.absolute())
            else:
                shutil.copy(src, dst)

        for img in train_imgs:
            copy_or_link(img, train_dir)
        for img in val_imgs:
            copy_or_link(img, val_dir)

        print(f"类别 {class_name:20} → train: {len(train_imgs):5} 张  |  val: {len(val_imgs):5} 张")

        total_train += len(train_imgs)
        total_val += len(val_imgs)

    print("\n" + "=" * 60)
    print("拆分完成！")
    print(f"总训练集图片数量: {total_train}")
    print(f"总验证集图片数量: {total_val}")
    print(f"train 目录: {train_dir.resolve()}")
    print(f"val   目录: {val_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DTD 数据集 train/val 拆分脚本")
    parser.add_argument("--root", type=str, default="datasets/dtd",
                        help="DTD 数据集根目录")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="训练集比例 (0~1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--symlink", action="store_true",
                        help="使用符号链接而不是复制文件（节省空间）")

    args = parser.parse_args()

    split_dtd(
        root_dir=args.root,
        train_ratio=args.train_ratio,
        seed=args.seed,
        use_symlink=args.symlink
    )