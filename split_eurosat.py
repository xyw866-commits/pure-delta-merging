import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse

def split_eurosat(
    root_dir: str = "datasets/eurosat",
    output_dir: str = "datasets/EuroSAT_splits",  # 你想要的输出根目录
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    use_symlink: bool = False
):
    """
    完全按照你的需求：所有拆分结果放在 datasets/EuroSAT_splits/ 下
    原类别文件夹在 datasets/eurosat/ 保持不变
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train + val + test 比例必须等于 1.0")

    root_path = Path(root_dir)
    splits_root = Path(output_dir)
    train_dir = splits_root / "train"
    val_dir = splits_root / "val"
    test_dir = splits_root / "test"

    for d in [splits_root, train_dir, val_dir, test_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 手动指定 10 个类别（最安全，避免误判）
    expected_classes = [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
        "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
    ]

    class_dirs = []
    for cls in expected_classes:
        cls_path = root_path / cls
        if cls_path.exists() and cls_path.is_dir():
            class_dirs.append(cls_path)
        else:
            print(f"警告：类别文件夹 {cls} 不存在，跳过")

    if not class_dirs:
        raise FileNotFoundError(f"在 {root_dir} 下没有找到任何预期类别文件夹")

    print(f"找到 {len(class_dirs)} 个类别文件夹")

    total_train = total_val = total_test = 0

    for class_dir in class_dirs:
        class_name = class_dir.name
        images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]

        if not images:
            print(f"类别 {class_name} 没有图片，跳过")
            continue

        train_imgs, temp_imgs = train_test_split(images, train_size=train_ratio, random_state=seed, shuffle=True)
        val_imgs, test_imgs = train_test_split(temp_imgs, train_size=val_ratio / (val_ratio + test_ratio), random_state=seed, shuffle=True)

        def copy_or_link(src_list, target_dir):
            target_class = target_dir / class_name
            target_class.mkdir(exist_ok=True)
            for src in src_list:
                dst = target_class / src.name
                if use_symlink:
                    if not dst.exists():
                        os.symlink(src.absolute(), dst.absolute())
                else:
                    shutil.copy2(src, dst)

        copy_or_link(train_imgs, train_dir)
        copy_or_link(val_imgs, val_dir)
        copy_or_link(test_imgs, test_dir)

        print(f"类别 {class_name:25} → train: {len(train_imgs):4} | val: {len(val_imgs):4} | test: {len(test_imgs):4}")

        total_train += len(train_imgs)
        total_val += len(val_imgs)
        total_test += len(test_imgs)

    print("\n" + "="*60)
    print("EuroSAT 拆分完成！")
    print(f"总训练集: {total_train} 张")
    print(f"总验证集: {total_val} 张")
    print(f"总测试集: {total_test} 张")
    print(f"所有拆分结果保存到: {splits_root.resolve()}")
    print("结构如下：")
    print(f"  - train/   → {train_dir.resolve()}")
    print(f"  - val/     → {val_dir.resolve()}")
    print(f"  - test/    → {test_dir.resolve()}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EuroSAT train/val/test 拆分脚本（全部放在 datasets/EuroSAT_splits/ 下）")
    parser.add_argument("--root", type=str, default="datasets/eurosat")
    parser.add_argument("--output", type=str, default="datasets/EuroSAT_splits", help="拆分结果输出目录")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symlink", action="store_true", help="使用符号链接（节省空间）")

    args = parser.parse_args()

    split_eurosat(
        root_dir=args.root,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        use_symlink=args.symlink
    )