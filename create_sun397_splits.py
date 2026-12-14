import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse
import shutil

def split_sun397(
    root_dir: str = "datasets/sun397",
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    seed: int = 42,
    use_symlink: bool = True
):
    root_path = Path(root_dir)
    train_dir = root_path / "train"
    val_dir = root_path / "val"

    # 如果旧的 train/val 还存在，先删除（你说已删，这里加保险）
    if train_dir.exists():
        shutil.rmtree(train_dir)
        print("已删除旧的 train 目录")
    if val_dir.exists():
        shutil.rmtree(val_dir)
        print("已删除旧的 val 目录")

    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)

    # 递归查找所有真正包含图片的叶子目录
    class_dirs = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirpath = Path(dirpath)
        # 跳过 train/val 目录（防止误处理）
        if train_dir in dirpath.parents or val_dir in dirpath.parents or dirpath in [train_dir, val_dir]:
            continue

        jpg_files = [f for f in dirpath.iterdir() if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        if not jpg_files:
            continue

        # 判断是否是叶子（没有子目录或子目录没有图片）
        has_deeper_pics = any(
            any(f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png'} for f in sub.iterdir())
            for sub in dirpath.iterdir() if sub.is_dir()
        )
        if not has_deeper_pics:
            class_dirs.append(dirpath)

    num_classes = len(class_dirs)
    print(f"找到 {num_classes} 个叶子类别目录")

    if num_classes < 300:
        print("类别数量太少，请检查数据集完整性")
        return

    total_train = total_val = 0

    for class_dir in class_dirs:
        # 用完整相对路径 + '_' 替换 '/' 作为类别名，避免重名
        rel_path = str(class_dir.relative_to(root_path)).replace('/', '_')
        class_name = rel_path if rel_path else class_dir.name

        images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]

        train_imgs, val_imgs = train_test_split(images, train_size=train_ratio, random_state=seed, shuffle=True)

        def copy_or_link(src_list, target_dir):
            target_class = target_dir / class_name
            target_class.mkdir(exist_ok=True)
            for src in src_list:
                dst = target_class / src.name
                if use_symlink:
                    if not dst.exists():
                        os.symlink(src.absolute(), dst.absolute())
                else:
                    shutil.copy(src, dst)

        copy_or_link(train_imgs, train_dir)
        copy_or_link(val_imgs, val_dir)

        print(f"类别 {class_name:60} (原始: {class_dir.relative_to(root_path)}) → train: {len(train_imgs):5} | val: {len(val_imgs):5}")

        total_train += len(train_imgs)
        total_val += len(val_imgs)

    print("\n" + "="*100)
    print("SUN397 重新划分完成！")
    print(f"总叶子类别数: {num_classes}")
    print(f"总训练集图片: {total_train}")
    print(f"总验证集图片: {total_val}")
    print(f"保存路径: {root_path}/train  {root_path}/val")
    print("类别名使用完整相对路径 + '_' 拼接（如 b_badminton_court_indoor）")
    print("="*100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SUN397 train/val 拆分脚本（递归找叶子目录，跳过 train/val）")
    parser.add_argument("--root", type=str, default="datasets/sun397")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symlink", action="store_true", help="使用符号链接（节省空间）")

    args = parser.parse_args()

    split_sun397(
        root_dir=args.root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_symlink=args.symlink
    )