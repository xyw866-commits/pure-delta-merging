import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import random


def create_resisc45_splits():
    root = Path("datasets/resisc45")

    # 获取所有类别文件夹（应为 45 个）
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith('.')])

    if len(class_dirs) != 45:
        print(f"错误：找到 {len(class_dirs)} 个类别文件夹，应为 45 个")
        print("当前目录内容：")
        os.system(f"ls -l {root}")
        return

    print(f"找到 {len(class_dirs)} 个类别文件夹")

    class_to_idx = {cls.name: idx for idx, cls in enumerate(class_dirs)}

    train_lines = []
    val_lines = []
    test_lines = []

    for cls in class_dirs:
        class_name = cls.name
        label = class_to_idx[class_name]

        # 只取文件名（不带路径）
        images = [p.name for p in cls.glob("*.jpg")]

        if not images:
            print(f"类别 {class_name} 没有 .jpg 图片，跳过")
            continue

        # 打乱顺序
        random.shuffle(images)

        n = len(images)
        train_end = int(n * 0.7)
        val_end = train_end + int(n * 0.15)

        train_imgs = images[:train_end]
        val_imgs = images[train_end:val_end]
        test_imgs = images[val_end:]

        train_lines.extend(f"{img} {label}" for img in train_imgs)
        val_lines.extend(f"{img} {label}" for img in val_imgs)
        test_lines.extend(f"{img} {label}" for img in test_imgs)

        print(f"{class_name:25} → train: {len(train_imgs):5}  val: {len(val_imgs):5}  test: {len(test_imgs):5}")

    # 写入文件（只写文件名 + 标签）
    root.joinpath("resisc45-train.txt").write_text("\n".join(train_lines) + "\n")
    root.joinpath("resisc45-val.txt").write_text("\n".join(val_lines) + "\n")
    root.joinpath("resisc45-test.txt").write_text("\n".join(test_lines) + "\n")

    print("\n" + "=" * 60)
    print("txt 文件重新生成完成！")
    print(f"train.txt 行数: {len(train_lines):,}")
    print(f"val.txt 行数: {len(val_lines):,}")
    print(f"test.txt 行数: {len(test_lines):,}")
    print("txt 内容示例： airplane_001.jpg 0")
    print("现在可以重新运行实验了")
    print("=" * 60)


if __name__ == "__main__":
    create_resisc45_splits()