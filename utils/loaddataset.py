from torchvision.datasets import ImageFolder


class PreDataset(ImageFolder):
    """第一阶段 BEiT 预训练数据集。

    BEiT 的 masked image modeling 只需要一张增强后的图片。
    标签在 stage1 中不会参与 loss，但保留下来方便调试，也保持 ImageFolder 的使用习惯。
    """

    def __getitem__(self, item):
        path, target = self.samples[item]
        img = self.loader(path)

        # 每次读取图片时做一次随机增强，增强后的图片再进入 masked modeling。
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 直接运行本文件时，把项目根目录加入搜索路径，方便导入 config。
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import config
    from utils import run_utils

    train_data = PreDataset(root=config.train_data_path, transform=config.train_transform)
    img, target = train_data[0]
    run_utils.log_info(f"[Dataset] samples={len(train_data)} classes={train_data.classes}")
    run_utils.log_info(f"[Dataset] image_shape={tuple(img.shape)} target={target}")
