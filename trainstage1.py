import argparse

import torch

import config
from model import BEiT
from utils import loaddataset
from utils import run_utils


def get_device(device=None):
    """优先使用命令行指定的 GPU；没有 CUDA 时自动回退到 CPU。"""
    return run_utils.get_device(device)


def train(args):
    device = get_device(args.device)
    run_utils.log_info(f"[Stage1] device={device}")

    # 第一阶段只需要图片本身；标签会被数据集返回，但不会参与 masked modeling loss。
    train_dataset = loaddataset.PreDataset(
        root=config.train_data_path,
        transform=config.build_train_transform(args.image_size),
    )
    train_data = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    if len(train_data) == 0:
        raise ValueError("batch_size is larger than the training set, please reduce --batch_size.")

    # BEiTStage1 会随机 mask 一部分 patch，并训练模型重建这些 patch。
    model = BEiT.BEiTStage1(
        image_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        mask_ratio=args.mask_ratio,
    ).to(device)

    # BEiT/ViT 类模型通常使用 AdamW 和较大的 weight_decay。
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 每次训练创建一个新的时间戳目录，不覆盖之前的运行结果。
    run_dir = run_utils.create_run_dir("stage1")
    run_utils.log_info(f"[Stage1] run_dir={run_dir}")
    run_utils.log_info(
        f"[Stage1] samples={len(train_dataset)} batches={len(train_data)} "
        f"batch_size={args.batch_size} mask_ratio={args.mask_ratio}"
    )
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={
            "classes": train_dataset.classes,
            "best_metric": "min_loss",
            "method": "BEiT masked image modeling",
        },
    )

    losses = []
    best_loss = float("inf")
    best_model_path = run_dir / "model_stage1_best.pth"
    latest_model_path = run_dir / "model_stage1_latest.pth"

    # 根据 epoch 平均重建 loss 选择 best 权重。
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        run_utils.log_info(f"[Stage1] epoch {epoch}/{args.max_epoch} start")
        total_loss = 0.0
        for batch, (data, _) in enumerate(train_data):
            step = batch + 1
            data = data.to(device)

            # forward 内部会生成随机 mask，并只在 masked patch 上计算 MSE loss。
            loss, _, _, _ = model(data)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.detach().item()
            if run_utils.should_print_step(step, len(train_data), args.print_interval):
                run_utils.log_info(
                    f"[Stage1] epoch {epoch}/{args.max_epoch} "
                    f"progress={run_utils.progress_text(step, len(train_data))} "
                    f"loss={loss.detach().item():.6f}"
                )

        epoch_loss = total_loss / len(train_data)

        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage1_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage1 BEiT Loss", "loss", run_dir / "stage1_loss.png")

        # latest 和 best 保存在本次 run 目录里；best 额外同步到 weights。
        torch.save(model.state_dict(), latest_model_path)

        is_best = epoch_loss < best_loss
        weights_best_path = None
        if is_best:
            best_loss = epoch_loss
            torch.save(model.state_dict(), best_model_path)
            weights_best_path, weights_run_path = run_utils.mirror_best_to_weights("stage1", best_model_path)
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"run_weights_path: {best_model_path}",
                    f"weights_path: {weights_best_path}",
                    f"weights_run_path: {weights_run_path}",
                ],
            )

        message = f"[Stage1] epoch {epoch}/{args.max_epoch} loss={epoch_loss:.6f} best_loss={best_loss:.6f}"
        if is_best:
            message += f" saved={weights_best_path} run_copy={weights_run_path}"
        run_utils.log_info(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BEiT stage1")
    parser.add_argument("--batch_size", default=128, type=int, help="batch size")
    parser.add_argument("--max_epoch", default=1000, type=int, help="pretraining epochs")
    parser.add_argument(
        "--device",
        "--gpu",
        dest="device",
        default=config.gpu_name,
        type=str,
        help="Device to use, e.g. cuda:0/0/cpu/-1",
    )
    parser.add_argument("--num_workers", default=0, type=int, help="data loader workers")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")
    parser.add_argument("--patch_size", default=config.patch_size, type=int, help="patch size")
    parser.add_argument("--embed_dim", default=192, type=int, help="transformer width")
    parser.add_argument("--depth", default=6, type=int, help="number of transformer blocks")
    parser.add_argument("--num_heads", default=3, type=int, help="number of attention heads")
    parser.add_argument("--mlp_ratio", default=4.0, type=float, help="MLP expansion ratio")
    parser.add_argument("--dropout", default=0.0, type=float, help="dropout rate")
    parser.add_argument("--mask_ratio", default=0.4, type=float, help="masked patch ratio")
    parser.add_argument("--print_interval", default=1, type=int, help="print one progress log every N batches, 0 disables batch logs")
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument("--weight_decay", default=0.05, type=float, help="weight decay")

    args = parser.parse_args()
    train(args)
