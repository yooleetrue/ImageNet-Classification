import sys
import argparse
import os
import random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from imagenet.models.resnet import build_resnet50
from imagenet.engine.trainer import (
    build_optimizer,
    build_scheduler,
    build_criterion,
    train_one_epoch,
)
from imagenet.engine.evaluator import evaluate, ExactDistributedEvalSampler
from imagenet.utils.distributed import (
    setup_distributed,
    cleanup_distributed,
    seed_everything,
    is_main_process,
)
from imagenet.utils.checkpoint import save_checkpoint
from imagenet.utils.logger import ExperimentLogger


class SyntheticImageNet(Dataset):
    """仅用于训练链路测试，不代表真实 ImageNet 数据。"""

    def __init__(self, size=32, image_size=64, num_classes=1000, seed=2026):
        self.size = size
        self.image_size = image_size
        self.num_classes = num_classes
        self.seed = seed

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        generator = torch.Generator()
        generator.manual_seed(self.seed + index)

        image = torch.randn(
            3, self.image_size, self.image_size,
            generator=generator
        )
        label = int(index % self.num_classes)
        return image, label


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/baseline.yaml"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )
    parser.add_argument(
        "--resume",
        default=None
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not args.smoke_test:
        raise NotImplementedError(
            "真实 ImageNet 数据读取器尚未接入。"
            "当前请使用 --smoke-test 验证训练链路。"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Smoke Test 需要 CUDA GPU")

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True

    rank, world_size, local_rank, device = setup_distributed()

    try:
        seed_everything(
            config["experiment"]["seed"],
            rank
        )

        if is_main_process():
            print(
                f"DDP initialized: world_size={world_size}",
                flush=True
            )

        # Smoke Test 使用小尺寸随机数据
        num_classes = config["experiment"]["num_classes"]
        image_size = 64

        train_dataset = SyntheticImageNet(
            size=world_size * 8,
            image_size=image_size,
            num_classes=num_classes,
        )

        val_dataset = SyntheticImageNet(
            size=world_size * 4,
            image_size=image_size,
            num_classes=num_classes,
            seed=9000,
        )

        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )

        val_sampler = ExactDistributedEvalSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
        )

        batch_size = 4 if args.smoke_test else int(
            config["training"]["batch_size_per_gpu"]
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=0 if args.smoke_test else config["data"]["num_workers"],
            pin_memory=True,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=2 if args.smoke_test else batch_size,
            sampler=val_sampler,
            num_workers=0 if args.smoke_test else config["data"]["num_workers"],
            pin_memory=True,
        )

        model = build_resnet50(
            num_classes=num_classes,
            pretrained=False,
        ).to(device)

        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )

        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)
        criterion = build_criterion(config, device)

        precision = config["precision"]["mode"]
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(precision == "fp16"),
        )

        logger = ExperimentLogger(
            "logs/smoke_test" if args.smoke_test
            else config["logging"]["output_dir"],
            rank=rank,
        )

        start_epoch = 0
        best_metric = 0.0

        if args.resume:
            from imagenet.utils.checkpoint import load_checkpoint

            resume_info = load_checkpoint(
                args.resume,
                model,
                optimizer,
                scheduler,
                scaler,
            )
            start_epoch = resume_info["start_epoch"]
            best_metric = resume_info["best_metric"]

        epochs = 1 if args.smoke_test else int(
            config["training"]["epochs"]
        )

        for epoch in range(start_epoch, epochs):
            train_sampler.set_epoch(epoch)

            train_metrics = train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                epoch=epoch,
                config=config,
                logger=logger,
                scaler=scaler,
            )

            scheduler.step()

            val_metrics = evaluate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                precision=precision,
                logger=logger,
                epoch=epoch + 1,
            )

            lr = optimizer.param_groups[0]["lr"]

            if is_main_process():
                logger.log_metrics(
                    epoch + 1,
                    "train",
                    train_metrics,
                    lr,
                )
                logger.log_metrics(
                    epoch + 1,
                    "validation",
                    val_metrics,
                    lr,
                )

            is_best = val_metrics["top1"] > best_metric
            best_metric = max(
                best_metric,
                val_metrics["top1"],
            )

            save_checkpoint(
                path=(
                    "checkpoints/smoke_test/latest.pth"
                    if args.smoke_test
                    else config["checkpoint"]["output_dir"] + "/latest.pth"
                ),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_metric,
                config=config,
                is_best=is_best,
            )

            if is_main_process():
                logger.log(
                    f"Epoch {epoch + 1} completed. "
                    f"Best Top1={best_metric:.2f}%"
                )

        if is_main_process():
            print("TRAINING COMPLETED", flush=True)

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
