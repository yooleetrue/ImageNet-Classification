import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

from imagenet.models.resnet import build_resnet50
from imagenet.datasets.parquet_dataset import ImageNetParquetDataset
from imagenet.datasets.group_sampler import RowGroupBatchSampler
from imagenet.engine.trainer import (
    build_optimizer, build_scheduler, build_criterion,
    mixup_data
)
from imagenet.engine.evaluator import (
    evaluate, ExactDistributedEvalSampler
)
from imagenet.engine.metrics import ClassificationMetrics
from imagenet.utils.distributed import (
    setup_distributed, cleanup_distributed,
    seed_everything, is_main_process
)
from imagenet.utils.checkpoint import (
    save_checkpoint, load_checkpoint
)
from imagenet.utils.logger import ExperimentLogger


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--resume", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--skip-validation", action="store_true")
    return p.parse_args()


def sync_buffers(model):
    if not dist.is_initialized():
        return
    for buffer in model.module.buffers():
        dist.broadcast(buffer, src=0)


def main():
    args = arguments()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    batch_size = args.batch_size or cfg["training"]["batch_size_per_gpu"]
    workers = (
        args.workers if args.workers is not None
        else cfg["data"]["num_workers"]
    )

    rank, world, local_rank, device = setup_distributed()
    seed_everything(cfg["experiment"]["seed"], rank)

    try:
        torch.backends.cudnn.benchmark = True

        train_ds = ImageNetParquetDataset(
            cfg["data"]["train_dir"],
            train=True,
            image_size=cfg["model"]["input_size"],
        )
        val_ds = ImageNetParquetDataset(
            cfg["data"]["val_dir"],
            train=False,
            image_size=cfg["model"]["input_size"],
        )

        train_sampler = RowGroupBatchSampler(
            train_ds,
            batch_size=batch_size,
            num_replicas=world,
            rank=rank,
            seed=cfg["experiment"]["seed"],
        )

        val_sampler = ExactDistributedEvalSampler(
            val_ds, num_replicas=world, rank=rank
        )

        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
        )

        model = build_resnet50(
            num_classes=cfg["experiment"]["num_classes"],
            pretrained=False,
        ).to(device)

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=True,
        )

        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        criterion = build_criterion(cfg, device)

        precision = cfg["precision"]["mode"]
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(precision)

        scaler = torch.amp.GradScaler(
            "cuda", enabled=precision == "fp16"
        )

        test_mode = args.max_steps > 0
        output_dir = (
            "logs/real_data_test" if test_mode
            else cfg["logging"]["output_dir"]
        )
        ckpt_dir = (
            "checkpoints/real_data_test" if test_mode
            else cfg["checkpoint"]["output_dir"]
        )
        logger = ExperimentLogger(output_dir, rank)

        start_epoch = 0
        best_top1 = -1.0

        if args.resume:
            info = load_checkpoint(
                args.resume, model, optimizer, scheduler, scaler
            )
            start_epoch = info["start_epoch"]
            best_top1 = info["best_metric"]

        epochs = cfg["training"]["epochs"]
        alpha = float(cfg["training"]["mixup_alpha"])

        for epoch in range(start_epoch, epochs):
            train_sampler.set_epoch(epoch)
            model.train()
            metrics = ClassificationMetrics(device)

            for step, (images, targets) in enumerate(train_loader):
                if args.max_steps and step >= args.max_steps:
                    break

                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                images, ya, yb, lam = mixup_data(
                    images, targets, alpha
                )

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    "cuda", dtype=dtype,
                    enabled=dtype is not None
                ):
                    outputs = model(images)
                    loss = (
                        lam * criterion(outputs, ya)
                        + (1 - lam) * criterion(outputs, yb)
                        if alpha > 0
                        else criterion(outputs, targets)
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                metrics.update(
                    outputs.detach(), ya, loss.detach()
                )

                if is_main_process() and (step + 1) % 10 == 0:
                    logger.log(
                        f"Epoch={epoch+1} Step={step+1} "
                        f"Loss={loss.item():.4f}"
                    )

            train_metrics = metrics.compute(distributed=True)
            scheduler.step()

            if args.skip_validation:
                val_metrics = None
            else:
                sync_buffers(model)
                val_metrics = evaluate(
                    model, val_loader, criterion, device,
                    precision=precision
                )

            lr = optimizer.param_groups[0]["lr"]

            if is_main_process():
                logger.log_metrics(
                    epoch + 1, "train", train_metrics, lr
                )
                if val_metrics is not None:
                    logger.log_metrics(
                        epoch + 1, "validation", val_metrics, lr
                    )

            current_top1 = (
                val_metrics["top1"] if val_metrics
                else best_top1
            )
            is_best = (
                val_metrics is not None
                and current_top1 > best_top1
            )
            best_top1 = max(best_top1, current_top1)

            save_checkpoint(
                path=f"{ckpt_dir}/latest.pth",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_top1,
                config=cfg,
                is_best=is_best,
            )

            if is_main_process():
                logger.log(f"Epoch {epoch+1} complete")

        if is_main_process():
            print("REAL IMAGENET TRAINING COMPLETED", flush=True)

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
