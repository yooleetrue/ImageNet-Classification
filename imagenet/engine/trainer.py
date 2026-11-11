import math
import torch
import torch.nn as nn
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel
from imagenet.engine.metrics import ClassificationMetrics
from imagenet.utils.distributed import is_main_process


def build_optimizer(model, config):
    cfg = config["training"]

    return torch.optim.SGD(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        momentum=float(cfg["momentum"]),
        weight_decay=float(cfg["weight_decay"]),
        nesterov=True,
    )


def build_scheduler(optimizer, config):
    cfg = config["training"]

    epochs = int(cfg["epochs"])
    warmup_epochs = int(cfg["warmup_epochs"])

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / max(1, warmup_epochs)

        progress = (
            (epoch - warmup_epochs)
            / max(1, epochs - warmup_epochs)
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda,
    )


def build_criterion(config, device):
    smoothing = float(
        config["training"].get("label_smoothing", 0.0)
    )

    return nn.CrossEntropyLoss(
        label_smoothing=smoothing
    ).to(device)


def mixup_data(images, targets, alpha):
    if alpha <= 0:
        return images, targets, targets, 1.0

    lam = float(
        torch.distributions.Beta(alpha, alpha).sample().item()
    )

    index = torch.randperm(
        images.size(0),
        device=images.device,
    )

    mixed_images = (
        lam * images + (1.0 - lam) * images[index]
    )

    return mixed_images, targets, targets[index], lam


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    epoch,
    config,
    logger=None,
    scaler=None,
):
    model.train()

    cfg = config["training"]
    precision = config.get("precision", {}).get("mode", "bf16")
    mixup_alpha = float(cfg.get("mixup_alpha", 0.0))
    log_interval = int(
        config.get("logging", {}).get("log_interval", 100)
    )

    if precision == "bf16":
        amp_dtype = torch.bfloat16
    elif precision == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    use_amp = device.type == "cuda" and amp_dtype is not None

    metrics = ClassificationMetrics(device)

    total_steps = len(train_loader)

    for step, (images, targets) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        images, targets_a, targets_b, lam = mixup_data(
            images, targets, mixup_alpha
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype if use_amp else torch.float32,
            enabled=use_amp,
        ):
            outputs = model(images)

            if mixup_alpha > 0:
                loss = (
                    lam * criterion(outputs, targets_a)
                    + (1.0 - lam) * criterion(outputs, targets_b)
                )
            else:
                loss = criterion(outputs, targets)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Mixup 模式下训练准确率仅作为诊断指标；
        # 正式准确率以不使用 Mixup 的验证集结果为准。
        metric_targets = targets_a
        metrics.update(outputs.detach(), metric_targets, loss.detach())

        if (
            logger is not None
            and is_main_process()
            and (step + 1) % log_interval == 0
        ):
            logger.log(
                f"Epoch {epoch + 1}/{cfg['epochs']} "
                f"Step {step + 1}/{total_steps} "
                f"Loss={loss.item():.4f}"
            )

    return metrics.compute(distributed=True)


def train_one_step(
    model,
    optimizer,
    criterion,
    images,
    targets,
    device,
    precision="bf16",
    scaler=None,
):
    model.train()

    images = images.to(device)
    targets = targets.to(device)

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }.get(precision)

    use_amp = device.type == "cuda" and dtype is not None

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type=device.type,
        dtype=dtype if use_amp else torch.float32,
        enabled=use_amp,
    ):
        outputs = model(images)
        loss = criterion(outputs, targets)

    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    return loss.detach().item()
