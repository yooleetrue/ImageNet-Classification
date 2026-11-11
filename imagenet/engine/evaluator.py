import math
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

from imagenet.engine.metrics import ClassificationMetrics
from imagenet.utils.checkpoint import unwrap_model


class ExactDistributedEvalSampler(Sampler):
    """分布式验证采样，不补齐、不重复样本。"""

    def __init__(self, dataset, num_replicas=1, rank=0):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

        if rank >= num_replicas:
            raise ValueError("rank must be smaller than num_replicas")

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        return max(
            0,
            math.ceil(
                (len(self.dataset) - self.rank) / self.num_replicas
            )
        )


@torch.inference_mode()
def evaluate(
    model,
    val_loader,
    criterion,
    device,
    precision="bf16",
    logger=None,
    epoch=None,
):
    was_training = model.training
    model.eval()

    # 避免 DDP forward 中的跨 Rank buffer broadcast。
    eval_model = unwrap_model(model)

    amp_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }.get(precision)

    use_amp = device.type == "cuda" and amp_dtype is not None

    metrics = ClassificationMetrics(device)

    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype if use_amp else torch.float32,
            enabled=use_amp,
        ):
            outputs = eval_model(images)
            loss = criterion(outputs, targets)

        metrics.update(outputs, targets, loss)

    result = metrics.compute(distributed=True)

    if logger is not None and (
        not dist.is_initialized() or dist.get_rank() == 0
    ):
        logger.log(
            f"Validation Epoch={epoch} "
            f"Loss={result['loss']:.4f} "
            f"Top1={result['top1']:.2f}% "
            f"Top5={result['top5']:.2f}% "
            f"Samples={result['samples']}"
        )

    if was_training:
        model.train()

    return result
