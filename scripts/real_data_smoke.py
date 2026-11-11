import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torch.nn.parallel import DistributedDataParallel as DDP

from imagenet.models.resnet import build_resnet50
from imagenet.datasets.parquet_dataset import ImageNetParquetDataset


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", local_rank)

    torch.manual_seed(2026)

    dataset = ImageNetParquetDataset(
        "datasets/hf_parquet/train",
        train=True,
        image_size=224,
    )

    # 每个 Rank 使用不同的真实图片
    samples_per_rank = 32
    start = rank * samples_per_rank

    subset = Subset(
        dataset,
        range(start, start + samples_per_rank),
    )

    loader = DataLoader(
        subset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = build_resnet50(
        num_classes=1000,
        pretrained=False,
    ).to(device)

    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001,
        momentum=0.9,
    )

    criterion = torch.nn.CrossEntropyLoss()

    dist.barrier()
    start_time = time.perf_counter()

    total_images = 0

    for step, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            outputs = model(images)
            loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        total_images += images.size(0)

        print(
            f"Rank={rank} Step={step + 1} "
            f"Loss={loss.item():.4f}",
            flush=True,
        )

    torch.cuda.synchronize()
    dist.barrier()

    elapsed = time.perf_counter() - start_time

    counts = torch.tensor(
        [total_images],
        device=device,
        dtype=torch.int64,
    )
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    if rank == 0:
        print("===== REAL DATA DDP RESULT =====")
        print("GPU count:", world_size)
        print("Images:", counts.item())
        print("Elapsed:", round(elapsed, 2), "seconds")
        print(
            "Throughput:",
            round(counts.item() / elapsed, 2),
            "images/sec",
        )
        print("REAL DATA TRAINING: PASS")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
