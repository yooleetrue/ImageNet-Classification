import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group("nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # 所有进程使用相同的初始模型参数
    torch.manual_seed(2026)

    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    ).to(device)

    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank
    )

    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01
    )

    # 各进程使用不同数据，检验梯度同步
    torch.manual_seed(2026 + rank)

    for step in range(5):
        x = torch.randn(32, 128, device=device)
        y = torch.randint(0, 10, (32,), device=device)

        optimizer.zero_grad(set_to_none=True)

        output = model(x)
        loss = nn.CrossEntropyLoss()(output, y)

        loss.backward()
        optimizer.step()

    # 收集各 Rank 更新后的模型参数
    flat = torch.cat([
        p.detach().flatten()
        for p in model.module.parameters()
    ])

    gathered = [
        torch.empty_like(flat)
        for _ in range(world_size)
    ]

    dist.all_gather(gathered, flat)

    max_diff = max(
        (gathered[i] - gathered[0]).abs().max().item()
        for i in range(world_size)
    )

    print(
        f"Rank={rank}, "
        f"GPU={torch.cuda.get_device_name(local_rank)}, "
        f"Loss={loss.item():.5f}, "
        f"MaxParamDiff={max_diff:.8e}",
        flush=True
    )

    assert max_diff < 1e-6

    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
