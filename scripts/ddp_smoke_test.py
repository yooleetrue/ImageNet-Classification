import os
import socket
import torch
import torch.distributed as dist


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    device = torch.device("cuda", local_rank)
    value = torch.tensor([rank + 1.0], device=device)
    dist.all_reduce(value, op=dist.ReduceOp.SUM)

    print(
        "host", socket.gethostname(),
        "rank", rank,
        "lr", local_rank,
        "ws", world_size,
        "gpu", torch.cuda.get_device_name(local_rank),
        "res", value.item(),
        flush=True,
    )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
