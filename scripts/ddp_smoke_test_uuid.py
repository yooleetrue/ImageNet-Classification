import os
import torch
import torch.distributed as dist

def main():
    local_rank = int(os.environ["LOCAL_RANK"])

    # 先绑定当前进程的 GPU
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # 再初始化 NCCL
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    props = torch.cuda.get_device_properties(local_rank)
    free_mem, total_mem = torch.cuda.mem_get_info(local_rank)

    x = torch.tensor(
        [float(rank + 1)],
        device=device
    )

    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()

    print(
        f"Rank={rank}, "
        f"LocalRank={local_rank}, "
        f"WorldSize={world_size}, "
        f"GPU={props.name}, "
        f"UUID={getattr(props, 'uuid', 'unknown')}, "
        f"FreeMem={free_mem / 1024**3:.2f}GB, "
        f"AllReduce={x.item()}",
        flush=True
    )

    assert x.item() == 10.0

    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
