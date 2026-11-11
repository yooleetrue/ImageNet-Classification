import math
import random
from torch.utils.data import Sampler


class RowGroupBatchSampler(Sampler):
    def __init__(
        self, dataset, batch_size,
        num_replicas=1, rank=0, seed=2026
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.world_size = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        self.num_batches = (
            len(dataset) // (batch_size * num_replicas)
        )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        groups = [
            (
                start,
                self.dataset.ends[i]
            )
            for i, (_, _, start) in enumerate(self.dataset.groups)
        ]

        rng.shuffle(groups)

        indices = []
        for start, end in groups:
            part = list(range(start, end))
            rng.shuffle(part)
            indices.extend(part)

        global_batch = self.batch_size * self.world_size
        usable = len(indices) // global_batch * global_batch

        for j in range(self.num_batches):
            begin = (
                j * global_batch
                + self.rank * self.batch_size
            )
            yield indices[begin:begin + self.batch_size]
