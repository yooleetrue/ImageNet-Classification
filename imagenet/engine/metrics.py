import torch
import torch.distributed as dist


class ClassificationMetrics:
    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self):
        # loss_sum, sample_count, top1_correct, top5_correct
        self.stats = torch.zeros(
            4, dtype=torch.float64, device=self.device
        )

    @torch.no_grad()
    def update(self, logits, targets, loss):
        batch_size = targets.size(0)

        max_k = min(5, logits.size(1))
        predictions = logits.topk(max_k, dim=1).indices
        correct = predictions.eq(targets.view(-1, 1))

        top1_correct = correct[:, :1].any(dim=1).sum()
        top5_correct = correct.any(dim=1).sum()

        self.stats[0] += loss.detach().double() * batch_size
        self.stats[1] += batch_size
        self.stats[2] += top1_correct.double()
        self.stats[3] += top5_correct.double()

    @torch.no_grad()
    def compute(self, distributed=True):
        result = self.stats.clone()

        if distributed and dist.is_initialized():
            dist.all_reduce(result, op=dist.ReduceOp.SUM)

        count = result[1].clamp_min(1.0)

        return {
            "loss": (result[0] / count).item(),
            "top1": (result[2] / count * 100).item(),
            "top5": (result[3] / count * 100).item(),
            "samples": int(result[1].item()),
        }
