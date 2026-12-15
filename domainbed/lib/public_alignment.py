"""Explicit distributed adaptations of the published single-GPU DDG objective.

The public repository omits domainbed/lib. These adapters are locally supplied;
they are not represented as files from the public commit.
"""
from contextlib import contextmanager
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def detached_domain_mean(features):
    """Mean over the current same-domain global batch; never across updates."""
    with torch.no_grad():
        # FP32 reduction avoids accumulating the BF16 partial sums across ranks.
        total = features.detach().float().sum(0, keepdim=True)
        count = torch.tensor(float(len(features)), device=features.device)
        if dist.is_initialized():
            dist.all_reduce(total)
            dist.all_reduce(count)
        if count.item() == 0:
            raise ValueError("Empty global source-domain batch")
        return (total / count).to(features.dtype)


class ExactDistributedEvalSampler(torch.utils.data.Sampler):
    """Disjoint evaluation shards, with no padding and no dropped examples."""
    def __init__(self, dataset, rank=None, world_size=None):
        self.dataset = dataset
        self.rank = dist.get_rank() if rank is None else rank
        self.world_size = dist.get_world_size() if world_size is None else world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return len(range(self.rank, len(self.dataset), self.world_size))


class GlobalReplacementBatchSampler:
    """A shared uniform replacement stream, partitioned by rank per step.

Matches the sampling distribution of DomainBed's single-card RandomSampler
(replacement=True). Its private RNG makes the index sequence reproducible for
one card versus four cards without claiming the original unpublished loader's
exact RNG ordering. Weighted/class-balanced sampling is deliberately unsupported.
"""
    def __init__(self, size, local_batch, seed, rank=0, world_size=1):
        if size <= 0 or local_batch <= 0:
            raise ValueError("Positive dataset and batch sizes required")
        self.size, self.local_batch, self.seed = size, local_batch, int(seed)
        self.rank, self.world_size = rank, world_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        while True:
            indices = torch.randint(self.size, (self.local_batch*self.world_size,), generator=generator)
            start = self.rank * self.local_batch
            yield indices[start:start+self.local_batch].tolist()


@contextmanager
def unwrapped_eval(model):
    """Uneven eval shard lengths must not trigger DDP forward collectives."""
    replaced = []
    def visit(module):
        for name, child in list(module.named_children()):
            if isinstance(child, DDP):
                replaced.append((module, name, child))
                setattr(module, name, child.module)
                visit(child.module)
            else:
                visit(child)
    try:
        visit(model)
        yield model.module if isinstance(model, DDP) else model
    finally:
        for module, name, child in reversed(replaced):
            setattr(module, name, child)
