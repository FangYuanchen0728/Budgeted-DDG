# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import torch
import torch.distributed as dist

class _InfiniteSampler(torch.utils.data.Sampler):
    """Wraps another Sampler to yield an infinite stream."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            for batch in self.sampler:
                yield batch


class SingleCardInfiniteDataLoader:
    """
    [DDP 新增] 强制单卡模式的 InfiniteDataLoader。
    即使在 DDP 环境下，也强制使用 RandomSampler/WeightedRandomSampler，
    确保能遍历整个数据集（而不是 1/N）。
    专门用于 Rank 0 的 Update BN。
    """
    def __init__(self, dataset, weights, batch_size, num_workers):
        # 注意：这里不调用 super().__init__，因为我们要重写逻辑，且不需要继承带来的 DDP 判断干扰
        
        if weights:
            sampler = torch.utils.data.WeightedRandomSampler(
                weights, replacement=True, num_samples=batch_size
            )
        else:
            sampler = torch.utils.data.RandomSampler(dataset, replacement=True)

        batch_sampler = torch.utils.data.BatchSampler(
            sampler, batch_size=batch_size, drop_last=True
        )

        self._infinite_iterator = iter(
            torch.utils.data.DataLoader(
                dataset,
                num_workers=num_workers,
                batch_sampler=_InfiniteSampler(batch_sampler),
            )
        )

    def __iter__(self):
        while True:
            yield next(self._infinite_iterator)

    def __len__(self):
        raise ValueError


class InfiniteDataLoader:
    def __init__(self, dataset, weights, batch_size, num_workers, seed=0):
        from domainbed.lib.public_alignment import GlobalReplacementBatchSampler
        if weights is not None:
            raise ValueError("Public-aligned runs require class_balanced=False")
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        sampler = GlobalReplacementBatchSampler(len(dataset), batch_size, seed, rank, world)
        generator = torch.Generator().manual_seed(int(seed) + rank + 100000)
        self._infinite_iterator = iter(torch.utils.data.DataLoader(
            dataset, num_workers=num_workers, batch_sampler=sampler, generator=generator))

    def __iter__(self):
        while True:
            yield next(self._infinite_iterator)

    def __len__(self):
        raise ValueError


class FastDataLoader:
    """
    DataLoader wrapper with slightly improved speed by not respawning worker
    processes at every epoch.
    [DDP] Supports custom sampler (e.g., DistributedSampler) and extra kwargs (e.g., pin_memory).
    """

    def __init__(self, dataset, batch_size, num_workers, shuffle=False, sampler=None, **kwargs):
        super().__init__()

        # [DDP] 1. 优先处理传入的 Sampler (通常是 DistributedSampler)
        if sampler is not None:
            self.sampler = sampler
        else:
            if shuffle:
                self.sampler = torch.utils.data.RandomSampler(dataset, replacement=False)
            else:
                self.sampler = torch.utils.data.SequentialSampler(dataset)

        # 2. 构建 BatchSampler
        batch_sampler = torch.utils.data.BatchSampler(
            self.sampler,
            batch_size=batch_size,
            drop_last=False,
        )

        # 3. 构建内部 DataLoader
        # 注意：这里把 **kwargs 传进去了，这样 pin_memory=True 就会生效
        self._infinite_iterator = iter(
            torch.utils.data.DataLoader(
                dataset,
                num_workers=num_workers,
                batch_sampler=_InfiniteSampler(batch_sampler),
                **kwargs 
            )
        )

        self._length = len(batch_sampler)

    def __iter__(self):
        for _ in range(len(self)):
            yield next(self._infinite_iterator)

    def __len__(self):
        return self._length