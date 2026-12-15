"""Exactly half of an odd local batch across two data-parallel ranks."""
import torch


def half_indices(sizes, step, rank, device):
    assert rank in (0, 1) and sizes and all(n == sizes[0] and n % 2 == 1 for n in sizes)
    # A common random coin decides which rank gets the extra sample in the
    # first source domain. Alternate by domain to keep local workloads balanced.
    coin = torch.Generator().manual_seed(209531 + 100003 * int(step))
    first_extra = int(torch.randint(2, (1,), generator=coin))
    order = torch.Generator().manual_seed(20261127 + 100003 * int(step) + 1009 * rank)
    parts = []
    start = 0
    for d, n in enumerate(sizes):
        k = n // 2 + (rank == (first_extra + d) % 2)
        parts.append(start + torch.randperm(n, generator=order)[:k])
        start += n
    return torch.cat(parts).sort().values.to(device)


def check():
    signs = set()
    for step in range(256):
        sizes = [11] * 5
        x = [torch.arange(55, dtype=torch.float64) + rank * 55 for rank in range(2)]
        idx = [half_indices(sizes, step, rank, "cpu") for rank in range(2)]
        counts = [torch.bincount(i // 11, minlength=5) for i in idx]
        assert (counts[0] + counts[1] == 11).all() and all(i.unique().numel() == len(i) for i in idx)
        assert sorted(map(len,idx)) == [27,28]
        signs.add(int(counts[0][0]))
        mean = sum(x[r][idx[r]].mean() * (len(idx[r])/27.5) for r in range(2))/2
        torch.testing.assert_close(mean, torch.cat([x[r][idx[r]] for r in range(2)]).mean())
    assert signs == {5,6}
