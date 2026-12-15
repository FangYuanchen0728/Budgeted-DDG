#!/usr/bin/env python3
"""CPU unit tests for Budgeted DDG:
  1. Residual class-text subspace projection (Eq. 8): exact class-text inner-product
     invariance for all gamma in [0, 1] and full-rank invertibility for gamma > 0.
  2. Full-reference budgeted diffusion query sampling (Eq. 7): exact domain-stratified
     uniform inclusion probabilities and zero-bias estimator across even/odd batches.
"""
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domainbed.lib.budget_sampling import choose
from formal_target import residual_project
from odd_budget import check as check_odd_budget


def test_residual_subspace_inner_product_and_invertibility():
    torch.manual_seed(0)
    d, num_classes, batch = 768, 65, 64
    class_texts = torch.randn(num_classes, d, dtype=torch.float64)
    class_texts = class_texts / class_texts.norm(dim=-1, keepdim=True)

    _, s, vh = torch.linalg.svd(class_texts, full_matrices=False)
    assert int((s > 1e-10).sum()) == num_classes
    U = vh.T.contiguous()

    v = torch.randn(batch, d, dtype=torch.float64)
    v = v / v.norm(dim=-1, keepdim=True)
    inner_before = v @ class_texts.T

    for gamma in (0.0, 0.15, 0.5, 1.0):
        v_tilde = residual_project(v, U, gamma=gamma)
        inner_after = v_tilde @ class_texts.T
        max_err = (inner_before - inner_after).abs().max().item()
        assert max_err < 1e-12, f"gamma={gamma}: max inner-product error {max_err}"

        # Verify target transform matrix T_gamma = U U^T + gamma (I - U U^T)
        P = U @ U.T
        T_gamma = P + gamma * (torch.eye(d, dtype=torch.float64) - P)
        eigvals = torch.linalg.eigvalsh(T_gamma)
        if gamma > 0.0:
            assert eigvals.min().item() > gamma - 1e-10, "T_gamma must be strictly invertible for gamma > 0"
        else:
            assert eigvals.min().item() < 1e-10, "Hard projection (gamma=0) collapses orthogonal complement"
    print("[PASS] Residual class-text subspace inner-product invariance & invertibility")


def test_budgeted_query_sampling():
    # Even batch sizes across all 4 budget ratios
    sizes = [16, 16, 16]
    n_total = sum(sizes)
    for rho in (1.0, 0.75, 0.5, 0.25):
        if rho == 1.0:
            assert choose(sizes, rho, step=0, device="cpu") is None
            continue
        counts = torch.zeros(n_total, dtype=torch.float64)
        n_steps = 2000
        expected_k = int(16 * rho)
        for step in range(n_steps):
            idx = choose(sizes, rho, step=step, device="cpu")
            assert len(idx) == 3 * expected_k
            assert idx.unique().numel() == len(idx)
            # Stratified per domain
            for d_i in range(3):
                in_dom = ((idx >= d_i * 16) & (idx < (d_i + 1) * 16)).sum().item()
                assert in_dom == expected_k
            counts[idx] += 1.0
        emp_prob = counts / n_steps
        max_dev = (emp_prob - rho).abs().max().item()
        assert max_dev < 0.04, f"rho={rho}: empirical inclusion prob deviated by {max_dev:.4f}"

    # Odd local batch across 2 DDP ranks (DomainNet local_batch=11)
    check_odd_budget()
    print("[PASS] Full-reference budgeted diffusion query sampling (even & odd DDP batches)")


if __name__ == "__main__":
    test_residual_subspace_inner_product_and_invertibility()
    test_budgeted_query_sampling()
    print("ALL TESTS PASSED!")
