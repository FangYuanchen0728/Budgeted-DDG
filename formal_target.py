"""Residual class-text subspace alignment target for Budgeted DDG.

Given the frozen CLIP image-teacher embedding v and the orthonormal basis U
spanning the C-class text embeddings, we construct:
    v_tilde_gamma = U U^T v + gamma * (I - U U^T) v,   gamma in [0, 1].
For every gamma in [0, 1], class-text inner products are preserved identically
before cosine normalization (e_c^T v_tilde_gamma = e_c^T v for all c), while
gamma in (0, 1) keeps the target transform invertible (default: gamma = 0.15).
"""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from subspace_dfc import build_basis, projection_precision


@torch.no_grad()
def residual_project(v, basis, gamma=0.15):
    """Apply residual class-text subspace projection to image targets v."""
    proj = (v @ basis) @ basis.T
    if gamma == 0.0:
        return proj
    if gamma == 1.0:
        return v
    return proj + gamma * (v - proj)


@torch.no_grad()
def image_target(sd, hparams, image, text, step):
    """Compute the Stage-I/II alignment image target."""
    arm = hparams.get("dfc_image_target", "ddg")
    if arm == "text_only":
        return text
    if arm == "ddg":
        return image
    if arm != "projected_image":
        raise ValueError(f"Unknown dfc_image_target: {arm}")

    prime_basis(sd, hparams)
    gamma = hparams.get("residual_gamma", None)
    if gamma is None:
        gamma = float(os.environ.get("DDG_RESIDUAL_GAMMA", "0.15"))
    else:
        gamma = float(gamma)
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"residual_gamma must be in [0, 1], got {gamma}")

    with projection_precision(image.device.type):
        v = image.detach().float()
        basis = sd._image_target_basis.to(v.device)
        target = residual_project(v, basis, gamma=gamma)
        norms = target.norm(dim=-1)
        assert torch.isfinite(target).all() and (norms > 1e-6).all()
        if step % 200 == 0:
            texts = sd._image_target_texts.to(v.device)
            before = v @ texts.T
            after = target @ texts.T
            torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(
                    f"DDG image-target audit step={step} gamma={gamma} "
                    f"min_norm={norms.min().item():.6g} "
                    f"max_inner_error={(before - after).abs().max().item():.6g} "
                    f"top1_rounding_changes={(before.argmax(1) != after.argmax(1)).sum().item()}",
                    flush=True,
                )
        return target


@torch.no_grad()
def prime_basis(sd, hparams):
    if not hasattr(sd, "_image_target_basis"):
        asset = Path(__file__).with_name("original_text_heads.npz")
        basis, text_vectors, audit = build_basis(
            sd,
            hparams["dfc_dataset"],
            hparams["class_names"],
            asset if asset.exists() else None,
        )
        sd._image_target_basis = basis
        sd._image_target_texts = text_vectors
        if not dist.is_initialized() or dist.get_rank() == 0:
            print("DDG teacher-target basis " + json.dumps(audit), flush=True)
