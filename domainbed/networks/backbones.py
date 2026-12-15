"""Student visual backbone loader (CLIP ViT-B/16 and ImageNet-1K ViT/DeiT/ResNet)."""
import os
from pathlib import Path

import clip
import timm
import torch
import torch.nn as nn
import torchvision.models


class Identity(nn.Module):
    def forward(self, x):
        return x


def _optional_local_weight(filename):
    weight_dir = os.environ.get("DDG_WEIGHT_DIR", "").strip()
    if weight_dir:
        candidate = Path(weight_dir) / filename
        if candidate.is_file():
            return candidate
    return None


def get_backbone(name, preserve_readout=False, pretrained=True):
    """Return (backbone_module, feature_dim) for CLIP or ImageNet-1K students."""
    if name == "clip_vit-b16":
        ckpt = os.environ.get("DDG_STUDENT_CHECKPOINT", "ViT-B/16")
        model, _ = clip.load(ckpt, device="cpu")
        return model.visual, 512

    if name == "resnet50":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        network = torchvision.models.resnet50(weights=weights)
        if not preserve_readout:
            network.fc = Identity()
        return network, 2048

    if name == "vit-small":
        local = _optional_local_weight("vit_small_patch16_224.pth")
        network = timm.create_model(
            "vit_small_patch16_224",
            pretrained=(pretrained and local is None),
            num_classes=0,
        )
        if local is not None:
            sd = torch.load(local, map_location="cpu", weights_only=False)
            network.load_state_dict(sd, strict=True)
        return network, 384

    if name == "deit-small":
        local = _optional_local_weight("deit_small_distilled_patch16_224.pth")
        network = timm.create_model(
            "deit_small_distilled_patch16_224",
            pretrained=(pretrained and local is None),
        )
        if local is not None:
            ckpt = torch.load(local, map_location="cpu", weights_only=False)
            sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            network.load_state_dict(sd, strict=True)
        network.head = Identity()
        network.head_dist = Identity()
        return network, 384

    if name == "vit-base":
        local = _optional_local_weight("vit_base_patch16_224.pth")
        network = timm.create_model(
            "vit_base_patch16_224",
            pretrained=(pretrained and local is None),
            num_classes=0,
        )
        if local is not None:
            sd = torch.load(local, map_location="cpu", weights_only=False)
            network.load_state_dict(sd, strict=True)
        return network, 768

    raise ValueError(
        f"Unsupported backbone '{name}'. Choose from: "
        "clip_vit-b16, vit-base, vit-small, deit-small, resnet50."
    )
