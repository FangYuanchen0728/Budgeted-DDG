#!/usr/bin/env python3
"""Evaluate a trained DDG / Budgeted DDG checkpoint on cross-domain multi-rule visual matching.

Implements the cross-domain visual matching and retrieval evaluation protocol:
  - Pixel-deduplicated held-out source gallery (holdout_fraction=0.2, DomainBed seed) vs. held-out target queries.
  - Closed-set Head accuracy (%).
  - Exact 1-shot nearest-neighbor accuracy (analytical expectation over 1 gallery item per class).
  - 5-shot prototype accuracy (mean over 500 stratified without-replacement Monte Carlo trials).
  - Full-gallery L2-normalized class Prototype accuracy.
  - Category-macro full-gallery retrieval mAP and Hit@1.
Evaluated in both frozen visual backbone space (F_theta) and projected space (H_phi(F_theta)).

Example:
    python scripts/eval_matching.py \
        --checkpoint train_output/PACS/ddg-budgeted-clip-pacs-te3-b0.5-g0.15-s0/checkpoints/TE3_swad.pth \
        --dataset PACS --data_dir /path/to/datasets --target_env 3 --backbone clip_vit-b16
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.nn import functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domainbed.networks.backbones import get_backbone


def macro_score(values, classes):
    return float(np.mean([values[classes == c].mean() for c in np.unique(classes)]) * 100.0)


def expected_hit_1shot(scores_row, gallery_labels, true_class):
    """Exact expected 1-shot accuracy when sampling 1 gallery example uniformly per class."""
    classes = np.unique(gallery_labels)
    pos_scores = scores_row[gallery_labels == true_class]
    other_groups = [scores_row[gallery_labels == c] for c in classes if c != true_class]
    total = 0.0
    for s in pos_scores:
        prob = 1.0
        for g in other_groups:
            n_less = np.sum(g < s)
            n_eq = np.sum(g == s)
            prob *= (n_less + 0.5 * n_eq) / len(g)
        total += prob
    return total / len(pos_scores)


def eval_space(features, rows, target_env, k_shots=(5,), n_trials=500, seed=20261201):
    """Compute exact 1-shot, k-shot (MC), full prototype, macro mAP, and Hit@1."""
    y = np.array([r["label"] for r in rows])
    d = np.array([r["domain"] for r in rows])
    keep = np.array([r["keep"] for r in rows])
    q = np.flatnonzero((d == target_env) & keep)
    gallery = np.flatnonzero((d != target_env) & keep)

    f = features.astype(np.float64)
    f /= np.linalg.norm(f, axis=1, keepdims=True)

    scores = f[q] @ f[gallery].T
    order = np.argsort(-scores, axis=1, kind="stable")
    same = y[gallery][order] == y[q, None]
    npos = same.sum(axis=1)
    valid = npos > 0
    ap = ((same.cumsum(axis=1) / np.arange(1, len(gallery) + 1)) * same).sum(axis=1) / np.maximum(npos, 1)

    rng = np.random.default_rng(seed)
    pairs = []
    for domain in np.unique(d[gallery]):
        gi = gallery[d[gallery] == domain]
        labels = y[gi]
        classes = np.unique(labels)
        qi = q[np.isin(y[q], classes)]
        yq = y[qi]
        fq = f[qi]

        proto = np.stack([f[gi][labels == c].mean(0) for c in classes])
        proto /= np.linalg.norm(proto, axis=1, keepdims=True)
        proto_pred = classes[(fq @ proto.T).argmax(axis=1)]

        sim = fq @ f[gi].T
        hits_1 = np.array([expected_hit_1shot(row, labels, c) for row, c in zip(sim, yq)])

        k_res = {}
        cls_indices = [gi[labels == c] for c in classes]
        for k in k_shots:
            trial_accs = []
            for _ in range(n_trials):
                protos = []
                for idxs in cls_indices:
                    take = min(k, len(idxs))
                    chosen = rng.choice(idxs, size=take, replace=False)
                    m = f[chosen].mean(0)
                    m /= np.linalg.norm(m)
                    protos.append(m)
                P = np.stack(protos)
                pred_k = classes[(fq @ P.T).argmax(axis=1)]
                trial_accs.append(macro_score(pred_k == yq, yq))
            k_res[f"shot_{k}"] = float(np.mean(trial_accs))

        pairs.append(
            dict(
                support_domain=int(domain),
                one_shot=macro_score(hits_1, yq),
                prototype=macro_score(proto_pred == yq, yq),
                **k_res,
            )
        )

    out = dict(
        one_shot=float(np.mean([p["one_shot"] for p in pairs])),
        prototype=float(np.mean([p["prototype"] for p in pairs])),
        map=macro_score(ap[valid], y[q[valid]]),
        hit1=macro_score(same[valid, 0], y[q[valid]]),
    )
    for k in k_shots:
        out[f"shot_{k}"] = float(np.mean([p[f"shot_{k}"] for p in pairs]))
    return out


def build_dedup_manifest(dataset_dir, target_env, holdout_fraction=0.2, trial_seed=0):
    """Build pixel-deduplicated holdout source gallery + held-out target query manifest."""
    root = Path(dataset_dir)
    domains = sorted(p for p in root.iterdir() if p.is_dir())
    rows = []
    for idx, folder in enumerate(domains):
        images = ImageFolder(str(folder))
        ids = np.arange(len(images))
        seed = int(hashlib.md5(str((trial_seed, idx)).encode()).hexdigest(), 16) % (2**31)
        np.random.RandomState(seed).shuffle(ids)
        n = int(len(ids) * holdout_fraction)
        chosen = ids[n:] if idx == target_env else ids[:n]
        for i in chosen:
            path, label = images.samples[i]
            rows.append({"path": path, "label": int(label), "domain": idx})
    rows.sort(key=lambda r: (r["domain"] == target_env, r["path"]))
    seen = set()
    for r in rows:
        with Image.open(r["path"]) as im:
            rgb = im.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        r["keep"] = digest not in seen
        seen.add(digest)
    return rows


@torch.inference_mode()
def extract_features(backbone_name, checkpoint_path, rows, batch_size=128, device="cuda"):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_dict"] if "model_dict" in ckpt else ckpt

    net, _ = get_backbone(backbone_name, preserve_readout=False, pretrained=False)
    prefix = "featurizer.network."
    net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    net = net.float().eval().to(device)

    p = "proj_lyr.net."
    w0, b0 = state[p + "0.weight"].float().to(device), state[p + "0.bias"].float().to(device)
    w1, b1 = state[p + "1.weight"].float().to(device), state[p + "1.bias"].float().to(device)
    w3, b3 = state[p + "3.weight"].float().to(device), state[p + "3.bias"].float().to(device)
    wc, bc = state["classifier.weight"].float().to(device), state["classifier.bias"].float().to(device)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    bb_list, pr_list, preds = [], [], []
    for i in range(0, len(rows), batch_size):
        batch_imgs = [tf(Image.open(r["path"]).convert("RGB")) for r in rows[i : i + batch_size]]
        x = torch.stack(batch_imgs).to(device)
        feat = net(x)
        if feat.ndim == 3:
            feat = feat[:, 0, :]
        feat = feat.float()
        hidden = F.relu(F.layer_norm(F.linear(feat, w0, b0), (w1.shape[0],), w1, b1))
        proj = F.normalize(F.linear(hidden, w3, b3), dim=1)
        pred = F.linear(proj, wc, bc).argmax(dim=1)
        bb_list.append(feat.cpu().numpy())
        pr_list.append(proj.cpu().numpy())
        preds.extend(pred.cpu().tolist())
    return np.concatenate(bb_list), np.concatenate(pr_list), np.array(preds)


def main():
    parser = argparse.ArgumentParser(description="Multi-rule cross-domain matching & retrieval evaluator")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained SWAD checkpoint (.pth)")
    parser.add_argument("--dataset", type=str, required=True, choices=["PACS", "OfficeHome", "VLCS", "TerraIncognita"])
    parser.add_argument("--data_dir", type=str, required=True, help="Root DomainBed dataset directory")
    parser.add_argument("--target_env", type=int, required=True, help="Held-out target domain index")
    parser.add_argument("--backbone", type=str, default="clip_vit-b16",
                        choices=["clip_vit-b16", "vit-base", "vit-small", "deit-small", "resnet50"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_trials", type=int, default=500)
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_dir = Path(args.data_dir) / args.dataset
    if not ds_dir.is_dir():
        ds_dir = Path(args.data_dir)
    rows = build_dedup_manifest(ds_dir, args.target_env)
    bb, pr, preds = extract_features(args.backbone, args.checkpoint, rows, args.batch_size, device)

    d = np.array([r["domain"] for r in rows])
    y = np.array([r["label"] for r in rows])
    keep = np.array([r["keep"] for r in rows])
    q_mask = (d == args.target_env) & keep
    head_acc = float((preds[q_mask] == y[q_mask]).mean() * 100.0)

    res = {
        "dataset": args.dataset,
        "target_env": args.target_env,
        "backbone_arch": args.backbone,
        "head_accuracy": head_acc,
        "backbone": eval_space(bb, rows, args.target_env, k_shots=(5,), n_trials=args.n_trials),
        "projector": eval_space(pr, rows, args.target_env, k_shots=(5,), n_trials=args.n_trials),
    }
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
