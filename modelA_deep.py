# =============================================================================================
# modelA_deep.py - pretrained features per superpixel, for SP-GNN-R (run D1) and SP-MLP-R (D3)
#
#   1. the full-size photo goes through a frozen ImageNet ResNet-50, stopping at layer3: one
#      1,024-value description for every 16x16-pixel patch (no training of this network)
#   2. these values are averaged over each superpixel (the same superpixels as the SP-GNN)
#   3. PCA reduces 1,024 -> 64 values; PCA is fitted on TRAINING superpixels only (66% of the
#      variance kept) and then applied to every image
# Output: a features_deep folder = the existing features + 64 "deep" columns, and pca.npz.
# =============================================================================================

import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

# ImageNet channel statistics for the pretrained network's input.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# >>> Frozen ImageNet ResNet-50 truncated after layer3.
def backbone(device):
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval().to(device)


# >>> Average layer3 feature vector per superpixel for one photo.
@torch.no_grad()
def superpixel_deep(net, rgb, seg, device):
    x = torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float() / 255.0
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        f = net(x)
    # enlarge the coarse feature grid to half resolution and sample the superpixel map to match
    H, W = seg.shape
    h, w = H // 2, W // 2
    f = F.interpolate(f.float(), size=(h, w), mode="bilinear", align_corners=False)[0]
    s = torch.from_numpy(seg[0:2 * h:2, 0:2 * w:2].astype(np.int64)).to(device).reshape(-1)
    n = int(seg.max()) + 1
    # sum the vectors of each superpixel's pixels and divide by its pixel count
    flat = f.reshape(f.shape[0], -1).T
    sums = torch.zeros(n, f.shape[0], device=device).index_add_(0, s, flat)
    cnt = torch.bincount(s, minlength=n).float()
    out = sums / cnt.clamp(min=1)[:, None]
    # superpixels too small to appear at half resolution take the vector at their centre
    for m in (cnt == 0).nonzero().flatten().tolist():
        ys, xs = np.nonzero(seg == m)
        if len(ys):
            out[m] = f[:, min(int(ys.mean()) // 2, h - 1), min(int(xs.mean()) // 2, w - 1)]
    return out


# Finds the folder holding the iidXXXXXX photo folders inside an unzipped archive.
def find_rgb_root(base):
    for root, dirs, _ in os.walk(base):
        if any(d.startswith("iid") for d in dirs):
            return root
    raise FileNotFoundError(f"no iidXXXXXX folders under {base}")


# >>> Two passes over the images: fit PCA on training superpixels, then write every image.
def extract(rgb_dir, feat_dir, prepared, out_dir, device, n_components=64):
    os.makedirs(out_dir, exist_ok=True)
    split = {int(r["image_id"]): r["split"] for r in csv.DictReader(open(os.path.join(prepared, "splits.csv")))}
    ids = sorted(k for k in split if os.path.exists(os.path.join(feat_dir, f"iid{k:06d}.npz")))
    train_ids = [k for k in ids if split[k] == "train"]
    net = backbone(device)

    def deep_for(k):
        rgb = np.asarray(Image.open(os.path.join(rgb_dir, f"iid{k:06d}", "rgb.jpg")).convert("RGB"))
        seg = np.load(os.path.join(feat_dir, f"iid{k:06d}.npz"))["seg"].astype(np.int64)
        return superpixel_deep(net, rgb, seg, device)

    # ---- pass 1: PCA statistics from training superpixels only (running sums)
    t0 = time.time()
    s1 = torch.zeros(1024, dtype=torch.float64, device=device)
    s2 = torch.zeros(1024, 1024, dtype=torch.float64, device=device)
    n = 0
    for i, k in enumerate(train_ids, 1):
        d = deep_for(k).double()
        s1 += d.sum(0)
        s2 += d.T @ d
        n += len(d)
        if i % 100 == 0:
            print(f"pass 1 (PCA fit, train only): {i}/{len(train_ids)}  ({time.time() - t0:.0f}s)")
    # covariance -> eigenvectors -> top 64 components; saved to pca.npz
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    comps = evecs[:, :n_components]
    explained = float(evals[:n_components].clamp(min=0).sum() / evals.clamp(min=0).sum())
    np.savez(os.path.join(out_dir, "pca.npz"), mean=mean.cpu().numpy(), components=comps.cpu().numpy(),
             explained=explained, fitted_on=f"{n} training superpixels")
    print(f"PCA: {n_components} components keep {explained:.1%} of the variance ({n} training superpixels)")

    # ---- pass 2: every image -> 64 PCA values per superpixel, appended to its existing features
    t0, times = time.time(), []
    mean_f, comps_f = mean.float(), comps.float()
    for i, k in enumerate(ids, 1):
        t = time.time()
        z = ((deep_for(k) - mean_f) @ comps_f).cpu().numpy().astype(np.float32)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.time() - t)
        src = dict(np.load(os.path.join(feat_dir, f"iid{k:06d}.npz")))
        src["x"] = np.concatenate([src["x"], z], 1).astype(np.float32)
        np.savez_compressed(os.path.join(out_dir, f"iid{k:06d}.npz"), **src)
        if i % 200 == 0:
            print(f"pass 2 (all images): {i}/{len(ids)}  ({time.time() - t0:.0f}s)")

    # ---- feature_meta.json gains the 64 new column names and the "deep" group
    meta = json.load(open(os.path.join(feat_dir, "feature_meta.json")))
    n_hand = len(meta["feature_names"])
    meta["feature_names"] = meta["feature_names"] + [f"deep_pc{j + 1}" for j in range(n_components)]
    meta["feature_groups"]["deep"] = [n_hand, n_hand + n_components]
    meta["deep"] = {"network": "ResNet-50, ImageNet (IMAGENET1K_V1), frozen", "layer": "layer3 (1024 channels, stride 16)",
                    "pooling": "mean over each superpixel at half resolution", "pca_components": n_components,
                    "pca_variance_kept": explained, "pca_fitted_on": "training superpixels only",
                    "seconds_per_image_backbone_plus_pooling": float(np.mean(times))}
    json.dump(meta, open(os.path.join(out_dir, "feature_meta.json"), "w"), indent=2)
    print(f"done: {len(ids)} images; backbone + pooling {np.mean(times) * 1000:.0f} ms per image")
    return meta
