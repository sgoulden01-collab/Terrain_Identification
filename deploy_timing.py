# =============================================================================================
# deploy_timing.py - deployment size and speed of SP-GNN (A3), SP-GNN-R (D1) and the FCN
#
# Times every stage of each model separately on 30 validation images after 3 warm-up images,
# one image at a time, and reports the median per image. Run on the T4 GPU and on the CPU.
#   SP-GNN  : superpixels -> features -> graph -> network -> assignment back to pixels
#   SP-GNN-R: the same plus ResNet-50 features and PCA
#   FCN     : resize to 512x272 -> network -> enlarge to full size
# Also records parameter counts, peak GPU memory and each model's mIoU on the timed images (as a
# check that everything is wired correctly).
# Outputs: deploy_timing_<gpu|cpu>_per_image.csv, _summary.csv and _info.json
# =============================================================================================

import csv
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import modelA_deep as md
import modelA_features as mf
import modelA_gnn as ma

# ---- settings: superpixel count, FCN input size, ImageNet normalisation
N_CLASSES, IGNORE = 8, 255
N_SEGMENTS = 600
FCN_SIZE_WH = (512, 272)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---- helpers
# Waits for queued GPU work so each time reading is accurate.
def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


# >>> The SP-GNN's own features only (colour, position, LBP) - no wavelets, since A3 does not use
# them - so their extraction time is measured fairly.
def a3_features(rgb, seg, n):
    H, W = seg.shape
    f_rgb = rgb.astype(np.float64) / 255.0
    f_lab = mf.rgb2lab(rgb)
    m_rgb = mf.segment_means(seg, f_rgb, n)
    s_rgb = np.sqrt(np.maximum(mf.segment_means(seg, f_rgb ** 2, n) - m_rgb ** 2, 0))
    m_lab = mf.segment_means(seg, f_lab, n)
    s_lab = np.sqrt(np.maximum(mf.segment_means(seg, f_lab ** 2, n) - m_lab ** 2, 0))
    m_lab = m_lab / np.array([100.0, 128.0, 128.0])
    s_lab = s_lab / np.array([100.0, 128.0, 128.0])
    rows, cols = np.mgrid[0:H, 0:W]
    pos = mf.segment_means(seg, np.stack([rows / H, cols / W], -1), n)
    size = np.bincount(seg.ravel(), minlength=n) / (H * W)
    grey = f_rgb.mean(2)
    lbp = mf.local_binary_pattern((grey * 255).astype(np.uint8), P=8, R=1, method="uniform")
    lbp_hist = mf.segment_means(seg, np.eye(10)[lbp.astype(int).clip(0, 9)], n)
    return np.concatenate([m_rgb, s_rgb, m_lab, s_lab, pos, size[:, None], lbp_hist], 1).astype(np.float32)


# Confirms those features equal the corresponding columns of modelA_features.features.
def check_a3_features(rgb, seg, n):
    full = mf.features(rgb, seg, n)
    g = mf.FEATURE_GROUPS
    saved_cols = list(range(*g["colour"])) + list(range(*g["position"])) + list(range(*g["lbp"]))
    ours = a3_features(rgb, seg, n)
    if not np.allclose(ours, full[:, saved_cols], atol=1e-5):
        raise SystemExit("A3 features here differ from modelA_features.features")


# Model of a run with its kept-epoch weights and standardiser.
def load_gnn(run_dir, device):
    hist = pd.read_csv(os.path.join(run_dir, "history.csv")).to_dict("records")
    i = ma.select_epoch(hist, "rolling")
    ck = torch.load(os.path.join(run_dir, "all_epochs.pt"), map_location="cpu", weights_only=False)
    cfg, state = ck["config"], ck["states"][i]
    model = ma.TextureGraph(state["inp.weight"].shape[1], cfg["hidden"], cfg["layers"], N_CLASSES,
                            cfg["dropout"], cfg["use_graph"], cfg.get("contrast", "none"))
    model.load_state_dict(state)
    mean = np.asarray(ck["mean"], np.float32)
    std = np.asarray(ck["std"], np.float32)
    return model.to(device).eval(), mean, std, i + 1


# Network prediction for one image graph.
@torch.no_grad()
def gnn_predict(model, x, e, mean, std, device):
    xs = torch.from_numpy((x - mean) / std).to(device)
    src = torch.from_numpy(np.concatenate([e[0], e[1]]).astype(np.int64)).to(device)
    dst = torch.from_numpy(np.concatenate([e[1], e[0]]).astype(np.int64)).to(device)
    return model(xs, src, dst).argmax(1).cpu().numpy()


# FCN with its kept-epoch weights.
def load_fcn(run_dir, device):
    from torchvision.models.segmentation import fcn_resnet50
    model = fcn_resnet50(weights=None, weights_backbone=None, num_classes=N_CLASSES, aux_loss=False)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_rolling.pt"), map_location="cpu"))
    return model.to(device).eval()


# Parameter count, and a confusion matrix for the wiring check.
def n_params(module):
    return sum(p.numel() for p in module.parameters())


def confusion(pred, lab):
    valid = lab != IGNORE
    idx = lab[valid].astype(np.int64) * N_CLASSES + pred[valid].astype(np.int64)
    return np.bincount(idx, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


# ---- stage timing
# Stopwatch recording the milliseconds spent in each named stage.
class Clock:
    def __init__(self, device):
        self.device, self.times = device, {}
        sync(device)
        self.t = time.perf_counter()

    def lap(self, name):
        sync(self.device)
        now = time.perf_counter()
        self.times[name] = (now - self.t) * 1000.0
        self.t = now


# >>> Full SP-GNN / SP-GNN-R pipeline for one photo, each stage timed.
@torch.no_grad()
def run_superpixel_model(rgb, gnn, mean, std, device, deep=None):
    c = Clock(device)
    # stage: SLIC superpixels
    seg = mf.superpixels(rgb, N_SEGMENTS)
    n = int(seg.max()) + 1
    c.lap("superpixels")
    # stage: node features
    x = a3_features(rgb, seg, n)
    c.lap("features")
    # stage (SP-GNN-R only): ResNet-50 features per superpixel, projected with the saved PCA
    if deep is not None:
        net, pca_mean, pca_comp = deep
        z = ((md.superpixel_deep(net, rgb, seg, device) - pca_mean) @ pca_comp).cpu().numpy()
        x = np.concatenate([x, z.astype(np.float32)], 1)
        c.lap("deep_features")
    # stage: graph edges
    e = mf.edges(seg)
    c.lap("graph")
    # stage: graph network
    p = gnn_predict(gnn, x, e, mean, std, device)
    c.lap("gnn")
    # stage: assign each superpixel's class to its pixels
    pred = p[seg]
    c.lap("paint")
    return pred, c.times


# >>> Full FCN pipeline for one photo: resize, network, enlarge, each stage timed.
@torch.no_grad()
def run_fcn(rgb, model, device):
    c = Clock(device)
    small = np.asarray(Image.fromarray(rgb).resize(FCN_SIZE_WH, Image.BILINEAR), np.float32) / 255.0
    x = torch.from_numpy(((small - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]).to(device)
    c.lap("shrink")
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        logits = model(x)["out"]
    c.lap("network")
    H, W = rgb.shape[:2]
    pred = F.interpolate(logits.float(), size=(H, W), mode="bilinear", align_corners=False).argmax(1)[0]
    pred = pred.cpu().numpy()
    c.lap("enlarge")
    return pred, c.times


# ---- main
# >>> Times all three models on the same images and summarises the results.
def time_all(rgb_dir, prepared, runs_dir, deep_dir, device, n_images=30, n_warmup=3, seed=0,
             out_dir=None):
    # fixed random sample of validation images, loaded into memory first (disk time excluded)
    rows = list(csv.DictReader(open(os.path.join(prepared, "splits.csv"))))
    val = sorted(int(r["image_id"]) for r in rows if r["split"] == "val")
    ids = random.Random(seed).sample(val, n_images + n_warmup)
    photos = {k: np.array(Image.open(os.path.join(rgb_dir, f"iid{k:06d}", "rgb.jpg")).convert("RGB"))
              for k in ids}
    masks = {k: np.asarray(Image.open(os.path.join(prepared, "masks_full", f"iid{k:06d}.png"))) for k in ids}

    # feature check before timing
    first = photos[ids[0]]
    seg0 = mf.superpixels(first, N_SEGMENTS)
    check_a3_features(first, seg0, int(seg0.max()) + 1)

    # load the seed-0 kept-epoch models, the frozen ResNet-50 and the PCA
    a3, a3_mean, a3_std, a3_ep = load_gnn(os.path.join(runs_dir, "modelA_experiments", "A3_seed0"), device)
    d1, d1_mean, d1_std, d1_ep = load_gnn(os.path.join(runs_dir, "modelA_experiments", "D1_seed0"), device)
    net = md.backbone(device)
    pca = np.load(os.path.join(deep_dir, "pca.npz"))
    pca_mean = torch.from_numpy(pca["mean"]).float().to(device)
    pca_comp = torch.from_numpy(pca["components"]).float().to(device)
    fcn = load_fcn(os.path.join(runs_dir, "fcn_final_seed0"), device)

    # one function per model, and its size
    models = {
        "A3": lambda rgb: run_superpixel_model(rgb, a3, a3_mean, a3_std, device),
        "D1": lambda rgb: run_superpixel_model(rgb, d1, d1_mean, d1_std, device, (net, pca_mean, pca_comp)),
        "FCN": lambda rgb: run_fcn(rgb, fcn, device),
    }
    size = {
        "A3": dict(trainable_params=n_params(a3), frozen_params=0),
        "D1": dict(trainable_params=n_params(d1), frozen_params=n_params(net)),
        "FCN": dict(trainable_params=n_params(fcn), frozen_params=0),
    }

    per_image, summary = [], []
    # ---- per model: warm-up, timed images, peak GPU memory, medians per stage
    for name, fn in models.items():
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        for k in ids[:n_warmup]:
            fn(photos[k])
        cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
        for k in ids[n_warmup:]:
            pred, t = fn(photos[k])
            cm += confusion(pred, masks[k])
            per_image.append({"device": device, "model": name, "image_id": k, **t, "total": sum(t.values())})
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.startswith("cuda") else float("nan")
        df = pd.DataFrame([r for r in per_image if r["model"] == name]).dropna(axis=1, how="all")
        stages = [c for c in df.columns if c not in ("device", "model", "image_id")]
        s = {"device": device, "model": name, "images": len(df),
             "mIoU_on_timed_images": ma.scores(cm)["mIoU"],
             "peak_gpu_memory_MB": peak, **size[name]}
        for st in stages:
            s[f"{st}_median_ms"] = float(df[st].median())
        s["total_p25_ms"] = float(df["total"].quantile(0.25))
        s["total_p75_ms"] = float(df["total"].quantile(0.75))
        summary.append(s)
        print(f"{device:4s} {name:3s}: median {s['total_median_ms']:8.1f} ms per image "
              f"(middle half {s['total_p25_ms']:.0f}-{s['total_p75_ms']:.0f} ms), "
              f"mIoU on these images {s['mIoU_on_timed_images']:.3f}")

    # ---- record the hardware and settings, then save
    info = {"device": device, "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else "none",
            "cpu_threads": torch.get_num_threads(), "image_ids": ids[n_warmup:], "warmup_ids": ids[:n_warmup],
            "A3_epoch": a3_ep, "D1_epoch": d1_ep, "torch": torch.__version__}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        tag = "gpu" if device.startswith("cuda") else "cpu"
        pd.DataFrame(per_image).to_csv(os.path.join(out_dir, f"deploy_timing_{tag}_per_image.csv"), index=False)
        pd.DataFrame(summary).to_csv(os.path.join(out_dir, f"deploy_timing_{tag}_summary.csv"), index=False)
        json.dump(info, open(os.path.join(out_dir, f"deploy_timing_{tag}_info.json"), "w"), indent=2)
    return pd.DataFrame(summary), info
