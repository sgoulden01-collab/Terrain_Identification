# =============================================================================================
# modelA_features.py - SP-GNN ("Model A") step 1: turn each photo into a graph of superpixels
#
# For every image, at full resolution:
#   1. SLIC superpixels - the photo is split into ~600 small regions of similar colour
#      (600 requested, compactness 10)
#   2. node features per superpixel:
#        colour   - RGB and Lab mean and spread                                  (12)
#        position - centre row / column and size                                 (3)
#        wavelet  - Haar wavelet energies, 3 scales x 3 directions               (9)
#        lbp      - rotation-invariant uniform LBP histogram (texture)           (10)
#   3. label per superpixel = majority class of its pixels (void ignored)
#   4. graph edges between superpixels that share a border
# It also measures the superpixel accuracy ceiling: the score obtained if every superpixel got
# its true majority class (mIoU 0.90 on validation), i.e. the best any superpixel model can do.
# Run ids: SP-GNN-W (E0) uses colour+position+wavelet; SP-GNN (A3) uses colour+position+lbp.
# Output: one features/iidXXXXXX.npz per image plus features/feature_meta.json.
# =============================================================================================

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pywt
from PIL import Image
from skimage.color import rgb2lab
from skimage.feature import local_binary_pattern
from skimage.segmentation import slic

# ---- settings: SLIC compactness and the wavelet used for the texture features
N_CLASSES, IGNORE = 8, 255
COMPACTNESS = 10
WAVELET, LEVELS = "haar", 3
FEATURE_GROUPS = {}


# Names of all feature columns and the column range of each feature group (colour, position,
# wavelet, lbp), so a model can select groups by name.
def _groups():
    names = ([f"rgb_mean_{c}" for c in "rgb"] + [f"rgb_std_{c}" for c in "rgb"] +
             [f"lab_mean_{c}" for c in "Lab"] + [f"lab_std_{c}" for c in "Lab"] +
             ["pos_row", "pos_col", "size"] +
             [f"wav_L{l}_{o}" for l in range(1, LEVELS + 1) for o in "HVD"] +
             [f"lbp_{i}" for i in range(10)])
    g = {"colour": [0, 12], "position": [12, 15], "wavelet": [15, 15 + 3 * LEVELS],
         "lbp": [15 + 3 * LEVELS, 25 + 3 * LEVELS]}
    return names, g


FEATURE_NAMES, FEATURE_GROUPS = _groups()


# Full-size photo and its full-size prepared mask.
def load(rgb_dir, prepared, k):
    rgb = np.asarray(Image.open(os.path.join(rgb_dir, f"iid{k:06d}", "rgb.jpg")).convert("RGB"))
    lab = np.asarray(Image.open(os.path.join(prepared, "masks_full", f"iid{k:06d}.png")))
    return rgb, lab


# >>> SLIC superpixels: splits the photo into ~n_segments regions of similar colour.
# Returns a map giving every pixel its superpixel number.
def superpixels(rgb, n_segments):
    return slic(rgb, n_segments=n_segments, compactness=COMPACTNESS, start_label=0,
                convert2lab=True).astype(np.int32)


# >>> Label of each superpixel: its most common class, the share of its pixels in that class
# (purity) and how many labelled pixels it has.
def majority_labels(seg, lab, n):
    cls = np.where(lab == IGNORE, N_CLASSES, lab).astype(np.int64)
    counts = np.bincount(seg.ravel() * (N_CLASSES + 1) + cls.ravel(),
                         minlength=n * (N_CLASSES + 1)).reshape(n, N_CLASSES + 1)[:, :N_CLASSES]
    labelled = counts.sum(1)
    y = np.where(labelled > 0, counts.argmax(1), IGNORE).astype(np.uint8)
    purity = np.where(labelled > 0, counts.max(1) / np.maximum(labelled, 1), 0)
    return y, purity.astype(np.float32), labelled


# Paints each superpixel's label onto its pixels and compares with the pixel labels
# (used for the superpixel accuracy ceiling).
def confusion_from_paint(seg, y, lab):
    painted = y[seg]
    valid = (lab != IGNORE) & (painted != IGNORE)
    idx = lab[valid].astype(np.int64) * N_CLASSES + painted[valid]
    return np.bincount(idx, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


# Average of any per-pixel quantity over each superpixel (the building block of every feature).
def segment_means(seg, values, n):
    flat = seg.ravel()
    area = np.bincount(flat, minlength=n).astype(np.float64)
    v = values.reshape(-1, values.shape[-1])
    return np.stack([np.bincount(flat, weights=v[:, c], minlength=n) for c in range(v.shape[1])], 1) \
        / np.maximum(area, 1)[:, None]


# >>> Node features for every superpixel of one image (all four groups, 34 columns).
def features(rgb, seg, n):
    H, W = seg.shape
    f_rgb = rgb.astype(np.float64) / 255.0
    f_lab = rgb2lab(rgb)
    # colour: mean and spread of R, G, B and of L, a, b
    m_rgb = segment_means(seg, f_rgb, n)
    s_rgb = np.sqrt(np.maximum(segment_means(seg, f_rgb ** 2, n) - m_rgb ** 2, 0))
    m_lab = segment_means(seg, f_lab, n)
    s_lab = np.sqrt(np.maximum(segment_means(seg, f_lab ** 2, n) - m_lab ** 2, 0))
    m_lab = m_lab / np.array([100.0, 128.0, 128.0])
    s_lab = s_lab / np.array([100.0, 128.0, 128.0])

    # position: centre row and column (relative), and size (share of the image)
    rows, cols = np.mgrid[0:H, 0:W]
    pos = segment_means(seg, np.stack([rows / H, cols / W], -1), n)
    size = np.bincount(seg.ravel(), minlength=n) / (H * W)

    # wavelet texture: undecimated Haar transform of the grey image, 3 scales x 3 directions; the
    # feature is the log of the average squared coefficient inside each superpixel
    grey = f_rgb.mean(2)
    coeffs = pywt.swt2(grey, WAVELET, level=LEVELS, trim_approx=False, norm=True)
    bands = [d for _, details in coeffs[::-1] for d in details]
    wav = np.log(segment_means(seg, np.stack([b ** 2 for b in bands], -1), n) + 1e-8)

    # LBP texture: histogram of local binary pattern codes inside each superpixel
    lbp = local_binary_pattern((grey * 255).astype(np.uint8), P=8, R=1, method="uniform")
    onehot = np.eye(10)[lbp.astype(int).clip(0, 9)]
    lbp_hist = segment_means(seg, onehot, n)

    return np.concatenate([m_rgb, s_rgb, m_lab, s_lab, pos, size[:, None], wav, lbp_hist], 1) \
        .astype(np.float32)


# >>> Graph edges: every pair of superpixels that touch (share a horizontal or vertical border).
def edges(seg):
    a = np.concatenate([seg[:, :-1].ravel(), seg[:-1, :].ravel()])
    b = np.concatenate([seg[:, 1:].ravel(), seg[1:, :].ravel()])
    m = a != b
    pairs = np.unique(np.sort(np.stack([a[m], b[m]], 1), 1), axis=0)
    return pairs.T.astype(np.int32)


# ---- parallel worker jobs
# Ceiling for one image at a given superpixel count (nothing saved).
def _ceiling_job(args):
    rgb_dir, prepared, k, n_segments = args
    rgb, lab = load(rgb_dir, prepared, k)
    t = time.time()
    seg = superpixels(rgb, n_segments)
    n = seg.max() + 1
    y, _, _ = majority_labels(seg, lab, n)
    return confusion_from_paint(seg, y, lab), n, time.time() - t


# Full extraction for one image: superpixels, labels, features, edges -> saved .npz
def _extract_job(args):
    rgb_dir, prepared, out, k, n_segments = args
    rgb, lab = load(rgb_dir, prepared, k)
    seg = superpixels(rgb, n_segments)
    n = seg.max() + 1
    y, purity, labelled = majority_labels(seg, lab, n)
    np.savez_compressed(os.path.join(out, f"iid{k:06d}.npz"), x=features(rgb, seg, n), y=y,
                        purity=purity, labelled=labelled.astype(np.int32), edges=edges(seg),
                        seg=seg.astype(np.int16))
    return k, n, confusion_from_paint(seg, y, lab)


# Per-class IoU from a confusion matrix.
def iou(cm):
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, tp / union, np.nan)


CLASS_NAMES = ["smooth_trail", "grass", "rough_trail", "puddle", "obstacle",
               "low_vegetation", "high_vegetation", "sky"]


# Two modes: --ceiling (compare superpixel counts by their accuracy ceiling) or full extraction.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True, help="yamaha_v0 folder (full-size photos)")
    ap.add_argument("--prepared", required=True, help="prepared folder (masks_full, splits.csv)")
    ap.add_argument("--out", default="features")
    ap.add_argument("--n-segments", type=int, default=600)
    ap.add_argument("--ceiling", type=int, nargs="*", help="only measure the ceiling for these sizes")
    ap.add_argument("--ceiling-splits", nargs="*", default=["train", "val"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    split = {int(r["image_id"]): r["split"] for r in csv.DictReader(open(os.path.join(args.prepared, "splits.csv")))}
    ids = sorted(k for k, s in split.items() if s != "buffer")

    # ---- mode 1: ceiling for each requested superpixel count, on training + validation images
    if args.ceiling:
        sel = [k for k in ids if split[k] in args.ceiling_splits]
        print(f"ceiling on {len(sel)} images ({', '.join(args.ceiling_splits)})")
        print(f"{'segments':>8} {'actual':>7} {'sec/img':>7} {'mIoU':>6}  " + " ".join(f"{c[:8]:>8}" for c in CLASS_NAMES))
        for n_seg in args.ceiling:
            with Pool(args.workers) as p:
                res = p.map(_ceiling_job, [(args.rgb, args.prepared, k, n_seg) for k in sel], chunksize=4)
            cm = sum(r[0] for r in res)
            v = iou(cm)
            print(f"{n_seg:8d} {np.mean([r[1] for r in res]):7.0f} {np.mean([r[2] for r in res]):7.2f} "
                  f"{np.nanmean(v):6.3f}  " + " ".join(f"{x:8.3f}" for x in v))
        return

    # ---- mode 2: extract and save the graph of every image in parallel
    os.makedirs(args.out, exist_ok=True)
    t = time.time()
    with Pool(args.workers) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(
                _extract_job, [(args.rgb, args.prepared, args.out, k, args.n_segments) for k in ids], chunksize=4), 1):
            res.append(r)
            if i % 100 == 0:
                print(f"{i}/{len(ids)}  ({time.time() - t:.0f}s)")
    # ---- ceiling per split at the chosen count, stored in feature_meta.json with the feature names
    ceil = {}
    for s in ("train", "val", "test_heldout", "test_typical"):
        cm = sum(c for k, _, c in res if split[k] == s)
        v = iou(cm)
        ceil[s] = {"mIoU": float(np.nanmean(v)), "IoU": dict(zip(CLASS_NAMES, np.round(v, 4).tolist()))}
    meta = {"n_segments_requested": args.n_segments, "compactness": COMPACTNESS,
            "mean_segments": float(np.mean([n for _, n, _ in res])), "wavelet": WAVELET, "levels": LEVELS,
            "feature_names": FEATURE_NAMES, "feature_groups": FEATURE_GROUPS, "classes": CLASS_NAMES,
            "ignore_index": IGNORE, "ceiling": ceil}
    json.dump(meta, open(os.path.join(args.out, "feature_meta.json"), "w"), indent=2)
    print(f"done: {len(res)} images in {time.time() - t:.0f}s, {meta['mean_segments']:.0f} superpixels per image")
    for s, c in ceil.items():
        print(f"ceiling {s:13s} mIoU {c['mIoU']:.3f}")


if __name__ == "__main__":
    main()
