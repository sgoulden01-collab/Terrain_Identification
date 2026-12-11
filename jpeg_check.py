# =============================================================================================
# jpeg_check.py - JPEG sensitivity of the SP-GNN's hand-crafted features
#
# Tests whether wavelet energies are more affected by JPEG compression than LBP histograms and
# colour, which would help explain why LBP features beat wavelet features (A3 vs E0).
#   1. sample training / validation images (test sets refused)
#   2. compute superpixels once per image and keep them fixed
#   3. recompute the features after re-saving the photo as JPEG at quality 90 / 75 / 50
#   4. per feature: change relative to its normal spread, correlation with the original, and the
#      smooth-vs-rough-trail separation (standardised difference) relative to the change
# Outputs: jpeg_check_by_feature.csv and jpeg_check_summary.csv (one row per feature group).
# =============================================================================================

import argparse
import csv
import io
import os
import random

import numpy as np
from PIL import Image

import modelA_features as mf

# Class numbers of smooth trail and rough trail.
SMOOTH, ROUGH = 0, 2


# >>> Re-saves a photo as JPEG at the given quality (in memory) and reads it back.
def recompress(rgb, quality):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(buf).convert("RGB"))


# Command-line options: data folders, sample size, splits, JPEG qualities, seed, output folder.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True, help="yamaha_v0 folder")
    ap.add_argument("--prepared", required=True, help="prepared folder (masks_full, splits.csv)")
    ap.add_argument("--n", type=int, default=30, help="number of images to sample (0 = all in the splits)")
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    help="which splits to sample from; never use the test splits for analysis")
    ap.add_argument("--qualities", type=int, nargs="+", default=[90, 75, 50])
    ap.add_argument("--n-segments", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="jpeg_check")
    args = ap.parse_args()

    # ---- choose the sample of images (training / validation only)
    rows = list(csv.DictReader(open(os.path.join(args.prepared, "splits.csv"))))
    if any(s.startswith("test") for s in args.splits):
        raise SystemExit("Test splits are reserved for the final scoring; use train and/or val.")
    pool = sorted(int(r["image_id"]) for r in rows if r["split"] in args.splits)
    ids = pool if args.n <= 0 or args.n >= len(pool) else sorted(random.Random(args.seed).sample(pool, args.n))
    names, groups = mf.FEATURE_NAMES, mf.FEATURE_GROUPS

    # ---- per image: fixed superpixels, original features, and features after each recompression
    orig_all, labels_all, shifted = [], [], {q: [] for q in args.qualities}
    for i, k in enumerate(ids, 1):
        rgb, lab = mf.load(args.rgb, args.prepared, k)
        seg = mf.superpixels(rgb, args.n_segments)
        n = seg.max() + 1
        y, _, _ = mf.majority_labels(seg, lab, n)
        f0 = mf.features(rgb, seg, n)
        orig_all.append(f0)
        labels_all.append(y)
        for q in args.qualities:
            shifted[q].append(mf.features(recompress(rgb, q), seg, n))
        print(f"{i}/{len(ids)} iid{k:06d}: {n} superpixels")

    # ---- reference scales: each feature's spread, and the smooth vs rough trail difference
    f0 = np.concatenate(orig_all)
    y = np.concatenate(labels_all)
    spread = f0.std(0) + 1e-12
    sm, ro = f0[y == SMOOTH], f0[y == ROUGH]
    pooled = np.sqrt((sm.var(0) + ro.var(0)) / 2) + 1e-12
    separation = np.abs(sm.mean(0) - ro.mean(0))
    os.makedirs(args.out, exist_ok=True)

    # ---- per feature and quality: size of the change, correlation, separation; then group medians
    per_feature, summary = [], []
    for q in args.qualities:
        fq = np.concatenate(shifted[q])
        d = fq - f0
        for j, name in enumerate(names):
            per_feature.append({
                "quality": q, "feature": name,
                "median_abs_change_over_spread": float(np.median(np.abs(d[:, j])) / spread[j]),
                "mean_signed_change_over_spread": float(d[:, j].mean() / spread[j]),
                "correlation_with_original": float(np.corrcoef(f0[:, j], fq[:, j])[0, 1]) if f0[:, j].std() > 0 else 1.0,
                "smooth_rough_separation_over_change": float(separation[j] / (np.median(np.abs(d[:, j])) + 1e-12)),
                "smooth_rough_effect_size": float(separation[j] / pooled[j]),
            })
        for g, (a, b) in groups.items():
            sub = [r for r in per_feature if r["quality"] == q and names.index(r["feature"]) in range(a, b)]
            summary.append({
                "quality": q, "group": g, "features": b - a,
                "median_abs_change_over_spread": float(np.median([r["median_abs_change_over_spread"] for r in sub])),
                "mean_signed_change_over_spread": float(np.mean([r["mean_signed_change_over_spread"] for r in sub])),
                "median_correlation": float(np.median([r["correlation_with_original"] for r in sub])),
                "median_separation_over_change": float(np.median([r["smooth_rough_separation_over_change"] for r in sub])),
            })

    # ---- save both tables
    for path, data in (("jpeg_check_by_feature.csv", per_feature), ("jpeg_check_summary.csv", summary)):
        with open(os.path.join(args.out, path), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    # ---- print the per-group summary
    print(f"\n{len(ids)} images, {len(f0)} superpixels "
          f"({(y == SMOOTH).sum()} smooth trail, {(y == ROUGH).sum()} rough trail)")
    print(f"{'quality':>7} {'group':>9} {'change/spread':>14} {'signed shift':>13} {'correlation':>12} {'separation/change':>18}")
    for r in summary:
        sep = ("n/a (unchanged)" if r["median_abs_change_over_spread"] < 1e-9
               else f"{r['median_separation_over_change']:.1f}")
        print(f"{r['quality']:7d} {r['group']:>9} {r['median_abs_change_over_spread']:14.3f} "
              f"{r['mean_signed_change_over_spread']:13.3f} {r['median_correlation']:12.3f} {sep:>18}")


if __name__ == "__main__":
    main()
