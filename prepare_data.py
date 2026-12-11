# =============================================================================================
# prepare_data.py - pre-processing into the "prepared" folder (data preparation)
#
#   - renumbers the original label palette (1-8) to classes 0-7, with void as 255 (ignored)
#   - resizes photos (bilinear) and masks (nearest neighbour) to 512x272 for the FCN
#   - keeps full-size masks (masks_full) so every model is scored at full resolution
#   - optionally swaps in the corrected (cleaned) masks from --corrected
#   - computes, from the TRAINING split only, the per-channel mean / std for normalisation and
#     the median-frequency class weights (capped at 10x)
#   - writes meta.json and copies splits.csv
# Run twice: with --corrected (-> prepared) and without (-> prepared_original), so results can be
# scored against both the corrected and the original labels.
# =============================================================================================

import argparse
import csv
import json
import os
import shutil

import numpy as np
from PIL import Image

CLASS_NAMES = ["smooth_trail", "grass", "rough_trail", "puddle",
               "obstacle", "low_vegetation", "high_vegetation", "sky"]
CLASS_COLOURS = [(178, 176, 153), (128, 255, 0), (156, 76, 30), (255, 0, 128),
                 (255, 0, 0), (0, 160, 0), (40, 80, 0), (1, 88, 255)]
# IGNORE: void label value; MAX_WEIGHT_RATIO: cap on largest / smallest class weight
IGNORE = 255
MAX_WEIGHT_RATIO = 10.0

# Lookup table: original palette index 1-8 -> class 0-7; index 0 (void) and anything else -> 255.
REMAP = np.full(256, IGNORE, np.uint8)
for i in range(8):
    REMAP[i + 1] = i


# Colour palette for the saved masks (class colours; everything else white).
def palette():
    p = [255, 255, 255] * 256
    for i, c in enumerate(CLASS_COLOURS):
        p[3 * i:3 * i + 3] = c
    return p


# Saves a class-number array as a palette PNG (values stay 0-7 / 255; colours only for viewing).
def save_mask(arr, path):
    im = Image.fromarray(arr, mode="P")
    im.putpalette(palette())
    im.save(path)


# Colours used in RGB label images, in palette order (index 0 = void = white).
ORIGINAL_COLOURS = [(255, 255, 255)] + CLASS_COLOURS


# Reads a label image as class numbers 0-7 / 255. Palette images are remapped directly; RGB
# images (e.g. corrected masks) are matched colour-by-colour, and any pixel that is not an exact
# class colour stops the run.
def load_original_mask(path):
    im = Image.open(path)
    if im.mode == "P":
        raw = np.asarray(im)
        bad = np.setdiff1d(np.unique(raw), np.arange(9))
        if bad.size:
            raise SystemExit(f"{path}: unexpected palette indices {bad.tolist()}")
        return REMAP[raw]
    rgb = np.asarray(im.convert("RGB")).astype(np.int32)
    key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    raw = np.full(key.shape, 255, np.uint8)
    for i, (r, g, b) in enumerate(ORIGINAL_COLOURS):
        raw[key == ((r << 16) | (g << 8) | b)] = i
    if (raw == 255).any():
        raise SystemExit(f"{path}: {(raw == 255).sum()} pixels are not exact class colours")
    return REMAP[raw]


# Pre-processing pipeline over every image.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="yamaha_v0 folder (originals, read only)")
    ap.add_argument("--splits", required=True, help="splits.csv from make_splits.py")
    ap.add_argument("--out", default="prepared")
    ap.add_argument("--corrected", help="folder of cleaned masks iidXXXXXX.png (optional)")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=272)
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip for Google Drive")
    args = ap.parse_args()

    # ---- every image must have a split from make_splits.py
    split_of = {int(r["image_id"]): r["split"] for r in csv.DictReader(open(args.splits))}
    ids = sorted(int(d[3:]) for d in os.listdir(args.data) if d.startswith("iid"))
    missing = [k for k in ids if k not in split_of]
    if missing:
        raise SystemExit(f"{len(missing)} images missing from splits.csv, e.g. {missing[:5]}")

    for sub in ("images", "masks", "masks_full"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    # ---- running totals for the training statistics and per-split class presence
    size = (args.width, args.height)
    ch_sum = np.zeros(3)
    ch_sq = np.zeros(3)
    n_px = 0
    train_counts = np.zeros(8, np.int64)
    presence = {s: np.zeros(8, int) for s in set(split_of.values())}
    corrected_used = []

    # ---- per image
    for n, k in enumerate(ids, 1):
        name = f"iid{k:06d}"
        src = os.path.join(args.data, name)
        mask_path = os.path.join(src, "labels.png")
        # use the corrected mask when one exists for this image
        if args.corrected:
            cand = os.path.join(args.corrected, f"{name}.png")
            if os.path.exists(cand):
                mask_path = cand
                corrected_used.append(k)

        rgb = Image.open(os.path.join(src, "rgb.jpg")).convert("RGB")
        full = load_original_mask(mask_path)
        if full.shape != (rgb.height, rgb.width):
            raise SystemExit(f"{name}: image and mask sizes differ")

        # resize: photo bilinear, mask nearest neighbour (no invented class values); keep the full mask
        small_rgb = rgb.resize(size, Image.BILINEAR)
        small_mask = np.asarray(Image.fromarray(full).resize(size, Image.NEAREST))

        small_rgb.save(os.path.join(args.out, "images", f"{name}.png"))
        save_mask(small_mask, os.path.join(args.out, "masks", f"{name}.png"))
        save_mask(full, os.path.join(args.out, "masks_full", f"{name}.png"))

        # training images only: accumulate colour sums and class pixel counts
        split = split_of[k]
        presence[split] += np.array([(small_mask == c).any() for c in range(8)])
        if split == "train":
            a = np.asarray(small_rgb, np.float64).reshape(-1, 3) / 255.0
            ch_sum += a.sum(0)
            ch_sq += (a * a).sum(0)
            n_px += len(a)
            train_counts += np.bincount(small_mask[small_mask != IGNORE].ravel(), minlength=8)[:8]
        if n % 200 == 0:
            print(f"{n}/{len(ids)}")

    # ---- normalisation statistics (training photos)
    mean = ch_sum / n_px
    std = np.sqrt(ch_sq / n_px - mean ** 2)
    # ---- median-frequency class weights: median frequency / class frequency, capped so the
    # largest weight is at most 10x the smallest, then scaled so the smallest weight is 1
    freq = train_counts / train_counts.sum()
    w = np.median(freq) / np.maximum(freq, 1e-12)
    w = np.minimum(w, MAX_WEIGHT_RATIO * w.min())
    w = w / w.min()

    # ---- meta.json: classes, sizes, normalisation, class weights, split counts, corrected-mask list
    meta = {
        "classes": CLASS_NAMES,
        "ignore_index": IGNORE,
        "size_wh": list(size),
        "full_size_wh": [rgb.width, rgb.height],
        "norm_mean": mean.round(5).tolist(),
        "norm_std": std.round(5).tolist(),
        "train_pixel_freq": dict(zip(CLASS_NAMES, freq.round(6).tolist())),
        "class_weights": dict(zip(CLASS_NAMES, w.round(4).tolist())),
        "max_weight_ratio": MAX_WEIGHT_RATIO,
        "split_counts": {s: int(sum(v == s for v in split_of.values())) for s in sorted(presence)},
        "images_containing_class_after_resize": {
            s: dict(zip(CLASS_NAMES, presence[s].tolist())) for s in sorted(presence)},
        "corrected_masks_used": corrected_used,
        "notes": "buffer images must not be used; score at full size using masks_full",
    }
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    shutil.copy(args.splits, os.path.join(args.out, "splits.csv"))

    print(json.dumps({k: meta[k] for k in ("norm_mean", "norm_std", "class_weights",
                                           "split_counts")}, indent=2))
    print("images containing each class after resizing:")
    for s, d in meta["images_containing_class_after_resize"].items():
        print(f"  {s:13s}", " ".join(f"{c[:8]}={v}" for c, v in d.items()))
    if args.corrected:
        print(f"corrected masks used for {len(corrected_used)} images")
    # ---- optional zip for uploading to Google Drive
    if args.zip:
        path = shutil.make_archive(args.out, "zip", root_dir=os.path.dirname(os.path.abspath(args.out)),
                                   base_dir=os.path.basename(os.path.abspath(args.out)))
        print("zip written:", path, f"({os.path.getsize(path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
