"""
prepare_data.py - Stage 1 preprocessing for the YCOR terrain-segmentation coursework.
Runs once on a laptop; the output folder (or zip) is uploaded to Google Drive for Colab.

Steps
  6. Renumber classes: original palette indices 1-8 -> 0-7, void (0, white) -> IGNORE (255).
     All 8 classes are kept; nothing is merged.
  7. Resize to WIDTH x HEIGHT (default 512 x 272, half size):
       photos  -> bilinear, saved as PNG (no second round of JPEG loss)
       masks   -> nearest-neighbour, saved as palette PNG (values 0-7 and 255)
     Full-size renumbered masks are also saved, because scoring is done at full size.
  8. Normalisation values: per-channel mean and standard deviation of the TRAINING photos only
     (computed on the resized photos, i.e. what the models will see).
  9. Class weights from TRAINING pixel counts (resized masks, void ignored):
     median-frequency balancing, w_c = median(freq) / freq_c, capped at MAX_WEIGHT_RATIO x the
     smallest weight, so the rare and noisy puddle class cannot dominate the loss.

Splits come from splits.csv (make_splits.py). Images marked "buffer" are kept in the output
but flagged, and must not be used for training, validation or testing.

Optional: --corrected points to a folder of cleaned test masks (iidXXXXXX.png, original palette).
When given, those masks replace the originals for the matching images. Re-run after cleaning.

Usage
  python prepare_data.py --data yamaha_v0 --splits splits.csv --out prepared --zip
  python prepare_data.py --data yamaha_v0 --splits splits.csv --corrected labels_corrected --out prepared --zip
Requires numpy and Pillow.
"""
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
IGNORE = 255
MAX_WEIGHT_RATIO = 10.0

# original palette index -> new index (0 = void in the original palette)
REMAP = np.full(256, IGNORE, np.uint8)
for i in range(8):
    REMAP[i + 1] = i


def palette():
    p = [255, 255, 255] * 256                     # unused entries and IGNORE shown white
    for i, c in enumerate(CLASS_COLOURS):
        p[3 * i:3 * i + 3] = c
    return p


def save_mask(arr, path):
    im = Image.fromarray(arr, mode="P")
    im.putpalette(palette())
    im.save(path)


def load_original_mask(path):
    im = Image.open(path)
    if im.mode != "P":
        raise SystemExit(f"{path}: expected a palette-mode PNG, got {im.mode}")
    raw = np.asarray(im)
    bad = np.setdiff1d(np.unique(raw), np.arange(9))
    if bad.size:
        raise SystemExit(f"{path}: unexpected palette indices {bad.tolist()}")
    return REMAP[raw]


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

    split_of = {int(r["image_id"]): r["split"] for r in csv.DictReader(open(args.splits))}
    ids = sorted(int(d[3:]) for d in os.listdir(args.data) if d.startswith("iid"))
    missing = [k for k in ids if k not in split_of]
    if missing:
        raise SystemExit(f"{len(missing)} images missing from splits.csv, e.g. {missing[:5]}")

    for sub in ("images", "masks", "masks_full"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    size = (args.width, args.height)
    ch_sum = np.zeros(3)
    ch_sq = np.zeros(3)
    n_px = 0
    train_counts = np.zeros(8, np.int64)
    presence = {s: np.zeros(8, int) for s in set(split_of.values())}
    corrected_used = []

    for n, k in enumerate(ids, 1):
        name = f"iid{k:06d}"
        src = os.path.join(args.data, name)
        mask_path = os.path.join(src, "labels.png")
        if args.corrected:
            cand = os.path.join(args.corrected, f"{name}.png")
            if os.path.exists(cand):
                mask_path = cand
                corrected_used.append(k)

        rgb = Image.open(os.path.join(src, "rgb.jpg")).convert("RGB")
        full = load_original_mask(mask_path)
        if full.shape != (rgb.height, rgb.width):
            raise SystemExit(f"{name}: image and mask sizes differ")

        small_rgb = rgb.resize(size, Image.BILINEAR)
        small_mask = np.asarray(Image.fromarray(full).resize(size, Image.NEAREST))

        small_rgb.save(os.path.join(args.out, "images", f"{name}.png"))
        save_mask(small_mask, os.path.join(args.out, "masks", f"{name}.png"))
        save_mask(full, os.path.join(args.out, "masks_full", f"{name}.png"))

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

    mean = ch_sum / n_px
    std = np.sqrt(ch_sq / n_px - mean ** 2)
    freq = train_counts / train_counts.sum()
    w = np.median(freq) / np.maximum(freq, 1e-12)
    w = np.minimum(w, MAX_WEIGHT_RATIO * w.min())
    w = w / w.min()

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
    if args.zip:
        path = shutil.make_archive(args.out, "zip", root_dir=os.path.dirname(os.path.abspath(args.out)),
                                   base_dir=os.path.basename(os.path.abspath(args.out)))
        print("zip written:", path, f"({os.path.getsize(path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
