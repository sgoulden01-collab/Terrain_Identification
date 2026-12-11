# =============================================================================================
# make_splits.py - leakage-aware train / validation / test split (data preparation, run once)
#
# The YCOR photos are consecutive video frames, so neighbouring frames look almost identical.
# A random per-image split would put near-copies of test images into training. This script:
#   1. holds one whole scene (group "A", the park) out as the unseen-scene test set
#   2. cuts every other scene into blocks of consecutive, visually similar frames
#   3. merges blocks that contain near-identical images (they must share a split)
#   4. assigns whole blocks to validation and the typical test set by a seeded random draw,
#      re-drawing until each evaluation set has the right size, every class, and at least five
#      obstacle and five puddle images
#   5. marks a one-frame buffer next to evaluation blocks (excluded from everything)
#   6. checks leakage: for every evaluation image, the distance to its nearest training image
#      on a small thumbnail, counted against a strict and a lenient near-copy threshold
# Outputs: splits.csv (used by every later script), blocks.csv, leakage_pairs.csv/.png,
# split_report.txt
# =============================================================================================

import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageDraw

# ---- fixed settings of the split
# SEED: random draw; *_FRAC: target split sizes as a share of all images
# HELDOUT_GROUPS: scene kept entirely for the unseen-scene test; TRAIN_ONLY_GROUPS: scenes never
# used for evaluation; SIZE_TOLERANCE: allowed miss on the target sizes (images)
# MIN_RARE_IMAGES: minimum images containing each rare class per evaluation set
# BLOCK_*: when a new block starts (frame-number gap, or a jump in visual distance)
# MERGE_SIMILAR_DIST: thumbnail distance below which two images count as near-identical
# BUFFER_FRAMES: frames removed either side of an evaluation block; MAX_DRAWS: retry limit
SEED = 42
TOTAL_TEST_FRAC = 0.15
VAL_FRAC = 0.15
HELDOUT_GROUPS = ["A"]
TRAIN_ONLY_GROUPS = ["H", "M"]
SIZE_TOLERANCE = 10
MIN_RARE_IMAGES = 5
BLOCK_MAX_INDEX_GAP = 3
BLOCK_DIST_PERCENTILE = 80
MERGE_SIMILAR_DIST = 3.5
BUFFER_FRAMES = 1
MAX_DRAWS = 20000

# Class numbers as stored in the original palette label images (0 = void / unlabelled).
CLASSES = {1: "smooth_trail", 2: "grass", 3: "rough_trail", 4: "puddle",
           5: "obstacle", 6: "low_vegetation", 7: "high_vegetation", 8: "sky"}
VOID = 0
RARE = ["obstacle", "puddle"]


# Reads every image's group (scene) label, per-class pixel counts from its label image, and a
# tiny 32x17 thumbnail of the photo (used to measure how similar two frames look).
def load(data_dir, groups_csv):
    groups = {int(r["image_id"]): r["group"] for r in csv.DictReader(open(groups_csv))}
    ids = sorted(int(d[3:]) for d in os.listdir(data_dir) if d.startswith("iid"))
    missing = [k for k in ids if k not in groups]
    if missing:
        raise SystemExit(f"{len(missing)} images have no group, e.g. {missing[:5]}")
    counts, thumbs = [], []
    for k in ids:
        folder = os.path.join(data_dir, f"iid{k:06d}")
        lab = Image.open(os.path.join(folder, "labels.png"))
        if lab.mode != "P":
            raise SystemExit(f"labels for {k} are not palette-mode")
        counts.append(np.bincount(np.asarray(lab).ravel(), minlength=256)[:9])
        rgb = Image.open(os.path.join(folder, "rgb.jpg")).convert("RGB")
        thumbs.append(np.asarray(rgb.resize((32, 17), Image.BILINEAR), np.float32).ravel() / 255)
    return np.array(ids), np.array([groups[k] for k in ids]), np.array(counts), np.array(thumbs)


# Splits the frame sequence into blocks: a new block starts when the scene changes, the frame
# number jumps by more than BLOCK_MAX_INDEX_GAP, or the thumbnail distance to the previous frame
# is unusually large (above the BLOCK_DIST_PERCENTILE of neighbouring-frame distances).
def make_blocks(ids, grp, thumbs):
    dist = np.r_[np.inf, np.linalg.norm(np.diff(thumbs, axis=0), axis=1)]
    same = grp[1:] == grp[:-1]
    threshold = np.percentile(dist[1:][same], BLOCK_DIST_PERCENTILE)
    block = np.zeros(len(ids), int)
    for i in range(1, len(ids)):
        cut = (grp[i] != grp[i - 1] or ids[i] - ids[i - 1] > BLOCK_MAX_INDEX_GAP
               or dist[i] > threshold)
        block[i] = block[i - 1] + cut
    return block, threshold, dist


# Joins blocks that share any pair of near-identical images (thumbnail distance below
# MERGE_SIMILAR_DIST), using union-find, so look-alike frames can never end up in different splits.
# The merged groups ("units") are what gets assigned to a split.
def merge_similar(block, thumbs):
    if MERGE_SIMILAR_DIST is None:
        return block.copy()
    t = thumbs.astype(np.float64)
    sq = (t * t).sum(1)
    close = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * t @ t.T, 0)) < MERGE_SIMILAR_DIST
    parent = {b: b for b in np.unique(block)}

    # union-find root lookup with path compression
    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for i, j in zip(*np.nonzero(np.triu(close, 1))):
        a, b = find(block[i]), find(block[j])
        if a != b:
            parent[b] = a
    return np.array([find(b) for b in block])


# Number of images in the selected set that contain each class at least once.
def class_presence(counts, mask):
    return {name: int((counts[mask, idx] > 0).sum()) for idx, name in CLASSES.items()}


# One random draw: the held-out scene goes to test_heldout; units from the evaluation scenes are
# shuffled and given to test_typical / val until each scene's share of the targets is filled;
# everything else stays train.
def draw_split(rng, ids, grp, unit, pool_groups, test_target, val_target):
    split = np.full(len(ids), "train", dtype=object)
    split[np.isin(grp, HELDOUT_GROUPS)] = "test_heldout"
    pool = np.isin(grp, pool_groups)
    eligible, major = [], {}
    for u in np.unique(unit):
        m = unit == u
        if pool[m].all():
            vals, cnt = np.unique(grp[m], return_counts=True)
            major[u] = vals[cnt.argmax()]
            eligible.append(u)
    n_pool = sum((unit == u).sum() for u in eligible)
    for g in pool_groups:
        units = np.array([u for u in eligible if major[u] == g])
        n_g = sum((unit == u).sum() for u in units)
        need = {"test_typical": round(test_target * n_g / n_pool),
                "val": round(val_target * n_g / n_pool)}
        rng.shuffle(units)
        for b in units:
            members = unit == b
            size = members.sum()
            for target in ("test_typical", "val"):
                if need[target] > 0 and size <= need[target] + 3:
                    split[members] = target
                    need[target] -= size
                    break
    return split


# Marks training frames directly next to a val / test_typical frame (same scene) as "buffer",
# so no training image is a direct neighbour of an evaluation image.
def add_buffers(split, grp):
    out = split.copy()
    for i in range(len(split)):
        if split[i] in ("test_typical", "val"):
            for step in range(1, BUFFER_FRAMES + 1):
                for j in (i - step, i + step):
                    if 0 <= j < len(split) and split[j] == "train" and grp[j] == grp[i]:
                        out[j] = "buffer"
    return out


# Acceptance test for a draw: both evaluation sets within SIZE_TOLERANCE of their target size,
# every class present, and at least MIN_RARE_IMAGES images with obstacle and with puddle.
def accept(split, counts, test_target, val_target):
    for name, target in (("test_typical", test_target), ("val", val_target)):
        m = split == name
        if abs(m.sum() - target) > SIZE_TOLERANCE:
            return False
        pres = class_presence(counts, m)
        if any(v == 0 for v in pres.values()):
            return False
        if any(pres[c] < MIN_RARE_IMAGES for c in RARE):
            return False
    return True


# Leakage check: for each evaluation image, its nearest training image by thumbnail distance.
# Lenient threshold = median distance between neighbouring frames in a block; strict = 25th
# percentile. Images under a threshold are counted as possible near-copies.
def leakage(ids, split, thumbs, dist, block):
    within = np.r_[False, block[1:] == block[:-1]]
    lenient, strict = np.median(dist[within]), np.percentile(dist[within], 25)
    train = np.where(split == "train")[0]
    rows = []
    for i in np.where(np.isin(split, ["test_heldout", "test_typical", "val"]))[0]:
        d = np.linalg.norm(thumbs[train] - thumbs[i], axis=1)
        j = train[d.argmin()]
        rows.append((ids[i], split[i], ids[j], float(d.min()),
                     bool(d.min() <= lenient), bool(d.min() <= strict)))
    return rows, (lenient, strict)


# Contact sheet of the closest evaluation-training pairs, for checking by eye.
def save_pair_sheet(rows, data_dir, path, n=24):
    worst = sorted(rows, key=lambda r: r[3])[:n]
    tw, th = 256, 136
    sheet = Image.new("RGB", (4 * tw, ((len(worst) + 1) // 2) * th), "black")
    draw = ImageDraw.Draw(sheet)
    for j, (a, s, b, d, *_) in enumerate(worst):
        x, y = (j % 2) * 2 * tw, (j // 2) * th
        for off, k in ((0, a), (tw, b)):
            im = Image.open(os.path.join(data_dir, f"iid{k:06d}", "rgb.jpg")).convert("RGB")
            sheet.paste(im.resize((tw, th)), (x + off, y))
        draw.rectangle([x, y, x + 2 * tw - 1, y + 14], fill="black")
        draw.text((x + 3, y + 1), f"{s} {a}  <->  train {b}   d={d:.2f}", fill="yellow")
    sheet.save(path)


# Pipeline: load -> blocks -> merge near-identical blocks -> draw until accepted -> buffers ->
# leakage check -> write the CSV files and a text report.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", default="splits_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- build blocks and merged units
    ids, grp, counts, thumbs = load(args.data, args.groups)
    n = len(ids)
    block, threshold, dist = make_blocks(ids, grp, thumbs)
    unit = merge_similar(block, thumbs)

    # ---- target sizes: the typical test set makes up the rest of the 15% test share after the
    # held-out scene; scenes eligible for evaluation exclude held-out and train-only scenes
    n_heldout = int(np.isin(grp, HELDOUT_GROUPS).sum())
    test_target = round(TOTAL_TEST_FRAC * n) - n_heldout
    val_target = round(VAL_FRAC * n)
    pool_groups = [g for g in sorted(set(grp)) if g not in HELDOUT_GROUPS + TRAIN_ONLY_GROUPS]

    # ---- seeded re-drawing until a split passes accept()
    rng = np.random.default_rng(SEED)
    for draw in range(1, MAX_DRAWS + 1):
        split = draw_split(rng, ids, grp, unit, pool_groups, test_target, val_target)
        if accept(split, counts, test_target, val_target):
            break
    else:
        raise SystemExit("No valid split found; relax the constraints.")
    # ---- one-frame buffers, then the leakage check on the final split
    split = add_buffers(split, grp)
    rows, near_dup = leakage(ids, split, thumbs, dist, block)

    # ---- outputs: per-image split (with class pixel counts), per-block summary, leakage pairs
    with open(os.path.join(args.out, "splits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "group", "block_id", "unit_id", "split"] + list(CLASSES.values()))
        for i in range(n):
            w.writerow([ids[i], grp[i], block[i], unit[i], split[i]]
                       + [int(counts[i, c]) for c in CLASSES])
    with open(os.path.join(args.out, "blocks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block_id", "unit_id", "group", "first_id", "last_id", "n_images", "split"])
        for b in np.unique(block):
            m = np.where(block == b)[0]
            w.writerow([b, unit[m[0]], grp[m[0]], ids[m[0]], ids[m[-1]], len(m),
                        "/".join(sorted(set(split[m])))])
    with open(os.path.join(args.out, "leakage_pairs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "split", "nearest_train_id", "distance",
                    "flag_lenient", "flag_strict"])
        w.writerows(rows)
    save_pair_sheet(rows, args.data, os.path.join(args.out, "leakage_pairs.png"))

    # ---- human-readable report: settings, split sizes, class presence, leakage counts
    lines = [
        "SETTINGS",
        f"  seed={SEED}  held-out groups={HELDOUT_GROUPS}  train-only groups={TRAIN_ONLY_GROUPS}",
        f"  targets: test total {TOTAL_TEST_FRAC:.0%}, val {VAL_FRAC:.0%}, tolerance +/-{SIZE_TOLERANCE}",
        f"  blocks: index gap >{BLOCK_MAX_INDEX_GAP} or visual distance > {threshold:.2f} "
        f"({BLOCK_DIST_PERCENTILE}th pct) ends a block; {len(np.unique(block))} blocks",
        f"  blocks sharing images closer than {MERGE_SIMILAR_DIST} merged into "
        f"{len(np.unique(unit))} units (largest {np.bincount(np.unique(unit, return_inverse=True)[1]).max()} images)",
        f"  min images with {RARE} per split: {MIN_RARE_IMAGES};  buffer: {BUFFER_FRAMES} frame(s)",
        f"  accepted on draw {draw}",
        "",
        "SPLIT SIZES",
    ]
    for s in ["train", "val", "test_heldout", "test_typical", "buffer"]:
        m = split == s
        lines.append(f"  {s:13s} {m.sum():5d}  ({m.sum() / n:.1%})  groups: "
                     + ", ".join(f"{g}:{(m & (grp == g)).sum()}" for g in sorted(set(grp[m]))))
    lines += ["", "IMAGES CONTAINING EACH CLASS"]
    lines.append("  " + " " * 13 + "".join(f"{c[:10]:>12s}" for c in CLASSES.values()))
    for s in ["train", "val", "test_heldout", "test_typical"]:
        pres = class_presence(counts, split == s)
        lines.append(f"  {s:13s}" + "".join(f"{pres[c]:>12d}" for c in CLASSES.values()))
    lenient, strict = near_dup
    lines += ["", "LEAKAGE CHECK (nearest training image, 32x17 thumbnail distance)",
              f"  lenient threshold {lenient:.2f} (median neighbouring-frame distance), "
              f"strict threshold {strict:.2f} (25th percentile)"]
    for s in ["test_heldout", "test_typical", "val"]:
        sub = [r for r in rows if r[1] == s]
        lines.append(f"  {s:13s} lenient {sum(r[4] for r in sub):3d}/{len(sub)}   "
                     f"strict {sum(r[5] for r in sub):3d}/{len(sub)}")
    report = "\n".join(lines)
    open(os.path.join(args.out, "split_report.txt"), "w").write(report)
    print(report)


if __name__ == "__main__":
    main()
