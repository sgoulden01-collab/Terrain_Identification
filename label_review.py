# =============================================================================================
# label_review.py - label-quality review (data preparation)
#
# Measures how well each label image's class boundaries follow real edges in the photo:
#   - strong edges = top 15% of image-gradient strength (after light smoothing)
#   - a label boundary pixel is "aligned" if it lies within 3 px of a strong edge
#   - the aligned share is compared with the chance rate (share of all labelled pixels that lie
#     within 3 px of a strong edge); alignment lift = aligned / chance
# Low-lift images are the likeliest to have badly drawn labels. For each image it also writes a
# 2x2 review panel: photo, label overlay, boundaries coloured by edge support, raw mask.
# Used for the boundary check in the report and to find the worst images for correction.
# Outputs: label_review_metrics.csv, review_sheet.csv (sorted worst first), panels/*.jpg
# =============================================================================================

import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

# Original palette index -> (class name, display colour); 0 = void.
CLASSES = {1: ("smooth trail", (178, 176, 153)), 2: ("grass", (128, 255, 0)),
           3: ("rough trail", (156, 76, 30)), 4: ("puddle", (255, 0, 128)),
           5: ("obstacle", (255, 0, 0)), 6: ("low vegetation", (0, 160, 0)),
           7: ("high vegetation", (40, 80, 0)), 8: ("sky", (1, 88, 255))}
VOID = 0
# EDGE_SIGMA: Gaussian smoothing before the gradient; EDGE_PERCENTILE: strong-edge cut-off
# (85th percentile = top 15%); EDGE_TOL: distance (px) counted as "on" an edge
# ALPHA: label overlay opacity; PANEL_SCALE: size of each review panel relative to the photo
EDGE_SIGMA = 1.5
EDGE_PERCENTILE = 85
EDGE_TOL = 3
ALPHA = 0.45
PANEL_SCALE = 0.5


# First available TrueType font for the panel text (falls back to PIL's default).
def font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf",
                 "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


# Boundary pixels of the label image: pixels whose right or lower neighbour has a different
# (non-void) class.
def label_boundaries(lab):
    b = np.zeros(lab.shape, bool)
    for a, c, sl_a, sl_c in ((lab[:, :-1], lab[:, 1:], np.s_[:, :-1], np.s_[:, 1:]),
                             (lab[:-1, :], lab[1:, :], np.s_[:-1, :], np.s_[1:, :])):
        diff = (a != c) & (a != VOID) & (c != VOID)
        b[sl_a] |= diff
        b[sl_c] |= diff
    return b


# Edge-alignment measurement for one image:
# grey image -> Gaussian smoothing -> Sobel gradient magnitude -> strong-edge map ->
# distance from every pixel to the nearest strong edge -> share of label-boundary pixels within
# EDGE_TOL (aligned) versus the same share over all labelled pixels (chance).
def analyse(rgb, lab):
    grey = rgb.astype(np.float32).mean(2)
    smooth = ndi.gaussian_filter(grey, EDGE_SIGMA)
    grad = np.hypot(ndi.sobel(smooth, 1), ndi.sobel(smooth, 0))
    labelled = lab != VOID
    strong = grad >= np.percentile(grad[labelled], EDGE_PERCENTILE)
    dist = ndi.distance_transform_edt(~strong)
    bnd = label_boundaries(lab)
    near = dist <= EDGE_TOL
    n_b = int(bnd.sum())
    aligned = float(near[bnd].mean()) if n_b else float("nan")
    chance = float(near[labelled].mean())
    return {
        "boundary_px": n_b,
        "aligned_frac": aligned,
        "chance_frac": chance,
        "alignment_lift": aligned / chance if n_b and chance else float("nan"),
        "median_edge_dist": float(np.median(dist[bnd])) if n_b else float("nan"),
    }, bnd, near


# Label image -> RGB picture in the class colours (void left white).
def colourise(lab):
    out = np.full(lab.shape + (3,), 255, np.uint8)
    for idx, (_, col) in CLASSES.items():
        out[lab == idx] = col
    return out


# 2x2 review panel: photo | photo with translucent label overlay
#                   boundaries (green = on a strong edge, magenta = not) | plain label colours
# plus a header line with the scores and a legend of the classes present.
def make_panel(rgb, lab, bnd, near, header):
    blend = rgb.astype(np.float32).copy()
    m = lab != VOID
    blend[m] = (1 - ALPHA) * blend[m] + ALPHA * colourise(lab)[m]
    contour = rgb.copy()
    thick = ndi.binary_dilation(bnd, iterations=1)
    near_thick = ndi.binary_dilation(bnd & near, iterations=1)
    contour[thick] = (255, 0, 255)
    contour[near_thick] = (0, 255, 0)
    panels = [rgb, blend.astype(np.uint8), contour, colourise(lab)]
    h, w = lab.shape
    pw, ph = int(w * PANEL_SCALE), int(h * PANEL_SCALE)
    head = 26
    sheet = Image.new("RGB", (2 * pw, 2 * ph + head), "black")
    for k, p in enumerate(panels):
        sheet.paste(Image.fromarray(p).resize((pw, ph), Image.NEAREST if k == 3 else Image.BILINEAR),
                    ((k % 2) * pw, head + (k // 2) * ph))
    d = ImageDraw.Draw(sheet)
    d.text((6, 4), header, fill="yellow", font=font(15))
    f = font(12)
    y = head + ph + 6
    for idx, (name, col) in CLASSES.items():
        if (lab == idx).any():
            d.rectangle([pw + 6, y, pw + 20, y + 12], fill=col, outline="black")
            d.text((pw + 24, y - 1), name, fill="black", font=f)
            y += 16
    return sheet


# Loops over every image (optionally only --ids), scores it, saves its panel, then writes the
# per-image metrics and a review sheet ordered from lowest to highest alignment lift.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="yamaha_v0 folder")
    ap.add_argument("--out", default="label_review")
    ap.add_argument("--splits", help="splits.csv from make_splits.py (adds group/split)")
    ap.add_argument("--ids", type=int, nargs="*", help="only these image ids")
    ap.add_argument("--no-panels", action="store_true", help="scores only, no images")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "panels"), exist_ok=True)
    meta = {}
    if args.splits:
        meta = {int(r["image_id"]): (r["group"], r["split"]) for r in csv.DictReader(open(args.splits))}
    ids = sorted(int(d[3:]) for d in os.listdir(args.data) if d.startswith("iid"))
    if args.ids:
        ids = [k for k in ids if k in set(args.ids)]

    rows = []
    # ---- per image: load photo and palette label, score, record class shares, save panel
    for n, k in enumerate(ids, 1):
        folder = os.path.join(args.data, f"iid{k:06d}")
        rgb = np.asarray(Image.open(os.path.join(folder, "rgb.jpg")).convert("RGB"))
        lab_im = Image.open(os.path.join(folder, "labels.png"))
        if lab_im.mode != "P":
            raise SystemExit(f"{k}: labels are not palette-mode")
        lab = np.asarray(lab_im)
        scores, bnd, near = analyse(rgb, lab)
        group, split = meta.get(k, ("", ""))
        total = (lab != VOID).sum()
        shares = {name: float((lab == idx).sum() / total) for idx, (name, _) in CLASSES.items()}
        rows.append({"image_id": k, "group": group, "split": split, **scores, **shares})
        if not args.no_panels:
            header = (f"iid{k:06d}  group {group or '-'}  split {split or '-'}   "
                      f"aligned {scores['aligned_frac']:.0%}  chance {scores['chance_frac']:.0%}  "
                      f"lift {scores['alignment_lift']:.2f}  median dist {scores['median_edge_dist']:.1f}px")
            make_panel(rgb, lab, bnd, near, header).save(
                os.path.join(args.out, "panels", f"iid{k:06d}.jpg"), quality=88)
        if n % 100 == 0:
            print(f"{n}/{len(ids)}")

    # ---- all scores per image
    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "label_review_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---- review sheet for manual grading, worst-aligned images first
    order = sorted(rows, key=lambda r: (np.nan_to_num(r["alignment_lift"], nan=9e9)))
    class_cols = [name for name, _ in CLASSES.values()]
    with open(os.path.join(args.out, "review_sheet.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "group", "split", "alignment_lift"] + class_cols
                   + ["boundary_quality (good/fair/poor)", "notes"])
        for r in order:
            w.writerow([r["image_id"], r["group"], r["split"], f"{r['alignment_lift']:.2f}"]
                       + ["" if r[c] > 0 else "n/a" for c in class_cols] + ["", ""])

    # ---- dataset-level summary of alignment lift
    lifts = np.array([r["alignment_lift"] for r in rows], float)
    print(f"done: {len(rows)} images; alignment lift median {np.nanmedian(lifts):.2f}, "
          f"10th pct {np.nanpercentile(lifts, 10):.2f}, 90th pct {np.nanpercentile(lifts, 90):.2f}")


if __name__ == "__main__":
    main()
