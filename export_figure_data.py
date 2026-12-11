# =============================================================================================
# export_figure_data.py - data for the MATLAB figures
#
#   - validation mIoU per epoch for FCN, SP-GNN and SP-GNN-R, all seeds (epoch_curves.csv,
#     used by fig_epoch_curves.m)
#   - total training time per run (training_time.csv)
#   - label-correction panels for test images 293 and 765: photo, original label, corrected label
#     and changed pixels (used by fig_label_correction.m)
# Only reads the runs and prepared folders.
# =============================================================================================

import csv
import glob
import os

import numpy as np
from PIL import Image

# Run folder of each reported model ({s} = seed), and the two label-correction example images.
RUNS = {"FCN": "fcn_final_seed{s}", "SP-GNN": "modelA_experiments/A3_seed{s}",
        "SP-GNN-R": "modelA_experiments/D1_seed{s}"}
SEEDS = (0, 1, 2)
IMAGES = (293, 765)
IGNORE = 255
CLASS_COLOURS = np.array([(178, 176, 153), (128, 255, 0), (156, 76, 30), (255, 0, 128),
                          (255, 0, 0), (0, 160, 0), (40, 80, 0), (1, 88, 255)], np.uint8)


# Label image -> class colours (void white).
def colourise(mask):
    out = np.full(mask.shape + (3,), 255, np.uint8)
    ok = mask != IGNORE
    out[ok] = CLASS_COLOURS[mask[ok]]
    return out


# >>> Collects every run's per-epoch validation mIoU and its summed training time.
def export_curves(runs_dir, out_dir):
    curves, times = [], []
    for model, pattern in RUNS.items():
        for s in SEEDS:
            path = os.path.join(runs_dir, pattern.format(s=s), "history.csv")
            if not os.path.exists(path):
                raise FileNotFoundError(f"missing {path} - check the run folder name before continuing")
            rows = list(csv.DictReader(open(path)))
            for r in rows:
                curves.append({"model": model, "seed": s, "epoch": int(r["epoch"]), "val_mIoU": float(r["val_mIoU"])})
            secs = [float(r["seconds"]) for r in rows if r.get("seconds") not in (None, "")]
            times.append({"model": model, "seed": s, "epochs": len(rows), "seconds": round(sum(secs), 1)})
    for name, data in (("epoch_curves.csv", curves), ("training_time.csv", times)):
        with open(os.path.join(out_dir, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader(); w.writerows(data)
    print(f"epoch_curves.csv: {len(curves)} rows; training_time.csv:")
    for t in times:
        print(f"  {t['model']:9s} seed {t['seed']}: {t['epochs']} epochs, {t['seconds'] / 60:.1f} min")


# >>> Saves the four label-correction panels for each chosen image.
def export_label_images(prepared, prepared_original, rgb_dir, out_dir):
    for k in IMAGES:
        name = f"iid{k:06d}"
        hits = [h for h in glob.glob(os.path.join(rgb_dir, "**", name, "rgb.jpg"), recursive=True)
                if "__MACOSX" not in h]
        if not hits:
            raise FileNotFoundError(f"no {name}/rgb.jpg under {rgb_dir}")
        photo = Image.open(hits[0]).convert("RGB")
        new = np.asarray(Image.open(os.path.join(prepared, "masks_full", f"{name}.png")))
        old = np.asarray(Image.open(os.path.join(prepared_original, "masks_full", f"{name}.png")))
        if photo.size != (new.shape[1], new.shape[0]):
            photo = photo.resize((new.shape[1], new.shape[0]), Image.BILINEAR)
        changed = np.full(new.shape + (3,), 235, np.uint8)
        changed[new != old] = (30, 30, 30)
        photo.save(os.path.join(out_dir, f"labelfix_{k}_photo.png"))
        Image.fromarray(colourise(old)).save(os.path.join(out_dir, f"labelfix_{k}_original.png"))
        Image.fromarray(colourise(new)).save(os.path.join(out_dir, f"labelfix_{k}_corrected.png"))
        Image.fromarray(changed).save(os.path.join(out_dir, f"labelfix_{k}_changed.png"))
        print(f"{name}: changed share {np.mean(new != old):.3f} (all pixels, incl. void changes)")


# Runs both exports into one output folder.
def export_all(prepared, prepared_original, rgb_dir, runs_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    export_curves(runs_dir, out_dir)
    export_label_images(prepared, prepared_original, rgb_dir, out_dir)
    print("done ->", out_dir)
