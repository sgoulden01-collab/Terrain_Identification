# =============================================================================================
# figure_predictions.py - example-predictions figure
#
# For each test set, picks the image whose SP-GNN mIoU (mean over its 3 seeds) is closest to that
# set's median, so the example is typical rather than hand-picked. Draws, per image: photo,
# corrected labels, and the predictions of the FCN, SP-GNN and SP-GNN-R (seed 0), each titled with
# its mIoU on that image. The panels are re-laid out in MATLAB by fig_examples.m.
# Outputs: fig4_example_predictions.png / .pdf and fig4_image_choice.csv
# =============================================================================================

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import test_scoring as ts
import ycor_data as yd

# Report names of the runs and test sets, and legend labels.
NAMES = {"FCN": "FCN", "A3": "SP-GNN", "D1": "SP-GNN-R"}
SET_NAMES = {"test_heldout": "Held-out (unseen park)", "test_typical": "Typical"}
CLASS_LABELS = ["smooth trail", "grass", "rough trail", "puddle", "obstacle",
                "low vegetation", "high vegetation", "sky"]


# mIoU of a single image (classes present or predicted).
def image_miou(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nanmean(np.where(union > 0, tp / union, np.nan)))


# Pixel-level confusion of one image from its superpixel predictions.
def node_confusion(g, p):
    return g["counts"].T @ np.eye(ts.N_CLASSES, dtype=np.int64)[p]


# Superpixel predictions of one SP-GNN-family run for a whole test set.
def sp_predictions(run_dir, feat_dir, prepared, split, device):
    model, mean, std, cfg, _, _ = ts.load_gnn(run_dir, device)
    graphs = ts.graphs_for(feat_dir, prepared, split, cfg["groups"])
    return graphs, ts.ma.predict(model, graphs, mean, std, device)


# >>> Image choice: per-image SP-GNN mIoU averaged over seeds; the image nearest the median wins.
def choose_images(feat_dir, prepared, runs_dir, device):
    rows, chosen = [], {}
    for split in ts.TEST_SETS:
        per_seed = []
        for seed in ts.SEEDS:
            d = os.path.join(runs_dir, "modelA_experiments", f"A3_seed{seed}")
            graphs, preds = sp_predictions(d, feat_dir, prepared, split, device)
            per_seed.append({g["id"]: image_miou(node_confusion(g, p)) for g, p in zip(graphs, preds)})
        ids = sorted(per_seed[0])
        score = {k: float(np.mean([s[k] for s in per_seed])) for k in ids}
        med = float(np.median(list(score.values())))
        pick = min(ids, key=lambda k: (abs(score[k] - med), k))
        chosen[split] = pick
        rows += [{"test_set": split, "image_id": k, "sp_gnn_mIoU_mean_3_seeds": score[k],
                  "median": med, "chosen": k == pick} for k in ids]
        print(f"{split}: median SP-GNN image mIoU {med:.3f}; chosen iid{pick:06d} ({score[pick]:.3f})")
    return chosen, pd.DataFrame(rows)


# >>> Full-size FCN prediction for one image (same method as test scoring).
@torch.no_grad()
def fcn_map(run_dir, prepared, k, device, full_hw):
    model = ts.load_fcn(run_dir, device)
    meta = yd.read_meta(prepared)
    x, _ = yd.get_sample(prepared, k, meta, train=False, norm="imagenet")
    x = torch.from_numpy(x)[None].to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        logits = model(x)["out"]
    return F.interpolate(logits.float(), size=full_hw, mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy()


# >>> Full-size SP-GNN-family prediction for one image: superpixel classes painted onto pixels.
def sp_map(run_dir, feat_dir, prepared, split, k, device):
    graphs, preds = sp_predictions(run_dir, feat_dir, prepared, split, device)
    i = [g["id"] for g in graphs].index(k)
    seg = np.load(os.path.join(feat_dir, f"iid{k:06d}.npz"))["seg"].astype(np.int64)
    return preds[i][seg]


# >>> Builds the figure: one row per test set, five panels per row, shared class legend.
def make_figure(prepared, feat_dir, runs_dir, device, out_dir, fcn_prefix="fcn_final_seed"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    os.makedirs(out_dir, exist_ok=True)
    # choose the images and save the choice table
    chosen, table = choose_images(feat_dir, prepared, runs_dir, device)
    table.to_csv(os.path.join(out_dir, "fig4_image_choice.csv"), index=False)
    full_wh = yd.read_meta(prepared)["full_size_wh"]
    full_hw = (full_wh[1], full_wh[0])

    cols = ["Photo", "Labels (corrected)", NAMES["FCN"], NAMES["A3"], NAMES["D1"]]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(17, 2.15 * len(chosen) + 1.1))
    axes = np.atleast_2d(axes)
    # one row per test set: photo, labels and the three models' predictions
    for r, (split, k) in enumerate(chosen.items()):
        photo = np.asarray(Image.open(os.path.join(prepared, "images", f"iid{k:06d}.png")).convert("RGB"))
        lab = ts.full_mask(prepared, k)
        preds = {"FCN": fcn_map(os.path.join(runs_dir, f"{fcn_prefix}0"), prepared, k, device, full_hw),
                 "A3": sp_map(os.path.join(runs_dir, "modelA_experiments", "A3_seed0"), feat_dir, prepared, split, k, device),
                 "D1": sp_map(os.path.join(runs_dir, "modelA_experiments", "D1_seed0"), feat_dir, prepared, split, k, device)}
        panels = [(photo, cols[0]), (yd.colourise(lab), cols[1])]
        for m, p in preds.items():
            panels.append((yd.colourise(p), f"{NAMES[m]}  (mIoU {image_miou(ts.pixel_confusion(p, lab)):.2f})"))
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title, fontsize=12)
        axes[r, 0].set_ylabel(f"{SET_NAMES[split]}\niid{k:06d}", fontsize=12)
    # class-colour legend, then save as PNG and PDF
    handles = [Patch(facecolor=np.array(c) / 255, edgecolor="black", label=n)
               for c, n in zip(yd.CLASS_COLOURS, CLASS_LABELS)]
    handles.append(Patch(facecolor="white", edgecolor="black", label="void (not scored)"))
    fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"fig4_example_predictions.{ext}"), dpi=300)
    plt.close(fig)
    print("saved", os.path.join(out_dir, "fig4_example_predictions.png"))
    return chosen
