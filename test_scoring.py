# =============================================================================================
# test_scoring.py - final test scoring, run once (guarded against re-running)
#
# Scores FCN, SP-GNN (A3), SP-GNN-R (D1), SP-GNN-P (D2) and SP-MLP-R (D3), three seeds each, on
# both test sets (held-out park scene and typical), against corrected and original labels.
#   1. checks the two label folders really hold corrected / original labels
#   2. reloads each run's kept-epoch weights and checks it reproduces its logged validation score
#      BEFORE any test image is used
#   3. scores at full resolution (FCN class scores enlarged from 512x272; superpixel predictions
#      painted back to pixels), with three groupings: 8 classes, 5 classes, traversable / not
#   4. applies the 0.1% rule (classes under 0.1% of labelled pixels left out of mIoU) and also
#      reports mIoU over all classes
# Outputs: test_scores_per_run.csv, test_scores_summary.csv (mean and sd over seeds),
# test_confusions.npz (every confusion matrix), validation_check.csv, test_scoring_info.json
# =============================================================================================

import csv
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import modelA_gnn as ma
import ycor_data as yd

# ---- fixed settings
N_CLASSES, IGNORE = 8, 255
CLASSES = ["smooth_trail", "grass", "rough_trail", "puddle", "obstacle",
           "low_vegetation", "high_vegetation", "sky"]
# Class groupings: for each, the merged class names and which merged class each of the 8 classes
# joins (5-class: trail / traversable vegetation / non-traversable vegetation / sky /
# obstacle-hazard; binary: traversable / not traversable).
GROUPINGS = {
    "8class": (CLASSES, [0, 1, 2, 3, 4, 5, 6, 7]),
    "5class": (["trail", "traversable_vegetation", "non_traversable_vegetation", "sky", "obstacle_hazard"],
               [0, 1, 0, 4, 4, 1, 2, 3]),
    "binary": (["traversable", "not_traversable"],
               [0, 0, 0, 1, 1, 0, 1, 1]),
}
TEST_SETS = ("test_heldout", "test_typical")
MODEL_A_RUNS = ("A3", "D1", "D2", "D3")
SEEDS = (0, 1, 2)
# the 0.1% rule
MIN_SHARE = 0.001


# ---- scoring
# Collapses an 8x8 confusion matrix into a grouping's smaller matrix.
def merge(cm, mapping):
    k = max(mapping) + 1
    m = np.zeros((N_CLASSES, k), np.int64)
    m[np.arange(N_CLASSES), mapping] = 1
    return m.T @ cm @ m


# >>> IoU per class, mIoU with the 0.1% rule, mIoU over all classes, pixel accuracy, fw-IoU, and
# which classes the rule removed.
def score(cm, names):
    cm = cm.astype(np.float64)
    tp, gt, pr = np.diag(cm), cm.sum(1), cm.sum(0)
    union = gt + pr - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    share = gt / gt.sum()
    kept = share >= MIN_SHARE
    return {"mIoU": float(np.nanmean(np.where(kept, iou, np.nan))),
            "mIoU_all": float(np.nanmean(iou)),
            "pixel_acc": float(tp.sum() / cm.sum()),
            "fwIoU": float(np.nansum(share * np.nan_to_num(iou))),
            "excluded_by_rule": " ".join(n for n, k in zip(names, kept) if not k),
            **{f"IoU_{n}": float(v) for n, v in zip(names, iou)}}


# Confusion matrix of one full-size prediction against its label (void ignored).
def pixel_confusion(pred, lab):
    valid = lab != IGNORE
    idx = lab[valid].astype(np.int64) * N_CLASSES + pred[valid].astype(np.int64)
    return np.bincount(idx, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


# Full-size mask of one image from a prepared folder.
def full_mask(prepared, k):
    from PIL import Image
    return np.asarray(Image.open(os.path.join(prepared, "masks_full", f"iid{k:06d}.png")))


# ---- checks
# >>> Confirms prepared/ holds corrected masks and prepared_original/ does not, both have the same
# splits, and the test masks actually differ between them.
def check_label_folders(preps):
    used = {lab: len(json.load(open(os.path.join(root, "meta.json"))).get("corrected_masks_used", []))
            for lab, root in preps.items()}
    print("corrected masks used:", used)
    if used["corrected"] == 0 or used["original"] != 0:
        raise SystemExit("prepared/ should hold the corrected masks and prepared_original/ none")
    a = pd.read_csv(os.path.join(preps["corrected"], "splits.csv"))
    b = pd.read_csv(os.path.join(preps["original"], "splits.csv"))
    if not a.equals(b):
        raise SystemExit("the two prepared folders have different splits.csv")
    test_ids = a[a.split.isin(TEST_SETS)].image_id.tolist()
    differ = sum(not np.array_equal(full_mask(preps["corrected"], k), full_mask(preps["original"], k)) for k in test_ids)
    print(f"test masks that differ between corrected and original: {differ} of {len(test_ids)} (cleaning log: 144 of 166)")
    if differ == 0:
        raise SystemExit("corrected and original test masks are identical")


# Kept epoch of a run (rolling rule) and its logged validation mIoU.
def chosen_epoch(run_dir):
    hist = pd.read_csv(os.path.join(run_dir, "history.csv")).to_dict("records")
    i = ma.select_epoch(hist, "rolling")
    return i, float(hist[i]["val_mIoU"])


# ---- SP-GNN family
# Rebuilds the model of a run with its kept-epoch weights and training standardiser.
def load_gnn(run_dir, device):
    i, logged = chosen_epoch(run_dir)
    ck = torch.load(os.path.join(run_dir, "all_epochs.pt"), map_location="cpu", weights_only=False)
    cfg, state = ck["config"], ck["states"][i]
    model = ma.TextureGraph(state["inp.weight"].shape[1], cfg["hidden"], cfg["layers"], N_CLASSES,
                            cfg["dropout"], cfg["use_graph"], cfg.get("contrast", "none"))
    model.load_state_dict(state)
    return (model.to(device).eval(), np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32),
            cfg, i + 1, logged)


# Loaded graphs are cached so the same split is read only once per label version.
_graph_cache = {}


def graphs_for(feat_dir, prepared, split, groups):
    key = (feat_dir, prepared, split, tuple(groups))
    if key not in _graph_cache:
        _graph_cache[key] = ma.load_split(feat_dir, prepared, split, list(groups))[0]
    return _graph_cache[key]


# >>> Predicts every superpixel once per split, then scores the same predictions against each
# label version (validation: corrected labels only).
def modelA_confusions(run_dir, feat_dir, preps, splits, device):
    model, mean, std, cfg, epoch, logged = load_gnn(run_dir, device)
    out = {}
    for split in splits:
        labs = preps if split != "val" else {"corrected": preps["corrected"]}
        g0 = graphs_for(feat_dir, preps["corrected"], split, cfg["groups"])
        preds = ma.predict(model, g0, mean, std, device)
        for lab, root in labs.items():
            g = graphs_for(feat_dir, root, split, cfg["groups"])
            if [x["id"] for x in g] != [x["id"] for x in g0]:
                raise SystemExit("image order differs between label versions")
            out[(split, lab)] = ma.confusion_from_nodes(g, preds)
    return out, epoch, logged


# ---- FCN
# FCN-ResNet50 with the run's kept-epoch weights (best_rolling.pt).
def load_fcn(run_dir, device):
    from torchvision.models.segmentation import fcn_resnet50
    model = fcn_resnet50(weights=None, weights_backbone=None, num_classes=N_CLASSES, aux_loss=False)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_rolling.pt"), map_location="cpu"))
    return model.to(device).eval()


# >>> Runs the FCN on the 512x272 photos, enlarges the class scores to full size, takes the
# highest class per pixel and scores against each label version.
@torch.no_grad()
def fcn_confusions(run_dir, preps, splits, device, full_hw):
    model = load_fcn(run_dir, device)
    i, logged = chosen_epoch(run_dir)
    out = {}
    for split in splits:
        labs = preps if split != "val" else {"corrected": preps["corrected"]}
        cms = {lab: np.zeros((N_CLASSES, N_CLASSES), np.int64) for lab in labs}
        ds = yd.YCORDataset(preps["corrected"], split, norm="imagenet")
        for x, _, ids in DataLoader(ds, batch_size=8, shuffle=False, num_workers=2):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits = model(x.to(device))["out"]
            pred = F.interpolate(logits.float(), size=full_hw, mode="bilinear",
                                 align_corners=False).argmax(1).cpu().numpy()
            for b, k in enumerate(ids.tolist()):
                for lab, root in labs.items():
                    cms[lab] += pixel_confusion(pred[b], full_mask(root, k))
        for lab in labs:
            out[(split, lab)] = cms[lab]
    return out, i + 1, logged


# ---- main
# >>> The one-off scoring run.
def score_all(prepared, prepared_original, feat_dir, runs_dir, device, out_dir, fcn_prefix="fcn_final_seed"):
    # refuse to run if the test sets have already been scored
    per_run_path = os.path.join(out_dir, "test_scores_per_run.csv")
    if os.path.exists(per_run_path):
        raise SystemExit(f"{per_run_path} exists: the test sets have already been scored once")
    os.makedirs(out_dir, exist_ok=True)
    preps = {"corrected": prepared, "original": prepared_original}
    # label-folder checks; full image size from meta.json
    check_label_folders(preps)
    full_wh = json.load(open(os.path.join(prepared, "meta.json")))["full_size_wh"]
    full_hw = (full_wh[1], full_wh[0])

    # all 15 runs (5 models x 3 seeds); every run folder must exist
    runs = [("FCN", s, os.path.join(runs_dir, f"{fcn_prefix}{s}")) for s in SEEDS]
    runs += [(m, s, os.path.join(runs_dir, "modelA_experiments", f"{m}_seed{s}")) for m in MODEL_A_RUNS for s in SEEDS]
    for _, _, d in runs:
        if not os.path.isdir(d):
            raise SystemExit(f"missing run folder {d}")

    # ---- step 1: validation re-check for every run (stops here if any run fails)
    val_check = []
    for model, seed, d in runs:
        if model == "FCN":
            cms, ep, logged = fcn_confusions(d, preps, ["val"], device, full_hw)
            tol = 0.002
        else:
            cms, ep, logged = modelA_confusions(d, feat_dir, preps, ["val"], device)
            tol = 1e-4
        got = ma.scores(cms[("val", "corrected")])["mIoU"]
        ok = abs(got - logged) <= tol
        val_check.append({"model": model, "seed": seed, "epoch": ep, "logged_val": logged, "rescored_val": got, "ok": ok})
        print(f"validation check {model} seed {seed} (epoch {ep}): logged {logged:.4f}, re-scored {got:.4f}  {'OK' if ok else 'MISMATCH'}")
    pd.DataFrame(val_check).to_csv(os.path.join(out_dir, "validation_check.csv"), index=False)
    if not all(v["ok"] for v in val_check):
        raise SystemExit("validation re-check failed: test sets NOT scored")

    # ---- step 2: the test sets - each run x test set x label version x grouping
    rows, confusions = [], {}
    for model, seed, d in runs:
        if model == "FCN":
            cms, ep, _ = fcn_confusions(d, preps, TEST_SETS, device, full_hw)
        else:
            cms, ep, _ = modelA_confusions(d, feat_dir, preps, TEST_SETS, device)
        for (split, lab), cm in cms.items():
            confusions[f"{model}_seed{seed}_{split}_{lab}"] = cm
            for gname, (names, mapping) in GROUPINGS.items():
                rows.append({"model": model, "seed": seed, "epoch": ep, "test_set": split, "labels": lab,
                             "grouping": gname, **score(merge(cm, mapping), names)})
        print(f"scored {model} seed {seed}")

    # save per-run scores and every confusion matrix
    per_run = pd.DataFrame(rows)
    per_run.to_csv(per_run_path, index=False)
    np.savez_compressed(os.path.join(out_dir, "test_confusions.npz"), **confusions)
    # ---- summary over the three seeds (mean and sd), then the headline 8-class table
    keys = ["model", "test_set", "labels", "grouping"]
    num = [c for c in per_run.columns if c not in keys + ["seed", "epoch", "excluded_by_rule"]]
    g = per_run.groupby(keys, sort=False)
    summary = g[num].mean().add_suffix("_mean").join(g[num].std(ddof=0).add_suffix("_sd"))
    summary = summary.join(g["excluded_by_rule"].first()).reset_index()
    summary.to_csv(os.path.join(out_dir, "test_scores_summary.csv"), index=False)
    json.dump({"scored_at": time.strftime("%Y-%m-%d %H:%M"), "device": device, "min_share": MIN_SHARE,
               "groupings": {k: {"names": v[0], "mapping_from_8": v[1]} for k, v in GROUPINGS.items()},
               "runs": [r[2] for r in runs], "torch": torch.__version__},
              open(os.path.join(out_dir, "test_scoring_info.json"), "w"), indent=2)
    view = summary[summary.grouping == "8class"][["model", "test_set", "labels", "mIoU_mean", "mIoU_sd", "excluded_by_rule"]]
    print(view.round(4).to_string(index=False))
    return per_run, summary
