# =============================================================================================
# modelA_gnn.py - SP-GNN ("Model A") step 2: the graph network, training and experiment logging
#
# Each image is a graph (nodes = superpixels, edges = touching superpixels) from
# modelA_features.py. The network classifies every node; each pixel takes its superpixel's class.
#   network : linear (features -> 64), then three message-passing layers (own state + mean of
#             neighbours, with residual, LayerNorm, ReLU, dropout 0.2), then linear (64 -> 8);
#             27,336 parameters with the SP-GNN's 25 input features
#   SP-MLP  : the same network with the neighbour term switched off (no graph)
#   loss    : cross-entropy per superpixel x class weight x superpixel size (labelled pixels)
#   training: AdamW with cosine learning-rate decay for 150 epochs, left-right flip augmentation
#             (column-position feature mirrored), features standardised on training statistics
#   kept epoch: middle epoch of the best three-epoch window of validation mIoU
# Run ids -> report names: E0 = SP-GNN-W, A1 = SP-MLP, A3 = SP-GNN, D1 = SP-GNN-R, D3 = SP-MLP-R
# (D2 = SP-GNN-P, not reported). Also contains a random-forest comparison (not reported).
# =============================================================================================

import csv
import json
import os
import random
import time

import numpy as np
from PIL import Image

N_CLASSES, IGNORE = 8, 255


# ---- data handling (numpy)
# Column indices of the chosen feature groups.
def feature_columns(feat_meta, groups):
    cols = []
    for g in groups:
        a, b = feat_meta["feature_groups"][g]
        cols.extend(range(a, b))
    return cols


# Pixels of each true class inside each superpixel; lets node predictions be scored at pixel
# level without painting them back onto the image.
def node_class_counts(seg, mask, n):
    cls = np.where(mask == IGNORE, N_CLASSES, mask).astype(np.int64)
    c = np.bincount(seg.ravel().astype(np.int64) * (N_CLASSES + 1) + cls.ravel(),
                    minlength=n * (N_CLASSES + 1)).reshape(n, N_CLASSES + 1)
    return c[:, :N_CLASSES]


# >>> Loads all graphs of one split: selected features, majority labels, superpixel sizes, edges
# and (for scoring) the true-class pixel counts from the full-size masks.
def load_split(feat_dir, prepared, split, groups, with_counts=True):
    feat_meta = json.load(open(os.path.join(feat_dir, "feature_meta.json")))
    cols = feature_columns(feat_meta, groups)
    names = [feat_meta["feature_names"][c] for c in cols]
    flip_col = names.index("pos_col") if "pos_col" in names else None
    wanted = ("test_heldout", "test_typical") if split == "test" else (split,)
    rows = csv.DictReader(open(os.path.join(prepared, "splits.csv")))
    ids = [int(r["image_id"]) for r in rows if r["split"] in wanted]
    graphs = []
    for k in ids:
        path = os.path.join(feat_dir, f"iid{k:06d}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        g = {"id": k, "x": d["x"][:, cols].astype(np.float32), "y": d["y"].astype(np.int64),
             "w": d["labelled"].astype(np.float32), "edges": d["edges"].astype(np.int64),
             "flip_col": flip_col}
        if with_counts:
            mask = np.asarray(Image.open(os.path.join(prepared, "masks_full", f"iid{k:06d}.png")))
            g["counts"] = node_class_counts(d["seg"], mask, len(g["y"]))
        graphs.append(g)
    return graphs, names


# Feature mean and spread over the training superpixels.
def standardiser(graphs):
    x = np.concatenate([g["x"] for g in graphs])
    return x.mean(0), x.std(0) + 1e-6


# >>> Pixel-level confusion matrix from per-superpixel predictions (full-resolution scoring).
def confusion_from_nodes(graphs, preds):
    cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    for g, p in zip(graphs, preds):
        cm += g["counts"].T @ np.eye(N_CLASSES, dtype=np.int64)[p]
    return cm


# Per-class IoU, mIoU, frequency-weighted IoU and pixel accuracy.
def scores(cm, class_names=None):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    freq = cm.sum(1) / cm.sum()
    out = {"mIoU": float(np.nanmean(iou)), "fwIoU": float(np.nansum(freq * np.nan_to_num(iou))),
           "pixel_acc": float(tp.sum() / cm.sum()), "IoU": iou.tolist()}
    if class_names:
        out["IoU_by_class"] = dict(zip(class_names, np.round(iou, 4).tolist()))
    return out


# ---- random forest on the same superpixel features (comparison only, not reported)
def fit_forest(train, mean, std, class_weights, n_estimators=300, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    x = np.concatenate([(g["x"] - mean) / std for g in train])
    y = np.concatenate([g["y"] for g in train])
    w = np.concatenate([g["w"] for g in train])
    keep = y != IGNORE
    sw = w[keep] / w[keep].mean() * np.asarray(class_weights)[y[keep]]
    rf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5, n_jobs=-1,
                                random_state=seed)
    rf.fit(x[keep], y[keep], sample_weight=sw)
    return rf


def predict_forest(rf, graphs, mean, std):
    return [rf.predict((g["x"] - mean) / std).astype(np.int64) for g in graphs]


# ---- PyTorch model
import torch
import torch.nn as nn
import torch.nn.functional as F


# >>> Joins several image graphs into one batch graph (node numbers shifted so images stay
# separate), standardises features, makes every edge two-way, and applies the flip augmentation.
def collate(graphs, mean, std, device, flip=False):
    xs, ys, ws, src, dst, sizes, off = [], [], [], [], [], [], 0
    for g in graphs:
        x = g["x"].copy()
        # flip augmentation: mirror the column-position feature
        if flip and g["flip_col"] is not None and random.random() < 0.5:
            x[:, g["flip_col"]] = 1.0 - x[:, g["flip_col"]]
        xs.append((x - mean) / std)
        ys.append(g["y"])
        ws.append(g["w"])
        e = g["edges"]
        src.append(np.concatenate([e[0], e[1]]) + off)
        dst.append(np.concatenate([e[1], e[0]]) + off)
        sizes.append(len(x))
        off += len(x)
    t = lambda a, dt: torch.from_numpy(np.concatenate(a)).to(device=device, dtype=dt)
    return (t(xs, torch.float32), t(ys, torch.long), t(ws, torch.float32),
            t(src, torch.long), t(dst, torch.long), sizes)


# >>> One message-passing layer: own state + mean of the neighbours' states. 'absdiff' and 'max'
# add an extra contrast message (development experiment E2).
class MessagePassing(nn.Module):
    def __init__(self, dim, contrast="none"):
        super().__init__()
        self.contrast = contrast
        self.self_lin = nn.Linear(dim, dim)
        self.nei_lin = nn.Linear(dim, dim, bias=False)
        if contrast in ("absdiff", "max"):
            self.extra_lin = nn.Linear(dim, dim, bias=False)
        elif contrast != "none":
            raise ValueError("contrast must be 'none', 'absdiff' or 'max'")

    # neighbour mean = sum of neighbour states / number of neighbours
    def forward(self, h, src, dst, deg_inv, use_graph):
        out = self.self_lin(h)
        if use_graph:
            agg = torch.zeros_like(h).index_add_(0, dst, h[src]) * deg_inv[:, None]
            out = out + self.nei_lin(agg)
            if self.contrast == "absdiff":
                out = out + self.extra_lin((h - agg).abs())
            elif self.contrast == "max":
                mx = torch.zeros_like(h).index_reduce_(0, dst, h[src], "amax", include_self=False)
                out = out + self.extra_lin(mx)
        return out


# >>> The SP-GNN: input layer -> three residual message-passing layers -> 8 class scores per node.
# use_graph=False gives the SP-MLP (each superpixel classified on its own).
class TextureGraph(nn.Module):
    def __init__(self, n_in, hidden=64, layers=3, n_classes=N_CLASSES, dropout=0.2, use_graph=True,
                 contrast="none"):
        super().__init__()
        self.use_graph = use_graph
        self.inp = nn.Linear(n_in, hidden)
        self.mp = nn.ModuleList([MessagePassing(hidden, contrast) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_classes)

    # node degrees are computed once; each layer adds dropout(ReLU(LayerNorm(message))) to the state
    def forward(self, x, src, dst):
        h = F.relu(self.inp(x))
        deg = torch.zeros(len(x), device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
        deg_inv = 1.0 / deg.clamp(min=1)
        for mp, norm in zip(self.mp, self.norm):
            h = h + self.drop(F.relu(norm(mp(h, src, dst, deg_inv, self.use_graph))))
        return self.out(h)


# >>> Loss: cross-entropy per superpixel x class weight x size term ('linear' = labelled pixels,
# the reported setting; 'sqrt' and 'none' were development experiment E1).
def node_loss(logits, y, w, class_w, size_weight="linear"):
    keep = y != IGNORE
    ce = F.cross_entropy(logits[keep], y[keep], reduction="none")
    if size_weight == "linear":
        s = w[keep]
    elif size_weight == "sqrt":
        s = w[keep].sqrt()
    elif size_weight == "none":
        s = torch.ones_like(w[keep])
    else:
        raise ValueError("size_weight must be 'linear', 'sqrt' or 'none'")
    weight = class_w[y[keep]] * s / s.mean()
    return (ce * weight).sum() / weight.sum()


# Predicted class of every superpixel, returned per image.
@torch.no_grad()
def predict(model, graphs, mean, std, device, batch=32):
    model.eval()
    preds = []
    for i in range(0, len(graphs), batch):
        chunk = graphs[i:i + batch]
        x, _, _, src, dst, sizes = collate(chunk, mean, std, device)
        p = model(x, src, dst).argmax(1).cpu().numpy()
        preds.extend(np.split(p, np.cumsum(sizes)[:-1]))
    return preds


# >>> Trains one model for one seed: shuffled batches with flip augmentation, AdamW, cosine
# decay; validation every epoch; saves history.csv, every epoch's validation confusion matrix and
# every epoch's weights (so the kept epoch can be picked afterwards).
def train_model(train, val, mean, std, class_w, device, out_dir, use_graph=True, hidden=64,
                layers=3, dropout=0.2, epochs=150, lr=2e-3, weight_decay=1e-4, batch=16,
                seed=0, class_names=None, config=None, size_weight="linear", contrast="none"):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    model = TextureGraph(train[0]["x"].shape[1], hidden, layers, N_CLASSES, dropout, use_graph,
                         contrast).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cw = torch.as_tensor(class_w, dtype=torch.float32, device=device)
    history, confusions, states = [], [], []
    # ---- one training epoch
    for epoch in range(epochs):
        model.train()
        t0, order, tot, n = time.time(), list(range(len(train))), 0.0, 0
        random.shuffle(order)
        for i in range(0, len(order), batch):
            x, y, w, src, dst, _ = collate([train[j] for j in order[i:i + batch]], mean, std, device, flip=True)
            loss = node_loss(model(x, src, dst), y, w, cw, size_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); n += 1
        sched.step()
        # ---- full-resolution validation and the log row for this epoch
        cm = confusion_from_nodes(val, predict(model, val, mean, std, device))
        s = scores(cm, class_names)
        row = {"epoch": epoch + 1, "train_loss": tot / n, "val_mIoU": s["mIoU"],
               "val_pixel_acc": s["pixel_acc"], "seconds": time.time() - t0}
        row.update({f"IoU_{c}": v for c, v in zip(class_names or range(N_CLASSES), s["IoU"])})
        history.append(row)
        confusions.append(cm)
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:3d}/{epochs}  train loss {row['train_loss']:.3f}  "
                  f"val mIoU {s['mIoU']:.3f}  ({row['seconds']:.1f}s)")
    # ---- save the log, the confusion matrices and all epochs' weights
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        wr.writeheader(); wr.writerows(history)
    np.save(os.path.join(out_dir, "val_confusions_per_epoch.npy"), np.stack(confusions))
    torch.save({"states": states, "mean": mean, "std": std, "config": config}, os.path.join(out_dir, "all_epochs.pt"))
    if config:
        json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    return model, history


# >>> Kept-epoch rules: 'best' (single highest), 'rolling' (middle of the best three-epoch window,
# the reported rule) or 'last'.
def select_epoch(history, rule="best", window=3):
    m = np.array([h["val_mIoU"] for h in history])
    if rule == "last":
        return len(m) - 1
    if rule == "rolling":
        r = np.convolve(m, np.ones(window) / window, mode="valid")
        return int(np.argmax(r)) + window // 2
    return int(np.argmax(m))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ---- experiment tracking
# Reference configuration E0 (SP-GNN-W); every experiment is this plus one change.
REFERENCE = dict(groups=["colour", "position", "wavelet"], use_graph=True, hidden=64, layers=3,
                 dropout=0.2, epochs=150, lr=2e-3, batch=16, size_weight="linear", contrast="none")


# >>> Trains the reference + one change with three seeds (finished seeds are reused), scores each
# seed's kept epoch, and adds mean and spread to the experiment log CSV.
def run_experiment(exp_id, description, data_loader, class_w, device, runs_dir, class_names,
                   seeds=(0, 1, 2), log_name="modelA_experiment_log.csv", **changes):
    cfg = {**REFERENCE, **changes}
    per_seed = []
    for seed in seeds:
        out = os.path.join(runs_dir, "modelA_experiments", f"{exp_id}_seed{seed}")
        hist_path = os.path.join(out, "history.csv")
        if os.path.exists(hist_path):
            print(f"{exp_id} seed {seed}: already done")
            hist = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(hist_path))]
        else:
            print(f"{exp_id} seed {seed}: training")
            tr, va, mean, std = data_loader(cfg["groups"])
            _, hist = train_model(tr, va, mean, std, class_w, device, out,
                                  use_graph=cfg["use_graph"], hidden=cfg["hidden"], layers=cfg["layers"],
                                  dropout=cfg["dropout"], epochs=cfg["epochs"], lr=cfg["lr"],
                                  batch=cfg["batch"], seed=seed, class_names=class_names,
                                  config={**cfg, "seed": seed, "exp_id": exp_id},
                                  size_weight=cfg["size_weight"], contrast=cfg["contrast"])
        # kept-epoch validation score and the mean of the last 10 epochs, per seed
        conf = np.load(os.path.join(out, "val_confusions_per_epoch.npy"))
        i = select_epoch(hist, "rolling")
        s = scores(conf[i], class_names)
        last10 = float(np.mean([h["val_mIoU"] for h in hist[-10:]]))
        per_seed.append({"rolling": s["mIoU"], "last10": last10, "epoch": i + 1, "IoU": s["IoU"]})
    # mean and spread over seeds
    roll = np.array([p["rolling"] for p in per_seed])
    last = np.array([p["last10"] for p in per_seed])
    ious = np.nanmean(np.array([p["IoU"] for p in per_seed], dtype=float), axis=0)
    row = {"exp_id": exp_id, "description": description,
           "changes": json.dumps(changes), "seeds": len(seeds),
           "mIoU_rolling_mean": round(float(roll.mean()), 4), "mIoU_rolling_sd": round(float(roll.std()), 4),
           "mIoU_last10_mean": round(float(last.mean()), 4), "mIoU_last10_sd": round(float(last.std()), 4),
           "chosen_epochs": " ".join(str(p["epoch"]) for p in per_seed),
           **{f"IoU_{c}": round(float(v), 4) for c, v in zip(class_names, ious)},
           "logged_at": time.strftime("%Y-%m-%d %H:%M")}
    # write / replace this experiment's row in the log
    log_path = os.path.join(runs_dir, log_name)
    rows = list(csv.DictReader(open(log_path))) if os.path.exists(log_path) else []
    rows = [r for r in rows if r["exp_id"] != exp_id] + [row]
    with open(log_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row.keys()))
        wr.writeheader(); wr.writerows(rows)
    print(f"{exp_id}: rolling mIoU {row['mIoU_rolling_mean']:.3f} +/- {row['mIoU_rolling_sd']:.3f}  "
          f"(last-10 {row['mIoU_last10_mean']:.3f} +/- {row['mIoU_last10_sd']:.3f})")
    return row


# >>> Keep / drop rule fixed in advance: keep a change only if its mean beats the reference by
# more than the larger of the two seed spreads.
def compare(log_path, exp_id, reference_id):
    rows = {r["exp_id"]: r for r in csv.DictReader(open(log_path))}
    a, b = rows[exp_id], rows[reference_id]
    diff = float(a["mIoU_rolling_mean"]) - float(b["mIoU_rolling_mean"])
    margin = max(float(a["mIoU_rolling_sd"]), float(b["mIoU_rolling_sd"]))
    verdict = "KEEP" if diff > margin else "DROP"
    print(f"{exp_id} vs {reference_id}: {diff:+.3f} mIoU (margin {margin:.3f}) -> {verdict}")
    return verdict
