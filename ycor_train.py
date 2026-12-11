# =============================================================================================
# ycor_train.py - metrics and training loop for the FCN
#
#   - confusion matrix, per-class IoU and mIoU (void never counted)
#   - SGD training with polynomial learning-rate decay and mixed precision on the GPU
#   - validation after every epoch, logged to history.csv (including seconds per epoch)
#   - two kept-epoch rules saved: best.pt (single best epoch) and best_rolling.pt (middle epoch of
#     the best three-epoch window - the rule used for the reported models)
#   - checkpoint every epoch so a Colab disconnect can resume; parameter counting and timing
# =============================================================================================

import csv
import json
import os
import time

import numpy as np
import torch

# 8 classes; void (255) is excluded from every metric
N_CLASSES = 8
IGNORE = 255


# Confusion matrix [true class, predicted class] for a batch, void pixels removed.
def confusion(pred, target, n=N_CLASSES):
    valid = target != IGNORE
    idx = target[valid].to(torch.int64) * n + pred[valid].to(torch.int64)
    return torch.bincount(idx, minlength=n * n).reshape(n, n).cpu().numpy()


# Metrics from a confusion matrix: per-class IoU, mIoU (mean over classes present or predicted),
# frequency-weighted IoU and pixel accuracy.
def scores(cm, class_names=None):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    gt, pr = cm.sum(1), cm.sum(0)
    union = gt + pr - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    freq = gt / gt.sum()
    out = {
        "mIoU": float(np.nanmean(iou)),
        "fwIoU": float(np.nansum(freq * np.nan_to_num(iou))),
        "pixel_acc": float(tp.sum() / cm.sum()),
        "IoU": iou.tolist(),
    }
    if class_names:
        out["IoU_by_class"] = dict(zip(class_names, iou.round(4).tolist()))
    return out


# Runs the model over a loader without gradients and returns its confusion matrix and mean loss.
@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None, forward=None):
    forward = forward or (lambda m, x: m(x))
    model.eval()
    cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    total_loss, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16,
                            enabled=device.startswith("cuda")):
            logits = forward(model, x)
            if loss_fn is not None:
                total_loss += loss_fn(logits.float(), y).item() * len(x)
                n += len(x)
        cm += confusion(logits.argmax(1), y)
    return cm, (total_loss / n if n else float("nan"))


# Full training run with per-epoch validation, logging, the two kept-epoch rules and resuming.
def train(model, loaders, loss_fn, device, out_dir, epochs=40, lr=0.01, momentum=0.9,
          weight_decay=1e-4, forward=None, class_names=None, config=None):
    forward = forward or (lambda m, x: m(x))
    os.makedirs(out_dir, exist_ok=True)
    model.to(device)
    # SGD over all trainable parameters; poly learning-rate decay per batch; gradient scaler for
    # mixed precision
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    total_steps = epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / total_steps) ** 0.9)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start, best, history = 0, -1.0, []
    best_roll, roll_epoch, confusions = -1.0, None, []
    recent = []
    # ---- resume from the last checkpoint if one exists
    last = os.path.join(out_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        best_roll, roll_epoch = ck.get("best_roll", -1.0), ck.get("roll_epoch")
        conf_path = os.path.join(out_dir, "val_confusions_per_epoch.npy")
        confusions = list(np.load(conf_path)) if os.path.exists(conf_path) else []
        print(f"resumed from epoch {start} (best val mIoU so far {best:.4f})")
    if config:
        with open(os.path.join(out_dir, "config.json"), "w") as fh:
            json.dump(config, fh, indent=2)

    # ---- training epoch
    for epoch in range(start, epochs):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = forward(model, x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(x)
            n += len(x)

        # ---- validation and the log row for this epoch (seconds include validation)
        cm, val_loss = evaluate(model, loaders["val"], device, loss_fn, forward)
        s = scores(cm, class_names)
        row = {"epoch": epoch + 1, "train_loss": run_loss / n, "val_loss": val_loss,
               "val_mIoU": s["mIoU"], "val_pixel_acc": s["pixel_acc"],
               "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
        row.update({f"IoU_{c}": v for c, v in zip(class_names or range(N_CLASSES), s["IoU"])})
        row["val_mIoU_roll3"] = float("nan")
        history.append(row)
        confusions.append(cm)
        np.save(os.path.join(out_dir, "val_confusions_per_epoch.npy"), np.stack(confusions))
        # ---- rule 1: keep the single best epoch
        if s["mIoU"] > best:
            best = s["mIoU"]
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            np.save(os.path.join(out_dir, "best_val_confusion.npy"), cm)
        # ---- rule 2 (reported): keep the middle epoch of the best three-epoch window
        recent.append((epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
        recent = recent[-3:]
        if len(recent) == 3 and len(history) >= 3:
            roll = float(np.mean([h["val_mIoU"] for h in history[-3:]]))
            row["val_mIoU_roll3"] = roll
            if roll > best_roll:
                best_roll, roll_epoch = roll, recent[1][0] + 1
                torch.save(recent[1][1], os.path.join(out_dir, "best_rolling.pt"))
        # ---- checkpoint and logs written every epoch
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "history": history,
                    "best_roll": best_roll, "roll_epoch": roll_epoch}, last)
        with open(os.path.join(out_dir, "rolling_choice.json"), "w") as fh:
            json.dump({"rule": "highest 3-epoch rolling mean of val mIoU", "best_roll3": best_roll,
                       "chosen_epoch": roll_epoch}, fh)
        with open(os.path.join(out_dir, "history.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        print(f"epoch {epoch + 1:3d}/{epochs}  train loss {row['train_loss']:.3f}  "
              f"val loss {val_loss:.3f}  val mIoU {s['mIoU']:.3f}  "
              f"({row['seconds']:.0f}s){'  *best*' if s['mIoU'] >= best else ''}")
    return history


# ---- size and speed helpers
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# Network-only time per image on a random input, after warm-up runs.
@torch.no_grad()
def time_inference(model, device, size_hw=(272, 512), runs=50, forward=None):
    forward = forward or (lambda m, x: m(x))
    model.eval().to(device)
    x = torch.randn(1, 3, *size_hw, device=device)
    for _ in range(10):
        forward(model, x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(runs):
        forward(model, x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return 1000 * (time.time() - t) / runs
