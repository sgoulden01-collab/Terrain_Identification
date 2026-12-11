# =============================================================================================
# ycor_data.py - PyTorch data loading for the FCN (Google Colab)
#
# Reads the prepared folder from prepare_data.py and serves (photo, mask, image id) samples:
#   - training-only augmentation: left-right flip, random 60-100% crop, +/-5 degree rotation,
#     +/-30% brightness / contrast / saturation (geometry applied to photo and mask together)
#   - normalisation with ImageNet statistics (used for the pretrained FCN) or the dataset's own
#   - class-weighted cross-entropy loss (median-frequency weights from meta.json, void ignored)
# Validation and test images are never augmented; buffer images are never loaded.
# =============================================================================================

import csv
import json
import os
import random

import numpy as np
from PIL import Image, ImageEnhance

# Void label value, and the split names that can be loaded (test_heldout = unseen park scene,
# test_typical = blocks from the other scenes).
IGNORE = 255
SPLITS = ("train", "val", "test_heldout", "test_typical")
# Channel statistics expected by ImageNet-pretrained networks.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Chooses the normalisation: 'imagenet' (pretrained FCN) or 'dataset' (training-set statistics).
def norm_stats(meta, norm="dataset"):
    if norm == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if norm == "dataset":
        return meta["norm_mean"], meta["norm_std"]
    raise ValueError("norm must be 'dataset' or 'imagenet'")


# ---- file reading: meta.json, split membership, photo / mask pairs, full-size masks
def read_meta(root):
    with open(os.path.join(root, "meta.json")) as fh:
        return json.load(fh)


def split_ids(root, split):
    wanted = ("test_heldout", "test_typical") if split == "test" else (split,)
    with open(os.path.join(root, "splits.csv")) as fh:
        return [int(r["image_id"]) for r in csv.DictReader(fh) if r["split"] in wanted]


# 512x272 photo and mask for one image id.
def load_pair(root, image_id):
    name = f"iid{image_id:06d}.png"
    img = Image.open(os.path.join(root, "images", name)).convert("RGB")
    mask = Image.open(os.path.join(root, "masks", name))
    mask = Image.fromarray(np.asarray(mask), mode="L")
    return img, mask


# Full-size mask, used for final scoring at full resolution.
def load_full_mask(root, image_id):
    return np.asarray(Image.open(os.path.join(root, "masks_full", f"iid{image_id:06d}.png")))


# ---- training augmentation (photo and mask transformed together)
def augment(img, mask, crop_scale=(0.6, 1.0), max_rotate=5.0, colour=0.3):
    w, h = img.size
    # random left-right flip
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

    # random crop of 60-100% of the frame, resized back (mask with nearest neighbour)
    s = random.uniform(*crop_scale)
    cw, ch = max(1, int(round(w * s))), max(1, int(round(h * s)))
    left, top = random.randint(0, w - cw), random.randint(0, h - ch)
    box = (left, top, left + cw, top + ch)
    img = img.resize((w, h), Image.BILINEAR, box=box)
    mask = mask.resize((w, h), Image.NEAREST, box=box)

    # small random rotation; areas rotated in from outside become void in the mask
    if max_rotate > 0:
        angle = random.uniform(-max_rotate, max_rotate)
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        mask = mask.rotate(angle, resample=Image.NEAREST, fillcolor=IGNORE)

    # photo-only colour jitter: brightness, contrast, saturation
    if colour > 0:
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            img = enhancer(img).enhance(random.uniform(1 - colour, 1 + colour))
    return img, mask


# Optional: sets a band of pixels along class boundaries to void (not used for the reported runs).
def boundary_band(mask, width):
    from scipy import ndimage as ndi
    m = mask.copy()
    edge = np.zeros(m.shape, bool)
    for a, b, sa, sb in ((m[:, :-1], m[:, 1:], np.s_[:, :-1], np.s_[:, 1:]),
                         (m[:-1, :], m[1:, :], np.s_[:-1, :], np.s_[1:, :])):
        diff = (a != b) & (a != IGNORE) & (b != IGNORE)
        edge[sa] |= diff
        edge[sb] |= diff
    if width > 1:
        edge = ndi.binary_dilation(edge, iterations=width - 1)
    m[edge] = IGNORE
    return m


# Normalised float photo (channels first) and integer mask.
def to_arrays(img, mask, mean, std):
    x = np.asarray(img, np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)), np.asarray(mask, np.int64)


# One complete sample: load -> (augment, training only) -> (boundary band) -> normalise.
def get_sample(root, image_id, meta, train=False, band=0, norm="dataset"):
    img, mask = load_pair(root, image_id)
    if train:
        img, mask = augment(img, mask)
    m = np.asarray(mask)
    if band > 0 and train:
        m = boundary_band(m, band)
    mean, std = norm_stats(meta, norm)
    return to_arrays(img, m, mean, std)


# ---- PyTorch wrappers
import torch
from torch.utils.data import DataLoader, Dataset


# Dataset for one split; augmentation on only for the training split.
class YCORDataset(Dataset):
    def __init__(self, root, split, train=None, band=0, norm="dataset"):
        self.root, self.split = root, split
        self.train = (split == "train") if train is None else train
        self.band = band
        self.norm = norm
        self.meta = read_meta(root)
        norm_stats(self.meta, norm)
        self.ids = split_ids(root, split)
        if not self.ids:
            raise ValueError(f"no images in split '{split}'")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        k = self.ids[i]
        x, y = get_sample(self.root, k, self.meta, self.train, self.band, self.norm)
        return torch.from_numpy(x), torch.from_numpy(y), k


# DataLoaders: shuffled, augmented training loader with a seeded order; fixed-order loaders for
# validation (and the test sets only if include_test=True).
def make_loaders(root, batch_size=8, num_workers=2, band=0, seed=0, norm="dataset",
                 include_test=True):
    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()
    loaders = {"train": DataLoader(YCORDataset(root, "train", band=band, norm=norm),
                                   batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                   drop_last=True, generator=g, pin_memory=pin)}
    evals = ("val", "test_heldout", "test_typical") if include_test else ("val",)
    for s in evals:
        loaders[s] = DataLoader(YCORDataset(root, s, norm=norm), batch_size=batch_size,
                                shuffle=False, num_workers=num_workers, pin_memory=pin)
    return loaders


# Class weights from meta.json as a tensor, in class order.
def class_weights(root, device="cpu"):
    meta = read_meta(root)
    return torch.tensor([meta["class_weights"][c] for c in meta["classes"]],
                        dtype=torch.float32, device=device)


# Cross-entropy that ignores void pixels, optionally class-weighted.
def make_loss(root, weighted=True, device="cpu"):
    w = class_weights(root, device) if weighted else None
    return torch.nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)


# ---- display helpers: class colours, coloured masks, and a photo-above-mask batch plot
CLASS_COLOURS = np.array([(178, 176, 153), (128, 255, 0), (156, 76, 30), (255, 0, 128),
                          (255, 0, 0), (0, 160, 0), (40, 80, 0), (1, 88, 255)], np.uint8)


def colourise(mask):
    out = np.full(mask.shape + (3,), 255, np.uint8)
    valid = mask != IGNORE
    out[valid] = CLASS_COLOURS[mask[valid]]
    return out


# Plots photos (normalisation undone) above their masks to confirm they stay aligned.
def show_batch(x, y, ids, root, n=4, norm="dataset"):
    import matplotlib.pyplot as plt
    mean, std = (np.array(v) for v in norm_stats(read_meta(root), norm))
    n = min(n, len(x))
    fig, ax = plt.subplots(2, n, figsize=(4 * n, 4.5))
    ax = np.atleast_2d(ax).reshape(2, n)
    for j in range(n):
        img = np.clip(np.asarray(x[j]).transpose(1, 2, 0) * std + mean, 0, 1)
        ax[0, j].imshow(img)
        ax[0, j].set_title(f"iid{int(ids[j]):06d}")
        ax[1, j].imshow(colourise(np.asarray(y[j])))
        for a in ax[:, j]:
            a.axis("off")
    plt.tight_layout()
    plt.show()
