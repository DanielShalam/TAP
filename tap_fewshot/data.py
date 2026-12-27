"""Datasets as lists of (relative path, label). Few-shot, validation and test lists are in splits/*.json.gz."""
import gzip
import json
import os
from functools import lru_cache

import torch
from PIL import Image

SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")
COOP = ["Caltech101", "DescribableTextures", "EuroSAT", "FGVCAircraft", "Food101", "OxfordFlowers", "OxfordPets",
        "StanfordCars", "SUN397", "UCF101"]
DATASETS = ["ImageNet"] + COOP
SHIFTS = ["ImageNetV2", "ImageNetSketch", "ImageNetA", "ImageNetR"]
SHOTS, SEEDS = [1, 2, 4, 8, 16], [42, 1, 2]

SHIFT_DIRS = {"ImageNetV2": "imagenetv2/imagenetv2-matched-frequency-format-val", "ImageNetSketch": "imagenet-sketch/images",
              "ImageNetA": "imagenet-adversarial/imagenet-a", "ImageNetR": "imagenet-rendition/imagenet-r"}


@lru_cache(maxsize=None)
def split(dataset):
    if not os.path.isdir(SPLITS):
        raise FileNotFoundError("the paper's splits are not part of the installed package; clone the repository and use pip install -e .")
    with gzip.open(os.path.join(SPLITS, f"{dataset}.json.gz"), "rt") as f:
        return json.load(f)


def classnames(dataset):
    return split(dataset)["classnames"]


def class_subset(shift):
    """ImageNet class indices covered by a shift, in the order of its labels; None if it covers all 1000."""
    s = split("ImageNet")
    return [s["wnids"].index(w) for w in s["shift_wnids"][shift]] if shift in s["shift_wnids"] else None


def support(dataset, shots, seed):
    return split(dataset)["fewshot"][f"k{shots}_seed{seed}"]["train"]


def validation(dataset, shots, seed):
    """min(K, 4) images per class, disjoint from the support."""
    return split(dataset)["fewshot"][f"k{shots}_seed{seed}"]["val"]


def test(dataset, root):
    if dataset in COOP:
        return split(dataset)["test"]
    s = split("ImageNet")
    base = SHIFT_DIRS.get(dataset, "imagenet/val")
    folders = [str(i) for i in range(1000)] if dataset == "ImageNetV2" else s["shift_wnids"].get(dataset, s["wnids"])
    return [[f"{base}/{d}/{f}", y] for y, d in enumerate(folders) for f in sorted(os.listdir(os.path.join(root, base, d)))
            if not f.startswith(".")]


IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def image_files(folder):
    """Paths of all images under `folder`, relative to it, sorted."""
    return sorted(os.path.relpath(os.path.join(d, f), folder) for d, _, files in os.walk(folder) for f in files
                  if f.lower().endswith(IMAGE_TYPES) and not f.startswith("."))


def class_folders(root):
    """Your own data, one folder of images per class: (class names, [(path, label)])."""
    folders = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("."))
    items = [(os.path.join(d, f), y) for y, d in enumerate(folders) for f in image_files(os.path.join(root, d))]
    empty = set(range(len(folders))) - {y for _, y in items}
    if len(folders) < 2 or empty:
        raise ValueError(f"{root} must hold at least two class folders, each with images"
                         + "".join(f"; no images in {folders[y]}" for y in sorted(empty)))
    return folders, items


class Images(torch.utils.data.Dataset):
    """Images under `root`, or PIL images in place of the paths. With `views` > 0 each item is the stack [clean view, augmented view 1, ..., augmented view V]."""

    def __init__(self, items, root, eval_transform, train_transform=None, views=0, seed=0):
        self.items, self.root, self.views, self.seed = items, root, views, seed
        self.eval_transform, self.train_transform = eval_transform, train_transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = (path if isinstance(path, Image.Image) else Image.open(os.path.join(self.root, path))).convert("RGB")
        if not self.views:
            return self.eval_transform(image), label
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed * 1_000_003 + i)               # the views do not depend on the number of workers
            stack = [self.eval_transform(image)] + [self.train_transform(image) for _ in range(self.views)]
        return torch.stack(stack), label
