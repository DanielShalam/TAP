"""One few-shot task: the cached features of a (dataset, K, seed) split with its aligned class names."""
from dataclasses import dataclass

import torch

from . import data, features
from .geometry import class_means, normalize, procrustes
from .method import align_names


@dataclass
class Task:
    dataset: str
    shots: int
    seed: int
    views: torch.Tensor       # [N, V, D] augmented support views (training of the map)
    x: torch.Tensor           # [N, D] clean support features
    y: torch.Tensor           # [N]
    text: torch.Tensor        # [C, D_text] class-name embeddings
    scale: float              # logit scale of the text encoder
    names: torch.Tensor       # [C, D] aligned class names
    means: torch.Tensor       # [C, D] class support means
    val: tuple                # (features, labels) of the validation split, or None if it was not extracted
    tests: dict               # test set -> (features, labels, class subset or None)

    def evaluate(self, scorer):
        """Top-1 accuracy (%) on every test set; for ImageNet also the mean over the four shifts, "OOD"."""
        out = {}
        with torch.inference_mode():
            for name, (x, y, subset) in self.tests.items():
                correct = 0
                for bx, by in zip(x.split(8192), y.split(8192)):
                    s = scorer(bx)
                    correct += ((s if subset is None else s[:, subset]).argmax(1) == by).sum().item()
                out[name] = 100 * correct / len(y)
        if all(s in out for s in data.SHIFTS):
            out["OOD"] = sum(out[s] for s in data.SHIFTS) / len(data.SHIFTS)
        return out


def wrong_names(num_classes):
    """Control: a fixed permutation that gives every class the name of another one, the same for all seeds."""
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(num_classes, generator=g)
    while (perm == torch.arange(num_classes)).any():
        perm = torch.randperm(num_classes, generator=g)
    return perm


def load_task(root, dataset, shots, seed, image_encoder="dinov3-b", text_encoder="clip-b", device="cuda", shuffle_names=False,
              random_alignment=False, tests=None):
    """`tests`: a dict reused across the splits of one dataset, so that its test features are read once."""
    file = lambda *a: features.path(root, image_encoder, *a)
    feats, y = features.load(file(dataset, "support", shots, seed), device)
    names = data.classnames(dataset)
    text, scale = features.class_text(root, text_encoder, dataset, names, device)
    if shuffle_names:
        text = text[wrong_names(len(names)).to(device)]
    x = feats[:, 0]
    means = class_means(x, y, len(names))
    if random_alignment:                           # control: a fixed random semi-orthogonal map instead of Procrustes
        g = torch.Generator().manual_seed(0)
        noise = lambda d: torch.randn(4 * max(text.shape[1], x.shape[1]), d, generator=g)
        aligned = normalize(text @ procrustes(noise(text.shape[1]), noise(x.shape[1])).to(device))
    else:
        aligned = align_names(text, means)
    try:
        val = features.load(file(dataset, "val", shots, seed), device)
    except FileNotFoundError:
        val = None
    tests = {} if tests is None else tests
    if not tests:
        tests[dataset] = (*features.load(file(dataset, "test"), device), None)
        for shift in data.SHIFTS if dataset == "ImageNet" else []:
            try:
                tests[shift] = (*features.load(file(shift, "test"), device), data.class_subset(shift))
            except FileNotFoundError:
                print(f"note: no features for {shift}, skipped")
    return Task(dataset, shots, seed, feats[:, 1:], x, y, text, scale, aligned, means, val, tests)
