"""Cached features. Layout: <features>/<image encoder>/<dataset>/{test, support_k<K>_seed<S>, val_k<K>_seed<S>}.pt and
<features>/text/<text encoder>/<dataset>.pt. Every .pt holds {"feats", "labels"} (text: {"feats", "scale"})."""
import os

import torch

from . import data
from .geometry import normalize


def path(root, encoder, dataset, part, shots=None, seed=None):
    name = part if shots is None else f"{part}_k{shots}_seed{seed}"
    return os.path.join(root, encoder, dataset, name + ".pt")


def save(file, **tensors):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    tmp = f"{file}.{os.getpid()}.tmp"
    torch.save(tensors, tmp)
    os.replace(tmp, file)


@torch.inference_mode()
def extract(model, items, root, views=0, seed=0, batch_size=256, workers=16, device="cuda"):
    """Encode (path, label) items: {"feats": [N, D], or [N, 1 + views, D] with the clean view first, "labels": [N]}, on the CPU."""
    images = data.Images(items, root, model.eval_transform, model.train_transform, views, seed)
    loader = torch.utils.data.DataLoader(images, batch_size=max(1, batch_size // (views + 1)), num_workers=workers)
    feats, labels = [], []
    for x, y in loader:
        shape = x.shape[:2] if views else x.shape[:1]
        feats.append(model((x.flatten(0, 1) if views else x).to(device)).view(*shape, -1).half().cpu())
        labels.append(y)
    return {"feats": torch.cat(feats), "labels": torch.cat(labels)}


def load(file, device="cpu"):
    if not os.path.exists(file):
        raise FileNotFoundError(f"{file} is missing; run scripts/extract_features.py first")
    d = torch.load(file, map_location=device, weights_only=True)
    return normalize(d["feats"]), d["labels"]


def class_text(root, encoder, dataset, names, device):
    """Class-name embeddings and logit scale, computed once and cached."""
    from .encoders import TEMPLATES, embed_classnames
    file = os.path.join(root, "text", encoder, f"{dataset}.pt")
    if not os.path.exists(file):
        feats, scale = embed_classnames(encoder, TEMPLATES[dataset], names, device)
        save(file, feats=feats.cpu(), scale=torch.tensor(scale))
    d = torch.load(file, map_location=device, weights_only=True)
    return d["feats"], d["scale"].item()
