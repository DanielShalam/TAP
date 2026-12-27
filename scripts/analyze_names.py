#!/usr/bin/env python3
"""Do the class names and the images agree on which classes are close? Mutual 10-NN agreement between the class-name embeddings
of each text encoder and the visual class means of the ImageNet test images and of the 16- and 1-shot supports.

python scripts/analyze_names.py --text-encoders clip-b siglip2-b
"""
import argparse
import json
import os

import torch

from tap_fewshot import class_means, data, features
from tap_fewshot.encoders import IMAGE_ENCODERS, TEXT_ENCODERS
from tap_fewshot.task import wrong_names


def agreement(a, b, k=10):
    """Share of the k nearest classes (cosine, rows are unit vectors) that two embeddings of the classes have in common."""
    def neighbours(z):
        s = z.double() @ z.double().T
        nearest = s.fill_diagonal_(-torch.inf).topk(k, dim=1).indices
        return torch.zeros_like(s, dtype=torch.bool).scatter_(1, nearest, True)
    return (neighbours(a) & neighbours(b)).sum().item() / (k * len(a))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features")
    p.add_argument("--dataset", default="ImageNet", choices=data.DATASETS)
    p.add_argument("--image-encoder", default="dinov3-b", choices=list(IMAGE_ENCODERS))
    p.add_argument("--text-encoders", nargs="+", default=["mini-gte", "qwen3-0.6b", "qwen3-4b", "qwen3-8b", "clip-b", "siglip2-b"],
                   choices=list(TEXT_ENCODERS))
    p.add_argument("--seeds", nargs="+", type=int, default=data.SEEDS)
    p.add_argument("--out", default="results/neighbours.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    names = data.classnames(args.dataset)

    def means(part, *split):
        x, y = features.load(features.path(args.features, args.image_encoder, args.dataset, part, *split), args.device)
        return class_means(x[:, 0] if part == "support" else x, y, len(names))
    test, support = means("test"), {k: [means("support", k, s) for s in args.seeds] for k in (16, 1)}
    out = {}
    for encoder in args.text_encoders:
        text, _ = features.class_text(args.features, encoder, args.dataset, names, args.device)
        out[encoder] = {"test means": agreement(text, test),
                        **{f"{k}-shot support": sum(agreement(text, m) for m in ms) / len(ms) for k, ms in support.items()},
                        "shuffled names": agreement(text[wrong_names(len(names)).to(text.device)], test)}
        print(f"{encoder:12s} " + "  ".join(f"{n} {v:.3f}" for n, v in out[encoder].items()), flush=True)
    print(f"chance level {10 / (len(names) - 1):.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
