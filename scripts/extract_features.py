#!/usr/bin/env python3
"""Encode the images once with a frozen encoder: test sets, K-shot supports (1 clean + 32 augmented views), validation splits.

python scripts/extract_features.py --data /path/to/datasets --datasets ImageNet
"""
import argparse
import os
import time

import torch

from tap_fewshot import data, features
from tap_fewshot.encoders import IMAGE_ENCODERS, ImageEncoder


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder that holds the datasets (see README)")
    p.add_argument("--features", default="features")
    p.add_argument("--encoder", default="dinov3-b", choices=list(IMAGE_ENCODERS))
    p.add_argument("--datasets", nargs="+", default=data.DATASETS, choices=data.DATASETS)
    p.add_argument("--shots", nargs="+", type=int, default=data.SHOTS)
    p.add_argument("--seeds", nargs="+", type=int, default=data.SEEDS)
    p.add_argument("--parts", nargs="+", default=["test", "val", "support"], choices=["test", "val", "support"])
    p.add_argument("--no-shifts", action="store_true", help="skip the four ImageNet shifts")
    p.add_argument("--views", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    jobs = []
    for ds in args.datasets:
        if "test" in args.parts:
            jobs += [(ds, "test", None, None)]
            jobs += [(s, "test", None, None) for s in data.SHIFTS] if ds == "ImageNet" and not args.no_shifts else []
        jobs += [(ds, part, k, s) for part in ("val", "support") if part in args.parts for k in args.shots for s in args.seeds]
    jobs = [(j, features.path(args.features, args.encoder, *j)) for j in jobs]
    todo = [(j, f) for j, f in jobs if not os.path.exists(f)]
    print(f"{len(jobs) - len(todo)} files exist, {len(todo)} to extract", flush=True)
    if not todo:
        return
    model = ImageEncoder(args.encoder).to(args.device)
    for (ds, part, k, s), file in todo:
        t = time.time()
        items = data.test(ds, args.data) if part == "test" else getattr(data, {"val": "validation"}.get(part, part))(ds, k, s)
        out = features.extract(model, items, args.data, args.views if part == "support" else 0, s or 0, args.batch_size,
                               args.workers, args.device)
        features.save(file, **out)
        print(f"{file}: {tuple(out['feats'].shape)} in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
