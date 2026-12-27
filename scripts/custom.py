#!/usr/bin/env python3
"""Train TAP on your own images and classify new ones.

--train holds one folder per class, named after the class ("golden_retriever" is read as "golden retriever"). --test holds the
images to classify: the same class folders, to measure accuracy, or images in any layout, to only predict.

python scripts/custom.py --train my_data/train --test my_data/test --save my_classifier.pt
python scripts/custom.py --load my_classifier.pt --test more_images
"""
import argparse
import csv
import os

import torch

from tap_fewshot import TAPClassifier, baselines, data
from tap_fewshot.encoders import IMAGE_ENCODERS, TEXT_ENCODERS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", help="labeled images, one folder per class")
    source.add_argument("--load", help="a classifier written by --save, instead of training one")
    p.add_argument("--test", help="images to classify")
    p.add_argument("--save", help="where to keep the trained classifier")
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--template", nargs="+", default=["a photo of a {}."],
                   help='prompts for the class names; say what they are, e.g. "a photo of a {}, a type of bird."')
    p.add_argument("--image-encoder", default="dinov3-b", help=f"{', '.join(IMAGE_ENCODERS)}, or a Hugging Face ViT with a CLS token")
    p.add_argument("--text-encoder", default="clip-b", choices=list(TEXT_ENCODERS))
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--views", type=int, default=32, help="augmented views of each training image")
    p.add_argument("--batch-size", type=int, default=256, help="images per forward pass of the encoder")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not (args.test or args.save):
        p.error("nothing to do: give --test, --save or both")
    run = {"device": args.device, "batch_size": args.batch_size, "workers": args.workers}

    probe = None
    if args.load:
        clf = TAPClassifier.load(args.load, **run)
    else:
        names, train = data.class_folders(args.train)
        print(f"{len(names)} classes, {len(train)} training images")
        clf = TAPClassifier(args.image_encoder, args.text_encoder, args.template, args.views, args.epochs, args.seed, **run)
        feats, y = clf.encode([os.path.join(args.train, f) for f, _ in train], args.views), torch.tensor([c for _, c in train])
        clf.fit_features(feats[:, 0], y, names, views=feats[:, 1:] if args.views else None)
        _, probe = baselines.linear_probe(feats[:, 0], y.to(args.device), len(names))
    if args.save:
        clf.save(args.save)
        print("classifier:", args.save)
    if not args.test:
        return

    paths = data.image_files(args.test)
    if not paths:
        p.error(f"no images in {args.test}")
    q = clf.encode([os.path.join(args.test, f) for f in paths])
    scores = clf.scores_features(q)
    confidence, prediction = scores.max(1)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "prediction", "confidence"])
        writer.writerows([path, clf.class_names[c], f"{s:.4f}"] for path, c, s in zip(paths, prediction.tolist(), confidence.tolist()))
    print(f"predictions for {len(paths)} images: {args.out}")
    folders = [path.split(os.sep)[0] for path in paths]
    if all(f in clf.class_names for f in folders):                    # the test images are labeled
        y = torch.tensor([clf.class_names.index(f) for f in folders], device=args.device)
        print(f"accuracy: TAP {baselines.accuracy(scores, y):.2f}"
              + (f", linear probe (C=1) {baselines.accuracy(probe(q), y):.2f}" if probe else ""))


if __name__ == "__main__":
    main()
