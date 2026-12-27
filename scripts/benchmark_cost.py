#!/usr/bin/env python3
"""Cost of every method once the features are cached: adaptation time, inference time and FLOPs per image, memory.
Use an otherwise idle GPU.

python scripts/benchmark_cost.py
"""
import argparse
import json
import os
import time
from statistics import median

import torch
from torch.utils.flop_counter import FlopCounterMode

from tap_fewshot import TAP, align_names, baselines, data
from tap_fewshot.encoders import IMAGE_ENCODERS, TEXT_ENCODERS, TEMPLATES, ImageEncoder, text_encoder
from tap_fewshot.task import load_task
from tap_fewshot.train import recipe, train_map

BATCH = 256


def timed(fn, repeats=5):
    """(median seconds, output) after one warm-up call."""
    def once():
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return time.perf_counter() - start, out
    once()
    runs = [once() for _ in range(repeats)]
    return median(t for t, _ in runs), runs[-1][1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features")
    p.add_argument("--dataset", default="ImageNet", choices=data.DATASETS)
    p.add_argument("--shots", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image-encoder", default="dinov3-b", choices=list(IMAGE_ENCODERS))
    p.add_argument("--text-encoder", default="clip-b", choices=list(TEXT_ENCODERS))
    p.add_argument("--out", default="results/cost.json")
    args = p.parse_args()
    task = load_task(args.features, args.dataset, args.shots, args.seed, args.image_encoder, args.text_encoder, "cuda")
    x, y, val, names, scale, (N, D), C = task.x, task.y, task.val, task.names, task.scale, task.x.shape, len(task.names)

    # Adaptation: one fit, and with the selection of the hyperparameters on the validation split.
    encode, _ = text_encoder(args.text_encoder, "cuda")
    prompts = [[t.format(n.replace("_", " ")) for n in data.classnames(args.dataset)] for t in TEMPLATES[args.dataset]]
    with torch.inference_mode():
        text_pass, _ = timed(lambda: [encode(ps) for ps in prompts], 3)
    align, _ = timed(lambda: align_names(task.text, task.means))
    train, fmap = timed(lambda: train_map(task.views, y, names, scale=scale, seed=args.seed, **recipe(args.dataset, args.shots)), 1)
    tap = TAP(names, task.means, fmap, args.shots, scale=scale)
    select, _ = timed(lambda: TAP(names, task.means, fmap, args.shots, scale=scale).validate(*val), 3)
    fits = {"Linear probe": (lambda: baselines.linear_probe(x, y, C), lambda: baselines.linear_probe(x, y, C, val)),
            "GDA": (None, lambda: baselines.gda(x, y, C, val)),
            "Tip-Adapter cache": (None, lambda: baselines.tip_adapter(x, y, names, scale, val)),
            "LFA": (lambda: baselines.lfa(x, y, task.text, seed=args.seed), None),
            "Cross-modal probe": (lambda: baselines.cross_modal_probe(x, y, names), lambda: baselines.cross_modal_probe(x, y, names, val))}
    rows, scorers = {}, {}
    for name, (single, validated) in fits.items():
        times = [None if f is None else timed(f, 3) for f in (single, validated)]
        scorers[name] = (times[1] or times[0])[1][1]
        rows[name] = {"fit_s": times[0] and times[0][0], "validated_s": times[1] and times[1][0]}
    own, cross = text_pass + align + train, "TAP + cross-modal probe"
    rows["TAP"] = {"fit_s": own, "validated_s": own + select}
    rows[cross] = {"fit_s": own + rows["Cross-modal probe"]["fit_s"], "validated_s": own + select + rows["Cross-modal probe"]["validated_s"]}

    # Inference on one batch of cached features. The moved class names are computed once per task.
    anchors, probe = tap.anchors(tap.tau), scorers["Cross-modal probe"]
    scorers["TAP"] = lambda q: scale * ((1 - tap.alpha) * fmap.transport(q, tap.tau) @ anchors.T + tap.alpha * q @ names.T)
    scorers[cross] = lambda q: scorers["TAP"](q).log_softmax(1) + probe(q).log_softmax(1)
    linear, own_floats = C * (D + 1), sum(w.numel() for w in fmap.parameters()) + 2 * C * D
    D_text = task.text.shape[1]
    floats = {"Linear probe": linear, "GDA": linear, "Tip-Adapter cache": N * D + C * D, "Cross-modal probe": linear,
              "LFA": D_text * (D_text + C),                    # without its random projection, which a seed regenerates
              "TAP": own_floats, cross: own_floats + linear}

    def inference(fn, q, repeats=20):
        with torch.inference_mode():
            seconds, _ = timed(lambda: fn(q), repeats)
            with FlopCounterMode(display=False) as counter:
                fn(q)
        return {"us_per_image": 1e6 * seconds / len(q), "mflops_per_image": counter.get_total_flops() / len(q) / 1e6}
    q = task.tests[args.dataset][0][:BATCH].contiguous()
    for name in rows:
        rows[name].update(inference(scorers[name], q), memory_mb=4 * floats[name] / 2**20)
    encoder = ImageEncoder(args.image_encoder).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rows[f"{args.image_encoder} forward (reference)"] = inference(encoder, torch.randn(BATCH, 3, 224, 224, device="cuda"), 5)

    columns = ["fit_s", "validated_s", "us_per_image", "mflops_per_image", "memory_mb"]
    print("| method | " + " | ".join(columns) + " |\n|---|" + "---:|" * len(columns))
    for name, r in rows.items():
        print(f"| {name} | " + " | ".join("--" if r.get(c) is None else f"{r[c]:.3g}" if r[c] < 100 else f"{r[c]:.0f}" for c in columns) + " |")
    parts = {"text_pass_s": text_pass, "align_s": align, "train_s": train, "select_s": select}
    print("TAP: " + ", ".join(f"{n} {v:.3g}" for n, v in parts.items()) + f"  ({torch.cuda.get_device_name()})")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "tap": parts, "methods": rows}, f, indent=1)


if __name__ == "__main__":
    main()
