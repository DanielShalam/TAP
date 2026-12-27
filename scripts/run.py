#!/usr/bin/env python3
"""Train TAP on few-shot splits and evaluate it, optionally with the baselines.

python scripts/run.py --datasets ImageNet --shots 1 16 --seeds 42
"""
import argparse
import json
import os
import time

import torch

from tap_fewshot import TAP, baselines, data
from tap_fewshot.encoders import IMAGE_ENCODERS, TEXT_ENCODERS
from tap_fewshot.task import load_task
from tap_fewshot.train import OBJECTIVES, recipe, train_map


def evaluate_baselines(task, tap_validated):
    """{row: accuracies}, {row: selected settings}. Rows with (val) select on the validation split."""
    C, x, y, val, names, scale = len(task.names), task.x, task.y, task.val, task.names, task.scale
    chosen, rows = {}, {}

    def add(row, fitted):
        chosen[row], scorer = fitted
        rows[row] = task.evaluate(scorer)
        return scorer
    alpha = min(0.6, 1 / task.shots)
    add("Cosine centroids", ({}, lambda q: q @ task.means.T))
    add("Linear probe (C=1)", baselines.linear_probe(x, y, C))
    add("Cross-modal probe (w=1, C=1)", baselines.cross_modal_probe(x, y, names))
    add("LFA", baselines.lfa(x, y, task.text, seed=task.seed))
    if val is not None:
        probe = add("Linear probe (val)", baselines.linear_probe(x, y, C, val))
        add("GDA (val)", baselines.gda(x, y, C, val))
        add("Prior mixture (val)", ({"alpha": alpha}, baselines.prior_mixture(probe, names, alpha, scale)))
        add("Tip-Adapter cache (val)", baselines.tip_adapter(x, y, names, scale, val))
        cross = add("Cross-modal probe (val)", baselines.cross_modal_probe(x, y, names, val))
        add("TAP + cross-modal probe (val)", ({}, lambda q: tap_validated(q).log_softmax(1) + cross(q).log_softmax(1)))
    return rows, chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features")
    p.add_argument("--out", default="results/main", help="one json (and one map checkpoint) per split")
    p.add_argument("--datasets", nargs="+", default=data.DATASETS, choices=data.DATASETS)
    p.add_argument("--shots", nargs="+", type=int, default=data.SHOTS)
    p.add_argument("--seeds", nargs="+", type=int, default=data.SEEDS)
    p.add_argument("--image-encoder", default="dinov3-b", choices=list(IMAGE_ENCODERS))
    p.add_argument("--text-encoder", default="clip-b", choices=list(TEXT_ENCODERS))
    p.add_argument("--baselines", action="store_true", help="also fit and evaluate the baselines")
    g = p.add_argument_group("ablations")
    g.add_argument("--objective", default="regression", choices=OBJECTIVES)
    g.add_argument("--width", type=int, default=1536)
    g.add_argument("--depth", type=int, default=2, help="number of residual blocks; 0 = a single residual linear layer")
    g.add_argument("--epochs", type=int, help="default: 50 on ImageNet, 200 elsewhere")
    g.add_argument("--lr", type=float, help="default: 2e-4, flows 5e-5")
    g.add_argument("--target", default="names", choices=["names", "means"], help="what the map regresses onto")
    g.add_argument("--shuffle-names", action="store_true")
    g.add_argument("--random-alignment", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for ds in args.datasets:
        tests = {}
        for k in args.shots:
            for seed in args.seeds:
                file = os.path.join(args.out, f"{ds}_k{k}_seed{seed}.json")
                if os.path.exists(file):
                    print("exists:", file)
                    continue
                task = load_task(args.features, ds, k, seed, args.image_encoder, args.text_encoder, args.device,
                                 args.shuffle_names, args.random_alignment, tests)
                hp = recipe(ds, k, args.objective)
                hp.update({n: getattr(args, n) for n in ("epochs", "lr") if getattr(args, n) is not None})
                hp.update(width=args.width, depth=args.depth, objective=args.objective, seed=seed)
                start = time.time()
                fmap = train_map(task.views, task.y, task.names if args.target == "names" else task.means, scale=task.scale, **hp)
                seconds = time.time() - start

                make = lambda f, **kw: TAP(task.names, task.means, f, k, scale=task.scale, **kw)
                tap = make(fmap)
                rows = {"Procrustes only": task.evaluate(make(None, alpha=1.0)), "Names only": task.evaluate(make(None)),
                        "TAP": task.evaluate(tap), "Full transport": task.evaluate(make(fmap, alpha=0.0, tau=1.0))}
                chosen = {"TAP": {"alpha": tap.alpha, "tau": tap.tau, "rho": tap.rho}}
                validated = None
                if task.val is not None:
                    validated = make(fmap).validate(*task.val)
                    rows["TAP (val)"] = task.evaluate(validated)
                    chosen["TAP (val)"] = {"alpha": validated.alpha, "tau": validated.tau}
                if args.baselines:
                    r, c = evaluate_baselines(task, validated)
                    rows.update(r)
                    chosen.update(c)
                torch.save({"state_dict": fmap.state_dict(), **{n: hp[n] for n in ("width", "depth", "objective")},
                            "image_encoder": args.image_encoder, "text_encoder": args.text_encoder}, file[:-5] + ".pt")
                with open(file, "w") as f:
                    json.dump({"dataset": ds, "shots": k, "seed": seed, "accuracy": rows, "selected": chosen,
                               "recipe": hp, "train_seconds": round(seconds, 1)}, f, indent=1)
                ood = f" / OOD {rows['TAP']['OOD']:.2f}" if "OOD" in rows["TAP"] else ""
                print(f"{ds} K={k} seed={seed}: TAP {rows['TAP'][ds]:.2f}{ood}  (alpha {tap.alpha:.3f}, tau {tap.tau:.3f}, "
                      f"rho {tap.rho:.3f}, trained in {seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
