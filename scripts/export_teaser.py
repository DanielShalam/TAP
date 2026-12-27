#!/usr/bin/env python3
"""Data of the paper's Fig. 1: test features, learned endpoints, aligned names and support features of one trained map.

python scripts/run.py --datasets StanfordCars --shots 16 --seeds 42
python scripts/export_teaser.py results/main && python figs/teaser/make_teaser_tap.py
"""
import argparse
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from analyze_transport import load_map
from tap_fewshot import TAP, data
from tap_fewshot.task import load_task

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("results")
p.add_argument("--features", default="features")
p.add_argument("--dataset", default="StanfordCars", choices=data.COOP)
p.add_argument("--shots", type=int, default=16)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

task = load_task(a.features, a.dataset, a.shots, a.seed, device=a.device)
fmap, _ = load_map(os.path.join(a.results, f"{a.dataset}_k{a.shots}_seed{a.seed}.pt"), task.x.shape[1], a.device)
tap = TAP(task.names, task.means, fmap, a.shots)
x, y, _ = task.tests[a.dataset]
half = lambda t: t.cpu().half().numpy()
out = os.path.join(ROOT, "figs/teaser/data", f"teaser_{a.dataset}_k{a.shots}_s{a.seed}.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez_compressed(out, X=half(x), x1=half(tap.transport(x, 1.0)), txt=half(task.names), mu=half(task.means), sup_feats=half(task.x),
                    sup_labels=task.y.cpu().numpy(), labels=y.cpu().numpy(), classnames=np.array(data.classnames(a.dataset)),
                    rho=tap.rho, alpha=tap.alpha, tau=tap.tau)
print("wrote", out)
