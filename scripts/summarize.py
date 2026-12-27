#!/usr/bin/env python3
"""Mean over seeds of the results written by run.py, one Markdown table per test set plus the mean over datasets.

python scripts/summarize.py results/main
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from statistics import mean, stdev

from tap_fewshot.data import DATASETS


def table(title, rows, shots):
    print(f"\n### {title}\n\n| method | " + " | ".join(f"K={k}" for k in shots) + " |\n|---|" + "---:|" * len(shots))
    for name, cells in rows.items():
        print(f"| {name} | " + " | ".join(cells.get(k, "--") for k in shots) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results")
    p.add_argument("--per-dataset", action="store_true")
    p.add_argument("--std", action="store_true")
    args = p.parse_args()
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))       # test set -> row -> K -> seed
    for file in sorted(glob.glob(os.path.join(args.results, "*_seed*.json"))):
        r = json.load(open(file))
        for row, tests in r["accuracy"].items():
            for t, a in tests.items():
                acc[t][row][r["shots"]][r["seed"]] = a
    if not acc:
        raise SystemExit(f"no results in {args.results}")
    shots = sorted({k for rows in acc.values() for ks in rows.values() for k in ks})
    fmt = lambda v: f"{mean(v):.2f}" + (f" ± {stdev(v):.2f}" if args.std and len(v) > 1 else "")
    cells = lambda rows: {row: {k: fmt(list(s.values())) for k, s in ks.items()} for row, ks in rows.items()}
    shown = [d for d in DATASETS if d in acc]
    if len(shown) == len(DATASETS):
        avg = defaultdict(dict)
        for row in acc[shown[0]]:
            for k in shots:
                per = [acc[d][row].get(k, {}) for d in shown]
                seeds = set.intersection(*[set(s) for s in per])
                if seeds:
                    avg[row][k] = {s: mean(d[s] for d in per) for s in seeds}
        table("Mean over the 11 datasets", cells(avg), shots)
    for t in (["ImageNet", "OOD"] if len(shown) == len(DATASETS) and not args.per_dataset else [*shown, *sorted(set(acc) - set(shown))]):
        if t in acc:
            table({"OOD": "Mean over ImageNet-V2, -Sketch, -A and -R"}.get(t, t), cells(acc[t]), shots)


if __name__ == "__main__":
    main()
