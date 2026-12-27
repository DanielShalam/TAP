#!/usr/bin/env python3
"""How far to move: inference-only analyses of the maps trained by run.py (the paper's tau curves, decomposition, grid and
interpolation controls), plus the cap on alpha at one shot and, with --probe, a linear probe on the map's endpoint features.
alpha is the schedule's, except where the cap is varied.

python scripts/analyze_transport.py results/main --shots 1 16
"""
import argparse
import itertools
import json
import os

import torch

from tap_fewshot import TAP, baselines, data, normalize, slerp
from tap_fewshot.maps import FlowMap, ResidualMap
from tap_fewshot.task import load_task

TAUS, CAPS = [i / 10 for i in range(11)], [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_map(file, dim, device):
    c = torch.load(file, map_location=device, weights_only=True)
    flow = c["objective"].startswith("flow")
    fmap = FlowMap(dim, c["width"], c["depth"], c["objective"] == "flow-geodesic") if flow else ResidualMap(dim, c["width"], c["depth"])
    fmap.load_state_dict(c["state_dict"])
    return fmap.to(device).eval().requires_grad_(False), c


def analyze(task, tap, grid):
    al, tau, names, means = tap.alpha, tap.tau, task.names, task.means
    lerp = lambda a, b, t: normalize((1 - t) * a + t * b)
    end = {id(x): tap.transport(x, 1.0) for x, _, _ in task.tests.values()}

    def score(move_query, anchors):
        """Scores with query x moved by `move_query(x, endpoint)`."""
        return task_eval(lambda x, f: (1 - al) * move_query(x, f) @ anchors.T + al * x @ names.T)

    def task_eval(fn):
        out = {}
        for n, (x, y, subset) in task.tests.items():
            s = fn(x, end[id(x)])
            out[n] = 100 * ((s if subset is None else s[:, subset]).argmax(1) == y).float().mean().item()
        if all(s in out for s in data.SHIFTS):
            out["OOD"] = sum(out[s] for s in data.SHIFTS) / 4
        return out

    moved = lambda t: (lambda x, f: x if t == 0 else f if t == 1 else slerp(x, f, t))
    r = {"tau": tau, "alpha": al, "rho": tap.rho}
    if isinstance(tap.fmap, FlowMap):              # a flow's intermediate points come from integrating it, not from its endpoint
        r["tau_curve"] = {t: task.evaluate(TAP(names, means, tap.fmap, task.shots, tau=t)) for t in TAUS}
        return r
    r["tau_curve"] = {t: score(moved(t), tap.anchors(t)) for t in TAUS}
    r["decomposition"] = {"names only": score(moved(0), tap.anchors(tau)), "query only": score(moved(tau), names),
                          "TAP": score(moved(tau), tap.anchors(tau)), "learned endpoint": score(moved(1), names)}
    r["interpolation"] = {
        "slerp": r["decomposition"]["TAP"],
        "normalized linear": score(lambda x, f: lerp(x, f, tau), lerp(names, means, 1 - tau)),
        "of the two scores": task_eval(lambda x, f: (1 - al) * ((1 - tau) * x @ means.T + tau * f @ names.T) + al * x @ names.T)}
    if task.val is not None:                       # one global combination of the four similarities, selected on validation
        xv, yv = task.val
        fv = tap.transport(xv, 1.0)
        sims = lambda x, f: (x @ means.T, x @ names.T, f @ means.T, f @ names.T)
        combine = lambda w, s: (1 - al) * sum(c * z for c, z in zip(w, s)) + al * s[1]
        weights, sv = [w for w in itertools.product(range(11), repeat=4) if sum(w) == 10], sims(xv, fv)
        best = max(weights, key=lambda w: (combine([c / 10 for c in w], sv).argmax(1) == yv).sum().item())
        r["four similarities (val)"] = {"weights": best, **task_eval(lambda x, f: combine([c / 10 for c in best], sims(x, f)))}
    if task.shots == 1:                            # the schedule caps alpha at 0.6
        r["cap"] = {c: task.evaluate(TAP(names, means, tap.fmap, 1, alpha=c, tau=tap.rho + (1 - tap.rho) * c)) for c in CAPS}
    if grid:
        r["grid"] = {f"{q},{n}": score(moved(q), slerp(names, means, n)) for q in TAUS for n in TAUS}      # (query, names)
    return r


def probe_endpoints(task, tap):
    """What the map keeps: the validated linear probe on the original features and on the map's endpoints."""
    end, C, (xv, yv) = (lambda x: tap.transport(x, 1.0).clone()), len(task.names), task.val
    _, plain = baselines.linear_probe(task.x, task.y, C, task.val)
    _, moved = baselines.linear_probe(end(task.x), task.y, C, (end(xv), yv))
    return {"probe on x": task.evaluate(plain), "probe on the endpoint": task.evaluate(lambda x: moved(end(x)))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="output folder of run.py")
    p.add_argument("--features", default="features")
    p.add_argument("--dataset", default="ImageNet", choices=data.DATASETS)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 16])
    p.add_argument("--seeds", nargs="+", type=int, default=data.SEEDS)
    p.add_argument("--grid", action="store_true", help="also the 11 x 11 grid of separate fractions for query and names")
    p.add_argument("--probe", action="store_true", help="also fit linear probes on the features before and after the map")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    tests, runs = {}, {}
    for k, s in itertools.product(args.shots, args.seeds):
        file = os.path.join(args.results, f"{args.dataset}_k{k}_seed{s}.pt")
        meta = torch.load(file, map_location="cpu", weights_only=True)
        task = load_task(args.features, args.dataset, k, s, meta["image_encoder"], meta["text_encoder"], args.device, tests=tests)
        fmap, _ = load_map(file, task.x.shape[1], args.device)
        tap = TAP(task.names, task.means, fmap, k)
        with torch.inference_mode():
            runs[f"k{k}_seed{s}"] = analyze(task, tap, args.grid)
        if args.probe:
            runs[f"k{k}_seed{s}"]["probe"] = probe_endpoints(task, tap)
        print(f"analyzed K={k} seed={s}", flush=True)
    out = os.path.join(args.results, f"transport_{args.dataset}.json")
    with open(out, "w") as f:
        json.dump(runs, f, indent=1)
    cols = [args.dataset] + (["OOD"] if args.dataset == "ImageNet" and len(tests) == 5 else [])
    for k in args.shots:
        sel = [runs[f"k{k}_seed{s}"] for s in args.seeds]
        for part in [q for q in ("decomposition", "interpolation", "tau_curve", "cap", "probe") if q in sel[0]]:
            print(f"\n{args.dataset}, K={k}, {part.replace('_', ' ')}: " + " / ".join(cols))
            for row in sel[0][part]:
                print(f"  {str(row):20s} " + " / ".join(f"{sum(r[part][row][c] for r in sel) / len(sel):.2f}" for c in cols))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
