#!/usr/bin/env python3
"""The result figures of the paper, from the files that scripts/ writes.

python figs/plot_results.py frontier results/main --shots 16        ImageNet against its shifts, one point per method
python figs/plot_results.py tau results/main --shots 16             accuracy along tau (needs analyze_transport.py)
python figs/plot_results.py grid results/main --shots 16            separate fractions (needs analyze_transport.py --grid)
python figs/plot_results.py neighbours results/main --runs siglip2-b=results/siglip2-b qwen3-0.6b=results/qwen3-0.6b
                                                                    names against images (needs analyze_names.py)
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORANGE, RED, BLUE, GREY, PURPLE = "#d35400", "#d62728", "#2980b9", "#7f8c8d", "#8e44ad"
TESTS = ("ImageNet", "OOD")
# row of run.py: (label, colour, marker, size, filled)
METHODS = {
    "Procrustes only": ("Procrustes only", ORANGE, "D", 70, False),
    "Names only": ("names only", ORANGE, "o", 80, False),
    "TAP": ("TAP (schedule)", ORANGE, "o", 160, True),
    "Learned endpoint": (r"learned endpoint ($\tau_{\rm img}=1$)", ORANGE, "s", 70, False),
    "Linear probe (C=1)": ("linear probe", "k", "s", 65, False),
    "Linear probe (val)": ("linear probe (val.)", "k", "s", 65, True),
    "GDA (val)": ("GDA (val.)", GREY, "v", 65, True),
    "LFA": ("LFA", GREY, "^", 65, True),
    "Tip-Adapter cache (val)": ("Tip-Adapter cache (val.)", BLUE, "P", 65, True),
    "Prior mixture (val)": ("Prior mixture (val.)", BLUE, "D", 45, True),
    "Cross-modal probe (val)": ("Cross-modal probe (val.)", BLUE, "X", 65, True),
    "TAP + cross-modal probe (val)": ("TAP + Cross-modal probe (val.)", ORANGE, "*", 180, True),
}


def accuracies(folder, shots):
    """{row: (ImageNet, OOD)}, mean over the seeds found."""
    files = glob.glob(os.path.join(folder, f"ImageNet_k{shots}_seed*.json"))
    if not files:
        raise SystemExit(f"no {shots}-shot ImageNet results in {folder}; run scripts/run.py first")
    runs = [json.load(open(f))["accuracy"] for f in files]
    return {row: tuple(np.mean([r[row][t] for r in runs]) for t in TESTS) for row in runs[0]}


def transport(folder, shots):
    file = os.path.join(folder, "transport_ImageNet.json")
    if not os.path.exists(file):
        raise SystemExit(f"{file} is missing; run scripts/analyze_transport.py {folder} first")
    return [r for name, r in json.load(open(file)).items() if name.startswith(f"k{shots}_")]


def frontier(args):
    points = accuracies(args.results, args.shots)
    if args.shots == 1:
        points["Learned endpoint"] = tuple(np.mean([r["decomposition"]["learned endpoint"][t] for r in transport(args.results, 1)]) for t in TESTS)
    else:
        points.pop("Procrustes only")                          # far below the others from 2 shots on
    fig, ax = plt.subplots(figsize=(5.5, 2.6), layout="constrained")
    for row, (label, color, marker, size, filled) in METHODS.items():
        if row in points:
            ax.scatter(*points[row], s=size, marker=marker, facecolor=color if filled else "white", edgecolor="k" if filled else color,
                       lw=0.7 if filled else 1.5, zorder=4 if color == ORANGE else 3, label=label)
    ax.annotate("", points["TAP"], points["Names only"], arrowprops=dict(arrowstyle="-|>", color=ORANGE, shrinkA=7, shrinkB=9))
    ax.set(xlabel="ImageNet top-1 (%)", ylabel="OOD average (%)")
    ax.margins(0.1)
    ax.grid(alpha=0.3, lw=0.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside right center", fontsize=6.5, frameon=False, markerscale=0.75)
    return fig


def tau(args):
    folders = [("TAP map, 11.8M", args.results, "-")] + ([("TAP map, 30.2M", args.wide, "--")] if args.wide else [])
    lines = accuracies(args.results, args.shots)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), layout="constrained")
    for ax, test, title in zip(axes, TESTS, ("ImageNet", "mean of the ImageNet shifts")):
        for label, folder, style in folders:
            runs = transport(folder, args.shots)
            taus = sorted(runs[0]["tau_curve"], key=float)
            t, curve = [float(v) for v in taus], [np.mean([r["tau_curve"][v][test] for r in runs]) for v in taus]
            ax.plot(t, curve, color=RED, ls=style, lw=1.4, marker="o", ms=2.6, label=label)
            if style == "-":
                best, chosen = int(np.argmax(curve)), np.mean([r["tau"] for r in runs])
                ax.plot(t[best], curve[best], "*", ms=10, color=RED, mec="k", mew=0.6, zorder=5, label="optimum")
                ax.plot(chosen, np.interp(chosen, t, curve), "D", ms=6, color="white", mec="k", mew=1.1, zorder=6, label="schedule")
        ax.axhline(lines["Linear probe (val)"][TESTS.index(test)], color="k", lw=1, label="linear probe (val.)")
        ax.axhline(lines["Cosine centroids"][TESTS.index(test)], color="gray", lw=1.1, ls=":", label="cosine centroids")
        ax.set(xlabel=r"transport fraction $\tau$", title=f"{title}, {args.shots}-shot", xticks=np.arange(0, 1.01, 0.2))
        ax.grid(ls=":", alpha=0.5, lw=0.5)
    axes[0].set_ylabel("top-1 accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, fontsize=6.3, frameon=False, handlelength=1.5,
               columnspacing=1.0)
    return fig


def grid(args):
    runs, t = transport(args.results, args.shots), [i / 10 for i in range(11)]
    if "grid" not in runs[0]:
        raise SystemExit("run scripts/analyze_transport.py with --grid first")
    chosen = np.mean([r["tau"] for r in runs])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), layout="constrained")
    for ax, test, title in zip(axes, TESTS, ("ImageNet", "OOD average")):
        values = [[np.mean([r["grid"][f"{q},{n}"][test] for r in runs]) for n in t] for q in t]
        image = ax.imshow(values, origin="lower", extent=(-0.05, 1.05, -0.05, 1.05), aspect="auto", cmap="viridis")
        fig.colorbar(image, ax=ax)
        ax.plot([0, 1], [1, 0], ":", color="w", lw=0.8)
        ax.plot(1 - chosen, chosen, "*", ms=12, mfc="w", mec="k")
        ax.set(xlabel=r"names $\to$ class means", ylabel=r"query $\to$ learned endpoint", title=f"{title}, {args.shots}-shot")
    return fig


def neighbours(args):
    agree = json.load(open(args.neighbours))
    runs = {"clip-b": args.results, **dict(r.split("=", 1) for r in args.runs)}
    probe = accuracies(args.results, 1)["Linear probe (val)"]
    fig, ax = plt.subplots(figsize=(3.75, 2.6), layout="constrained")
    text_only = []
    for name, folder in runs.items():
        x, color = agree[name]["test means"], PURPLE if name in ("clip-b", "siglip2-b") else BLUE
        gain = [a - b for a, b in zip(accuracies(folder, 1)["TAP"], probe)]
        ax.plot([x, x], gain, color=color, lw=1.6, alpha=0.6)
        ax.scatter(x, gain[0], s=38, color=color, zorder=3)
        ax.scatter(x, gain[1], s=36, marker="^", facecolor="white", edgecolor=color, zorder=3)
        ax.annotate(name, (x, max(gain)), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
        text_only += [(x, gain[0])] if color == BLUE else []
    if len(text_only) > 1:
        slope, offset = np.polyfit(*zip(*text_only), 1)
        ax.axline((0.4, offset + 0.4 * slope), slope=slope, color=BLUE, lw=0.9, ls=":")
    ax.axhline(0, color="0.55", lw=0.8, ls="--")
    ax.margins(0.12)
    for marker, face, label in (("o", "0.4", "ImageNet"), ("^", "white", "OOD average")):
        ax.scatter([], [], marker=marker, facecolor=face, edgecolor="0.4", label=label)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_xlabel("mutual 10-NN agreement of names and images", fontsize=7.5)
    ax.set_ylabel("1-shot gain over linear probe (points)", fontsize=7.5)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    figures = {f.__name__: f for f in (frontier, tau, grid, neighbours)}
    p.add_argument("figure", choices=list(figures))
    p.add_argument("results", help="output folder of run.py --baselines")
    p.add_argument("--shots", type=int, default=16)
    p.add_argument("--wide", help="tau: results of run.py --width 2560, drawn dashed")
    p.add_argument("--neighbours", default="results/neighbours.json")
    p.add_argument("--runs", nargs="+", default=[], metavar="ENCODER=FOLDER", help="neighbours: results of the other text encoders")
    p.add_argument("--out", help="default: figs/<figure>_k<shots>.pdf")
    args = p.parse_args()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    suffix = "" if args.figure == "neighbours" else f"_k{args.shots}"
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{args.figure}{suffix}.pdf")
    figures[args.figure](args).savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
