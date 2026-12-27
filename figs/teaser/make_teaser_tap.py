#!/usr/bin/env python3
"""Fig. 1 of the paper: held-out StanfordCars test images before and after partial transport.

(a) after Procrustes alignment: queries (dots), support images (squares), aligned class names (stars), and the gap from
    each name to its class support mean (dashed).
(b) partial transport at the closed-form schedule: each query moves a fraction tau toward the learned map's output
    (thin lines), each class name 1-tau toward its class support mean (thick lines).

Both panels share one linear projection (PCA) and the same axis limits. Panel accuracies are computed here over all
test images and all classes. 
Input: written by scripts/export_teaser.py.  Usage: python figs/teaser/make_teaser_tap.py
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="StanfordCars")
ap.add_argument("--shots", type=int, default=16)
ap.add_argument("--seed_split", type=int, default=42)
ap.add_argument("--classes", type=int, nargs="+", default=[92, 103, 156, 171, 177, 184], help="the six classes of the paper")
ap.add_argument("--n_per_class", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tau", type=float, default=None, help="override the closed-form schedule's tau (figure only)")
ap.add_argument("--proj", choices=["both", "after"], default="both", help="which states define the 2-D projection")
ap.add_argument("--out", default="cars_tap")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))

d = np.load(f"{HERE}/data/teaser_{args.dataset}_k{args.shots}_s{args.seed_split}.npz", allow_pickle=False)
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
X = nrm(d["X"].astype(np.float32)); x1 = nrm(d["x1"].astype(np.float32))          # [N, D] queries, learned-map endpoints
txt = nrm(d["txt"].astype(np.float32)); mu = nrm(d["mu"].astype(np.float32))     # [C, D] aligned names, support means
sup = nrm(d["sup_feats"].astype(np.float32)); slab = d["sup_labels"]
labels = d["labels"]; names = list(d["classnames"])
rho, alpha = float(d["rho"]), float(d["alpha"]); tau = float(d["tau"]) if args.tau is None else args.tau
C, N = txt.shape[0], X.shape[0]

def slerp(a, b, t):
    cos = np.clip((a * b).sum(-1, keepdims=True), -1 + 1e-7, 1 - 1e-7); th = np.arccos(cos)
    return nrm((np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th))

# ------------------------------------------------------------------ held-out statistics (all classes)
def stats(q, p, mix=None):
    S = q @ p.T
    if mix is not None: S = (1 - alpha) * S + alpha * mix
    A = np.degrees(np.arccos(np.clip(q @ p.T, -1, 1)))
    a_corr = A[np.arange(len(q)), labels]; A_w = A.copy(); A_w[np.arange(len(q)), labels] = np.inf
    return (S.argmax(1) == labels).mean(), a_corr.mean(), (A_w.min(1) - a_corr).mean()

z_q, z_c = slerp(X, x1, tau), slerp(txt, mu, 1 - tau)
acc0, corr0, marg0 = stats(X, txt)
acc1, corr1, marg1 = stats(z_q, z_c, mix=X @ txt.T)          # Eq. (mix): (1-alpha) cos(z_q, z_c) + alpha cos(x, y_c)
acc1_pure = stats(z_q, z_c)[0]
print(f"{args.dataset}: C={C}, N_test={N}, rho={rho:.3f}, alpha={alpha:.4f}, tau={tau:.3f}"
      + ("  (override)" if args.tau is not None else "  (closed-form schedule)"))
print(f"  accuracy: {acc0*100:.2f} -> {acc1*100:.2f} (cosine only, no alpha mix: {acc1_pure*100:.2f}); "
      f"angle to correct name {corr0:.1f} -> {corr1:.1f} deg; margin {marg0:+.1f} -> {marg1:+.1f} deg")

# ------------------------------------------------------------------ class subset for display
rs = np.random.RandomState(args.seed)
ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
gap = ang(mu, txt)
cls = np.array(args.classes)
K = len(cls)
print("classes:", [(int(c), names[c], f"name-support gap {gap[c]:.0f} deg") for c in cls])

sel = np.concatenate([rs.choice(np.where(labels == c)[0], min(args.n_per_class, (labels == c).sum()), replace=False) for c in cls])
lab_k = np.array([list(cls).index(int(l)) for l in labels[sel]])
ssel = np.concatenate([np.where(slab == c)[0] for c in cls]); sup_k = np.array([list(cls).index(int(l)) for l in slab[ssel]])

# geodesic paths of the shown queries (0..tau) and names (0..1-tau), sampled for drawing
TS = 13
q_path = np.stack([slerp(X[sel], x1[sel], tau * t) for t in np.linspace(0, 1, TS)])        # [TS, n, D]
c_path = np.stack([slerp(txt[cls], mu[cls], (1 - tau) * t) for t in np.linspace(0, 1, TS)])  # [TS, K, D]

# ------------------------------------------------------------------ one fixed linear projection
if args.proj == "both":      # class means of the shown queries before and after, support means, names before and after
    means = np.concatenate([np.stack([q_path[t][lab_k == k].mean(0) for k in range(K)]) for t in (0, TS - 1)]
                           + [mu[cls], txt[cls], c_path[-1]])
else:                        # "after": the transported state only (queries at tau, names at 1-tau) plus the names before
    means = np.concatenate([np.stack([q_path[-1][lab_k == k].mean(0) for k in range(K)]), c_path[-1], txt[cls]])
m0 = means.mean(0); _, _, Vt = np.linalg.svd(means - m0, full_matrices=False)
P = Vt[:2].T; proj = lambda Z: (Z - m0) @ P
q2 = np.stack([proj(q_path[t]) for t in range(TS)]); c2 = np.stack([proj(c_path[t]) for t in range(TS)]); sup2 = proj(sup[ssel])

# ------------------------------------------------------------------ drawing (at printed size: include at width=\linewidth)
W_IN, H_IN = 5.50, 1.56
TOP, GUT, EDGE = 0.165, 0.09, 0.015          # title band, gap between panels, outer margin (inches)
FS, FS_T = 7.0, 8.0                          # key and label size, title size (pt)
INK, INK2, HAIR = "#191919", "#444444", "#b5b5b5"
# distinguishable under colour-vision deficiency; the order is the class index order
palette = ["#b3202c", "#3fae7d", "#2f6fe0", "#e8a000", "#c869b0", "#6a3d9a", "#7a7a7a", "#8c564b"]
cols = [palette[k % len(palette)] for k in range(K)]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
# short names (make and model) and label anchors in data units, the same in both panels; other classes get their full
# name above their images
LABELS = {92: ("Dodge\nChallenger", (-0.72, 0.53), "left"), 103: ("Ferrari 458", (-0.345, -0.345), "right"),
          156: ("MINI Roadster", (0.245, 0.545), "left"), 171: ("Plymouth Neon", (0.035, 0.725), "left"),
          177: ("Scion xD", (0.60, 0.295), "center"), 184: ("Tesla Model S", (0.15, -0.475), "left")}

pw = (W_IN - 2 * EDGE - GUT) / 2; ph = H_IN - TOP - EDGE         # one panel, inches
ext = np.concatenate([q2[0], q2[-1], c2[0], c2[-1], sup2])
lo, hi = ext.min(0), ext.max(0)
pad = 0.05 * (hi[1] - lo[1]); y0, y1 = lo[1] - pad, hi[1] + pad   # the height limits the scale
upi = (y1 - y0) / ph                                              # data units per inch, identical in x and y
x0 = lo[0] - 0.25 * upi; x1_ = x0 + pw * upi                      # what is left on the right holds the key
fig = plt.figure(figsize=(W_IN, H_IN))
axes = [fig.add_axes([(EDGE + i * (pw + GUT)) / W_IN, EDGE / H_IN, pw / W_IN, ph / H_IN]) for i in (0, 1)]
light = lambda c, f: tuple(1 - f * (1 - v) for v in to_rgb(c))    # opaque tint of a class colour

Q = dict(marker="o", s=8, linewidths=0.3, edgecolors="white")
STAR = dict(marker="*", s=46, linewidths=0.6)
def halo(t): t.set_path_effects([pe.withStroke(linewidth=1.0, foreground="white")]); return t

for i, ax in enumerate(axes):
    for k, c in enumerate(cls):
        m = lab_k == k; col = cols[k]
        if i == 0:
            ms = sup2[sup_k == k].mean(0)          # projected center of the 16 support images drawn here
            ax.scatter(*sup2[sup_k == k].T, marker="s", s=8, facecolors="none", edgecolors=[light(col, 0.75)], linewidths=0.55, zorder=2)
            ax.scatter(*q2[0][m].T, color=col, zorder=3, **Q)
            ax.plot(*np.stack([c2[0][k], ms]).T, color=INK, lw=0.9, ls=(0, (2.2, 1.4)), zorder=4)
            ax.scatter(*c2[0][k], facecolors=col, edgecolors=INK, zorder=6, **STAR)
        else:
            ax.add_collection(LineCollection(q2[:, m].transpose(1, 0, 2), colors=[light(col, 0.42)], linewidths=0.4, zorder=1))
            ax.scatter(*q2[0][m].T, marker="o", s=5, color=[light(col, 0.42)], linewidths=0, zorder=2)
            ax.scatter(*q2[-1][m].T, color=col, zorder=4, **Q)
            ax.scatter(*c2[0][k], facecolors=[light(col, 0.42)], edgecolors=[light(col, 0.85)], zorder=3, **STAR)
            ax.plot(*c2[:, k].T, color=INK, lw=1.3, solid_capstyle="butt", zorder=5)
            ax.scatter(*c2[-1][k], facecolors=col, edgecolors=INK, zorder=6, **STAR)
        txt_, xy, ha = LABELS.get(int(c), (names[c], (q2[0][m][:, 0].mean(), q2[0][m][:, 1].max() + 0.05), "center"))
        halo(ax.text(*xy, txt_, ha=ha, va="center", fontsize=FS, linespacing=1.08, color=INK, zorder=8))
    ax.set_xlim(x0, x1_); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.5); s.set_color(HAIR)

def title(ax, left, right):
    y = 1 + 0.045 / ph
    ax.text(0, y, left, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_T, color=INK)
    ax.text(1, y, right, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_T, color=INK, fontweight="bold")
title(axes[0], "(a) Procrustes alignment", f"{acc0*100:.1f}% accuracy")
title(axes[1], f"(b) Partial transport, $\\tau={tau:.2f}$", f"{acc1*100:.1f}% accuracy")

G = "#777777"; GL = "#bdbdbd"
def key(ax, rows):
    """Key in the free right part of the panel, in neutral grey (colour means class)."""
    kx, ky, dy = pw - KEYW, ph - 0.13, 0.133
    T = lambda x, y: (x0 + x * upi, y0 + y * upi)
    y = ky
    for kind, text in rows:
        a, b = T(kx, y), T(kx + 0.19, y); mid = T(kx + 0.095, y); kw = dict(zorder=7)
        if kind == "q": ax.scatter(*mid, color=G, **Q, **kw)
        if kind == "q0": ax.scatter(*mid, marker="o", s=5, color=GL, linewidths=0, **kw)
        if kind == "s": ax.scatter(*mid, marker="s", s=8, facecolors="none", edgecolors=G, linewidths=0.55, **kw)
        if kind == "n": ax.scatter(*mid, facecolors=G, edgecolors=INK, **STAR, **kw)
        if kind == "n0": ax.scatter(*mid, facecolors=GL, edgecolors="#8c8c8c", **STAR, **kw)
        if kind == "gap": ax.plot(*zip(a, b), color=INK, lw=0.9, ls=(0, (2.2, 1.4)), **kw)
        if kind == "qp": ax.plot(*zip(a, b), color="#999999", lw=0.5, **kw)
        if kind == "np": ax.plot(*zip(a, b), color=INK, lw=1.3, solid_capstyle="butt", **kw)
        for j, line in enumerate(text.split("\n")):
            ax.text(*T(kx + 0.245, y - j * 0.105), line, va="center", ha="left", fontsize=FS, color=INK2, **kw)
        y -= dy + 0.105 * text.count("\n")
KEYW = 0.92
key(axes[0], [("n", "class name"), ("q", "query"), ("s", "support image"), ("gap", "gap to images")])
key(axes[1], [("n0", "name, before"), ("n", "name, after"), ("np", "name path"), ("q0", "query, before"), ("q", "query, after"), ("qp", "query path")])

axes[0].text(1 - 0.05 / pw, 0.06 / ph, f"{K} of {C} classes shown;\naccuracy over all {C}", transform=axes[0].transAxes,
             ha="right", va="bottom", fontsize=FS, linespacing=1.15, color=INK2)

gd = gap[cls]
print(f"name to support-mean angle: shown classes {gd.min():.0f}-{gd.max():.0f} deg, all {C} classes mean {gap.mean():.0f} deg, median {np.median(gap):.0f}")
print(f"shown classes only: accuracy (against all {C} names) Procrustes {(X @ txt.T).argmax(1)[np.isin(labels, cls)].__eq__(labels[np.isin(labels, cls)]).mean()*100:.1f}%")
print(f"printed size {W_IN} x {H_IN} in, scale {1/upi:.3f} in per unit, smallest font {FS} pt")
fig.savefig(f"{HERE}/{args.out}.pdf")
fig.savefig(f"{HERE}/{args.out}.png", dpi=340)
