"""Baselines on the same frozen features. Every function returns a scorer mapping features [N, D] to class scores [N, C]."""
import torch
import torch.nn.functional as F

from .geometry import normalize, procrustes

PROBE_C = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
CROSS_C = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
CROSS_W = [1, 2, 4, 8, 16]
GDA_SHRINK = [0.05, 0.1, 0.2, 0.5, 0.8, 0.95]
TIP_BETA = [1, 2, 3, 4, 5.5, 7, 10]
TIP_ALPHA = [0.1, 0.3, 0.5, 1, 2, 4, 8, 16, 32, 64]


def accuracy(scores, labels):
    return 100 * (scores.argmax(1) == labels).float().mean().item()


def select(candidates, x, y):
    """The candidate (settings, scorer) with the best validation accuracy; the first one wins ties."""
    return max(((accuracy(f(x), y), -i, s, f) for i, (s, f) in enumerate(candidates)), key=lambda c: c[:2])[2:]


def logistic_regression(x, y, num_classes, C, weights=None):
    """Multinomial logistic regression, 0.5 ||W||^2 + C sum_i w_i CE_i, with L-BFGS (scikit-learn's objective)."""
    W = torch.zeros(x.shape[1], num_classes, device=x.device, requires_grad=True)
    b = torch.zeros(num_classes, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        ce = F.cross_entropy(x @ W + b, y, reduction="none")
        loss = 0.5 * W.pow(2).sum() + C * (ce if weights is None else ce * weights).sum()
        loss.backward()
        return loss

    opt.step(closure)
    W, b = W.detach(), b.detach()
    return lambda q: q @ W + b


def linear_probe(x, y, num_classes, val=None):
    if val is None:
        return {"C": 1.0}, logistic_regression(x, y, num_classes, 1.0)
    return select([({"C": C}, logistic_regression(x, y, num_classes, C)) for C in PROBE_C], *val)


def gda(x, y, num_classes, val):
    """Gaussian discriminant analysis with a shared covariance shrunk toward the isotropic matrix."""
    D = x.shape[1]
    mu = torch.zeros(num_classes, D, device=x.device).index_add_(0, y, x) / torch.bincount(y, minlength=num_classes)[:, None]
    if len(x) == num_classes:                                   # one shot: no within-class covariance
        cov = torch.eye(D, device=x.device)
    else:
        centered = x - mu[y]
        cov = centered.T @ centered / (len(x) - num_classes)

    def fit(lam):
        P = torch.linalg.inv((1 - lam) * cov + lam * cov.trace() / D * torch.eye(D, device=x.device))
        A = mu @ P
        bias = 0.5 * (A * mu).sum(1)
        return lambda q: q @ A.T - bias
    return select([({"shrinkage": lam}, fit(lam)) for lam in GDA_SHRINK], *val)


def prior_mixture(probe, names, alpha, scale):
    """The probe's log-posterior mixed with that of the aligned class names. Nothing else is trained."""
    return lambda q: (1 - alpha) * F.log_softmax(probe(q), 1) + alpha * F.log_softmax(scale * q @ names.T, 1)


def cross_modal_probe(x, y, names, val=None):
    """Linear probe on the support plus the aligned class names, one extra sample of weight w per class (Lin et al., 2023)."""
    C_ = len(names)
    xx, yy = torch.cat([x, names]), torch.cat([y, torch.arange(C_, device=y.device)])

    def fit(w, C):
        weights = torch.cat([torch.ones(len(y), device=x.device), torch.full((C_,), float(w), device=x.device)])
        return logistic_regression(xx, yy, C_, C, weights)
    if val is None:
        return {"w": 1, "C": 1.0}, fit(1, 1.0)
    grid = [(w, C) for w in reversed(CROSS_W) for C in reversed(CROSS_C)]
    return select([({"w": w, "C": C}, fit(w, C)) for w, C in grid], *val)


def tip_adapter(x, y, names, scale, val):
    """Tip-Adapter's cache on top of the aligned-name score, no fine-tuning (Zhang et al., 2022)."""
    onehot = F.one_hot(y, len(names)).float()
    affinity = lambda q, beta: torch.cat([torch.exp(-beta * (1 - b @ x.T)) @ onehot for b in q.split(4096)])
    xv, yv = val
    prior, best = scale * xv @ names.T, None
    for beta in TIP_BETA:
        cache = affinity(xv, beta)
        for a in TIP_ALPHA:
            best = max(best or (-1,), (accuracy(prior + a * cache, yv), a, beta))
    _, a, beta = best
    return {"alpha": a, "beta": beta}, lambda q: scale * q @ names.T + a * affinity(q, beta)


def lfa(x, y, text, seed=0, betas=25, folds=3, steps=200, batch=0.75, lr=5e-4, wd=5e-4, neighbours=3, margin_scale=4.0,
        noise=0.035, dropout=0.05):
    """Linear feature alignment (Ouali et al., 2023), re-implemented from the paper and its released settings.

    A Procrustes map from image features to class text on all image-text pairs, shrunk toward the identity by a
    cross-validated beta and refined with an adaptive re-ranking loss. Features of another dimension than the text are
    first reduced by a fixed Gaussian random projection.
    """
    g = torch.Generator(x.device).manual_seed(seed)
    d = text.shape[1]
    if x.shape[1] != d:
        R = torch.randn(x.shape[1], d, generator=g, device=x.device) / d ** 0.5
        project = lambda q: normalize(q @ R)
    else:
        project = lambda q: q
    z, eye = project(x), torch.eye(d, device=x.device)

    def initial(z_, y_, beta):
        U, _, Vh = torch.linalg.svd(z_.T @ text[y_])
        W = U @ Vh
        return W - beta * (W - eye)

    folds_ = [torch.randperm(len(z), generator=g, device=x.device) for _ in range(folds)]
    n = int(0.8 * len(z))
    fits = [(initial(z[p[:n]], y[p[:n]], 0.0), p[n:]) for p in folds_]
    score = lambda b: sum(accuracy(normalize(z[v] @ (W - b * (W - eye))) @ text.T, y[v]) for W, v in fits)
    beta = max(torch.linspace(0, 1, betas).tolist(), key=score)

    W = initial(z, y, beta).requires_grad_()
    opt = torch.optim.AdamW([W], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-7)
    coin = lambda: torch.rand((), generator=g, device=x.device).item() > 0.5
    for _ in range(steps):
        idx = torch.randperm(len(z), generator=g, device=x.device)[:int(batch * len(z))]
        q, t = z[idx], text[y[idx]]
        if coin():
            q = q + noise * torch.randn(q.shape, generator=g, device=x.device)
        if coin():
            q = F.dropout(q, dropout)
        q = normalize(q @ W)
        dist, near = torch.cdist(q, text).topk(neighbours, largest=False)
        margin = (1 - (text[near] * t[:, None]).sum(-1)) / margin_scale
        loss = ((q - t).norm(dim=1, keepdim=True) + margin - dist).clamp_min(0).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    W = W.detach()
    return {"beta": beta}, lambda q: normalize(project(q) @ W) @ text.T
