"""Step 2: training the map on cached augmented views of the support images."""
import torch
import torch.nn.functional as F

from .maps import FlowMap, ResidualMap

OBJECTIVES = ("regression", "cross-entropy", "flow-geodesic", "flow-linear")


def recipe(dataset, shots, objective="regression"):
    """The paper's hyperparameters."""
    return {"epochs": 50 if dataset == "ImageNet" else 200, "batch_size": 32 if shots <= 4 else 128,
            "lr": 5e-5 if objective.startswith("flow") else 2e-4, "weight_decay": 1e-3}


def train_map(views, labels, targets, *, epochs, batch_size, lr, weight_decay, width=1536, depth=2, objective="regression",
              scale=100.0, seed=0):
    """views: [N, V, D] unit features, V augmented views of each support image; targets: [C, D] unit vectors (aligned names).

    Every epoch visits each support image once, with one random view.
    """
    torch.manual_seed(seed)
    device, (N, V, D) = views.device, views.shape
    if objective.startswith("flow"):
        fmap = FlowMap(D, width, depth, geodesic=objective == "flow-geodesic").to(device)
    else:
        fmap = ResidualMap(D, width, depth).to(device)
    opt = torch.optim.AdamW(fmap.parameters(), lr=lr, weight_decay=weight_decay, fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    steps = max(1, N // batch_size)                        # incomplete last batch dropped, unless it is the only one
    fmap.train()
    for _ in range(epochs):
        order, view = torch.randperm(N, device=device), torch.randint(V, (N,), device=device)
        for i in range(steps):
            idx = order[i * batch_size:(i + 1) * batch_size]
            x, y = views[idx, view[idx]].float(), labels[idx]
            x = F.normalize(x, dim=-1)
            if objective == "regression":
                loss = (fmap(x) - targets[y]).pow(2).mean()          # = (2 / D) (1 - cos)
            elif objective == "cross-entropy":
                loss = F.cross_entropy(scale * fmap(x) @ targets.T, y)
            else:
                loss = fmap.loss(x, targets[y])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return fmap.eval().requires_grad_(False)
