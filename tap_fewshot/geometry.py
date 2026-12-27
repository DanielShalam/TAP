"""Operations on the unit sphere and the closed-form orthogonal alignment."""
import torch
import torch.nn.functional as F


def normalize(x):
    return F.normalize(x.float(), dim=-1)


def slerp(a, b, t):
    """Point a fraction `t` of the way along the geodesic from `a` (t=0) to `b` (t=1). Rows are unit vectors."""
    cos = (a * b).sum(-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)
    angle = torch.acos(cos)
    return normalize(torch.sin((1 - t) * angle) * a + torch.sin(t * angle) * b)


def class_means(feats, labels, num_classes):
    """Normalized mean of the (normalized) features of each class, [C, D]."""
    sums = torch.zeros(num_classes, feats.shape[1], device=feats.device).index_add_(0, labels, feats.float())
    return normalize(sums)


def procrustes(source, target):
    """Orthogonal W minimizing ||source W - target||_F over paired rows; [D_source, D_target], semi-orthogonal if they differ."""
    U, _, Vh = torch.linalg.svd(source.double().T @ target.double(), full_matrices=False)
    W = U @ Vh
    if W.shape[0] == W.shape[1] and torch.det(W) < 0:      # equal dimensions: keep a proper rotation
        U[:, -1] = -U[:, -1]
        W = U @ Vh
    return W.float()
