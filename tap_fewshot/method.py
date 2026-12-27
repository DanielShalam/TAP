"""TAP at inference: partial transport of the query and of the class names, and the schedule that sets how far."""
import torch

from .geometry import normalize, procrustes, slerp

ALPHAS = [i / 10 for i in range(11)]
TAUS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def align_names(text, means):
    """Step 1. Class-name embeddings [C, D_text] mapped into the visual space by Procrustes on the class prototypes."""
    text = normalize(text)
    return normalize(text @ procrustes(text, means))


def alignment_cosine(names, means):
    """rho: mean cosine between each aligned class name and its class support mean."""
    return (names * means).sum(-1).mean().item()


def schedule(shots, rho):
    """The two inference scalars, from the support alone: alpha = min(0.6, 1/K), tau = rho + (1 - rho) alpha."""
    alpha = min(0.6, 1 / shots)
    return alpha, rho + (1 - rho) * alpha


class TAP:
    """Few-shot classifier built from aligned class names, class support means and a trained map.

    names, means: [C, D] unit vectors (`align_names`, `class_means`); fmap: a trained map from `tap_fewshot.maps`, or None for the
    training-free variant that moves only the names. (alpha, tau) default to the schedule.
    """

    def __init__(self, names, means, fmap, shots, alpha=None, tau=None, scale=100.0):
        self.names, self.means, self.fmap, self.scale = names, means, fmap, scale
        self.rho = alignment_cosine(names, means)
        a, t = schedule(shots, self.rho)
        self.alpha, self.tau = a if alpha is None else alpha, t if tau is None else tau

    @torch.inference_mode()
    def transport(self, x, tau):
        if self.fmap is None or tau == 0:
            return x
        return torch.cat([self.fmap.transport(b, tau) for b in x.split(4096)])

    def anchors(self, tau):
        """Class names moved the complementary fraction 1 - tau toward their support means."""
        return self.names if tau == 1 else slerp(self.names, self.means, 1 - tau)

    def scores(self, x, tau=None):
        """(transported score, aligned-name score), each [N, C]; the logits mix them with weight alpha on the second."""
        tau = self.tau if tau is None else tau
        return self.scale * self.transport(x, tau) @ self.anchors(tau).T, self.scale * x @ self.names.T

    def logits(self, x):
        moved, prior = self.scores(x)
        return (1 - self.alpha) * moved + self.alpha * prior

    __call__ = logits

    def validate(self, x, labels):
        """Select (alpha, tau) on labeled validation images instead of using the schedule."""
        best = None
        for tau in TAUS:
            moved, prior = self.scores(x, tau)
            for alpha in ALPHAS:
                correct = (((1 - alpha) * moved + alpha * prior).argmax(1) == labels).sum().item()
                if best is None or (correct, tau, alpha) > best:       # ties: larger tau, then larger alpha
                    best = (correct, tau, alpha)
        _, self.tau, self.alpha = best
        return self
