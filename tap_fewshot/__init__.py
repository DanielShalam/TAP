"""TAP: Text-Anchored Partial transport for few-shot adaptation of self-supervised vision encoders."""
from .classifier import TAPClassifier
from .geometry import class_means, normalize, procrustes, slerp
from .maps import ResidualMap
from .method import TAP, align_names, alignment_cosine, schedule

__all__ = ["TAP", "TAPClassifier", "ResidualMap", "align_names", "alignment_cosine", "class_means", "normalize", "procrustes", "schedule", "slerp"]
