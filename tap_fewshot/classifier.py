"""TAP from images or features to predictions, for your own data."""
import torch

from . import features
from .encoders import ImageEncoder, embed_classnames
from .geometry import class_means, normalize
from .maps import ResidualMap
from .method import TAP, align_names
from .train import recipe, train_map


class TAPClassifier:
    """Few-shot classifier on frozen encoders.

        clf = TAPClassifier("dinov2-b").fit(images, labels, class_names)
        clf.predict(new_images)                          # list of class names

    images: file paths or PIL images; labels: class indices or class names. With features of your own, use `fit_features` and
    `predict_features` instead; the image encoder is then never loaded.

    image_encoder: a name in `encoders.IMAGE_ENCODERS` or the Hugging Face id of a ViT with a CLS token.
    templates: prompts for the class names, e.g. ["a photo of a {}, a type of bird."].
    views: augmented views of each training image. epochs: the paper uses 200, and 50 on ImageNet.
    """

    def __init__(self, image_encoder="dinov3-b", text_encoder="clip-b", templates=("a photo of a {}.",), views=32, epochs=200,
                 seed=0, batch_size=256, workers=8, device=None):
        self.image_encoder, self.text_encoder, self.templates = image_encoder, text_encoder, list(templates)
        self.views, self.epochs, self.seed, self.batch_size, self.workers = views, epochs, seed, batch_size, workers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = self.tap = self.class_names = None

    def encode(self, images, views=0):
        """Features of the images, [N, D], or [N, 1 + views, D] with the clean view first."""
        if self.encoder is None:
            self.encoder = ImageEncoder(self.image_encoder).to(self.device)
        out = features.extract(self.encoder, [(image, 0) for image in images], "", views, self.seed, self.batch_size, self.workers,
                               self.device)
        return normalize(out["feats"].to(self.device))

    def fit(self, images, labels, class_names):
        feats = self.encode(images, self.views)
        return self.fit_features(feats[:, 0], labels, class_names, views=feats[:, 1:] if self.views else None)

    def fit_features(self, x, labels, class_names, views=None, text=None):
        """x: [N, D] image features. views: [N, V, D] features of augmented views, optional but better. text: [C, D_text]
        embeddings of the class names, by default computed with the text encoder."""
        self.class_names, C = list(class_names), len(class_names)
        index = {name: i for i, name in enumerate(self.class_names)}
        y = torch.tensor([index[v] if isinstance(v, str) else int(v) for v in labels], device=self.device)
        x = normalize(torch.as_tensor(x).to(self.device))
        if len(y) != len(x) or not (torch.bincount(y, minlength=C) > 0).all():
            raise ValueError("fit needs one label per image and at least one image of every class")
        views = x[:, None] if views is None else normalize(torch.as_tensor(views).to(self.device))
        scale = 100.0
        if text is None:
            text, scale = embed_classnames(self.text_encoder, self.templates, self.class_names, self.device)
        shots, means = len(x) / C, class_means(x, y, C)                    # unequal classes: K is their mean size
        names = align_names(torch.as_tensor(text).to(self.device), means)
        fmap = train_map(views, y, names, scale=scale, seed=self.seed, **{**recipe(None, shots), "epochs": self.epochs})
        self.tap = TAP(names, means, fmap, shots, scale=scale)
        return self

    def scores_features(self, x):
        """Class probabilities [N, C]."""
        if self.tap is None:
            raise RuntimeError("call fit first, or load a saved classifier")
        return self.tap(normalize(torch.as_tensor(x).to(self.device))).softmax(1)

    def scores(self, images):
        return self.scores_features(self.encode(images))

    def predict_features(self, x):
        return [self.class_names[c] for c in self.scores_features(x).argmax(1).tolist()]

    def predict(self, images):
        return self.predict_features(self.encode(images))

    def save(self, file):
        """Everything but the frozen encoders."""
        config = {n: getattr(self, n) for n in ("image_encoder", "text_encoder", "templates", "views", "epochs", "seed")}
        torch.save({"config": config, "class_names": self.class_names, "names": self.tap.names.cpu(), "means": self.tap.means.cpu(),
                    "map": {k: v.cpu() for k, v in self.tap.fmap.state_dict().items()},
                    "alpha": self.tap.alpha, "tau": self.tap.tau, "scale": self.tap.scale}, file)

    @classmethod
    def load(cls, file, **kwargs):
        """kwargs: device, batch_size, workers."""
        d = torch.load(file, map_location="cpu", weights_only=True)
        self = cls(**d["config"], **kwargs)
        fmap = ResidualMap(d["means"].shape[1])
        fmap.load_state_dict(d["map"])
        self.class_names = d["class_names"]
        self.tap = TAP(d["names"].to(self.device), d["means"].to(self.device), fmap.to(self.device).eval().requires_grad_(False),
                       shots=1, alpha=d["alpha"], tau=d["tau"], scale=d["scale"])
        return self
