"""Frozen image and text encoders, and the prompts that turn class names into text."""
import torch
import torch.nn as nn
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .geometry import normalize

IMAGE_ENCODERS = {                                 # any other name is taken as a Hugging Face model id
    "dinov3-b": ("hf", "facebook/dinov3-vitb16-pretrain-lvd1689m"),
    "dinov3-s": ("hf", "facebook/dinov3-vits16-pretrain-lvd1689m"),
    "dinov3-l": ("hf", "facebook/dinov3-vitl16-pretrain-lvd1689m"),
    "dinov2-b": ("hf", "facebook/dinov2-base"),
    "dinov2-l": ("hf", "facebook/dinov2-large"),
    "capi-l": ("capi", "capi_vitl14_lvd"),
    "clip-b32": ("clip", "ViT-B-32"),              # CLIP's image towers, for the comparison of linear probes
    "clip-b16": ("clip", "ViT-B-16"),
    "clip-l14": ("clip", "ViT-L-14"),
}
TEXT_ENCODERS = {
    "clip-b": ("open_clip", "ViT-B-16", "openai"),
    "siglip2-b": ("open_clip", "ViT-B-16-SigLIP2", "webli"),
    "qwen3-0.6b": ("hf", "Qwen/Qwen3-Embedding-0.6B", "last"),
    "qwen3-4b": ("hf", "Qwen/Qwen3-Embedding-4B", "last"),
    "qwen3-8b": ("hf", "Qwen/Qwen3-Embedding-8B", "last"),
    "mini-gte": ("hf", "prdev/mini-gte", "mean"),
}

# The seven templates CLIP's authors selected for ImageNet; the other datasets use the CoOp templates.
IMAGENET_TEMPLATES = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.",
                      "a {} in a video game.", "art of the {}.", "a photo of the small {}."]
TEMPLATES = {
    "ImageNet": IMAGENET_TEMPLATES,
    "Caltech101": ["a photo of a {}."], "DescribableTextures": ["{} texture."], "EuroSAT": ["a centered satellite photo of {}."],
    "FGVCAircraft": ["a photo of a {}, a type of aircraft."], "Food101": ["a photo of {}, a type of food."],
    "OxfordFlowers": ["a photo of a {}, a type of flower."], "OxfordPets": ["a photo of a {}, a type of pet."],
    "StanfordCars": ["a photo of a {}."], "SUN397": ["a photo of a {}."], "UCF101": ["a photo of a person doing {}."],
}


IMAGENET_STATS = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_STATS = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def transforms(mean, std, resize=256):
    """(evaluation, training) preprocessing."""
    bicubic, tail = InterpolationMode.BICUBIC, [T.ToTensor(), T.Normalize(mean, std)]
    return (T.Compose([T.Resize(resize, interpolation=bicubic), T.CenterCrop(224), *tail]),
            T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=bicubic), T.RandomHorizontalFlip(), *tail]))


class ImageEncoder(nn.Module):
    """Normalized global feature of each image: the CLS token, CAPI's own global representation, or CLIP's
    visual feature before the projection to its text space."""

    def __init__(self, name):
        super().__init__()
        self.source, model_id = IMAGE_ENCODERS.get(name, ("hf", name))
        stats, resize = (CLIP_STATS, 224) if self.source == "clip" else (IMAGENET_STATS, 256)
        if self.source == "clip":
            import open_clip
            self.model = open_clip.create_model(model_id, pretrained="openai", force_quick_gelu=True).visual
            self.model.proj = None
        elif self.source == "capi":
            self.model = torch.hub.load("facebookresearch/capi:main", model_id)
        else:
            from transformers import AutoImageProcessor, AutoModel
            try:
                self.model = AutoModel.from_pretrained(model_id)
            except OSError as e:
                if "gated" not in str(e):
                    raise
                raise RuntimeError(f"{model_id} needs a free access request: accept its licence at https://huggingface.co/{model_id} "
                                   "and run `hf auth login`. \"dinov2-b\" works without one.") from None
            if not any(n.endswith("cls_token") for n, _ in self.model.named_parameters()):
                raise ValueError(f"{model_id} has no CLS token to use as the image feature; compute the features yourself and "
                                 "use TAPClassifier.fit_features")
            if name not in IMAGE_ENCODERS:
                processor = AutoImageProcessor.from_pretrained(model_id)
                stats = processor.image_mean, processor.image_std
        self.eval_transform, self.train_transform = transforms(*stats, resize)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, images):
        if self.source == "capi":
            with torch.autocast(images.device.type, dtype=torch.bfloat16):
                feats, _, _ = self.model(images)
        elif self.source == "clip":
            feats = self.model(images)
        else:
            feats = self.model(pixel_values=images).last_hidden_state[:, 0]
        return normalize(feats)


def text_encoder(name, device):
    """(encode, logit scale): `encode` maps a list of strings to normalized embeddings."""
    source, model_id, option = TEXT_ENCODERS[name]
    if source == "open_clip":
        import open_clip
        # OpenAI's weights were trained with QuickGELU. Without this flag open_clip builds "ViT-B-16" with a standard GELU,
        # with only a warning, and the class-name embeddings get worse.
        model = open_clip.create_model(model_id, pretrained=option, force_quick_gelu=option == "openai").to(device).eval()
        tokenizer = open_clip.get_tokenizer(model_id)
        encode = lambda texts: normalize(model.encode_text(tokenizer(texts).to(device)))
        return encode, model.logit_scale.exp().item()

    from transformers import AutoModel, AutoTokenizer
    model, tokenizer = AutoModel.from_pretrained(model_id).float().to(device).eval(), AutoTokenizer.from_pretrained(model_id)

    def encode(texts):
        tokens = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
        hidden, mask = model(**tokens).last_hidden_state, tokens["attention_mask"]
        if option == "last":
            last = torch.arange(mask.shape[1], device=device).mul(mask).argmax(1)      # right- or left-padded
            return normalize(hidden[torch.arange(len(texts), device=device), last])
        return normalize((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))

    return encode, 100.0                       # no learned scale: use CLIP's


@torch.inference_mode()
def embed_classnames(name, templates, names, device, batch_size=256):
    """Class-name embeddings [C, D_text]: normalized mean over the prompt templates. Also returns the logit scale."""
    encode, scale = text_encoder(name, device)
    total = 0
    for template in templates:
        prompts = [template.format(n.replace("_", " ")) for n in names]
        total = total + torch.cat([encode(prompts[i:i + batch_size]) for i in range(0, len(prompts), batch_size)])
    return normalize(total / len(templates)), scale
