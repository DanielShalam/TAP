# TAP: boost DINO's few-shot accuracy with class names

**Adapt Part of the Way: Class Text as a Prior for Few-Shot Self-Supervised Vision Models** (ICLR 2027)<br>
Daniel Shalam and Simon Korman<br>
[Paper (arXiv)](https://arxiv.org/abs/2612.48575)

Self-supervised vision models such as DINOv3 have excellent features but no text encoder, so few-shot classifiers built on them
ignore something you always have: **the names of the classes**. TAP (Text-Anchored Partial transport) puts the names to work.
With one image per class, it lifts frozen DINOv3 features from **47.5% to 57.4%** on ImageNet, **10 points above a linear
probe**.

| frozen DINOv3-B/16 | method | 1 shot | 2 shots | 4 shots | 8 shots | 16 shots |
|---|---|---:|---:|---:|---:|---:|
| **ImageNet** | Linear probe | 47.5 | 59.1 | 67.6 | 72.6 | 75.9 |
| | **TAP** | **57.4** | **65.3** | **70.6** | **74.3** | **76.9** |
| | *gain* | **+10.0** | **+6.2** | **+3.0** | **+1.7** | **+1.0** |
| **ImageNet shifts** (V2, Sketch, A, R) | Linear probe | 40.0 | 48.3 | 53.9 | 57.8 | 59.9 |
| | **TAP** | **49.4** | **54.6** | **58.0** | **60.4** | **61.9** |
| | *gain* | **+9.4** | **+6.3** | **+4.1** | **+2.6** | **+2.0** |
| **Mean of 11 datasets** | Linear probe | 60.0 | 70.0 | 78.1 | 82.8 | 85.8 |
| | **TAP** | **64.6** | **72.8** | **79.2** | **83.1** | **86.0** |
| | *gain* | **+4.6** | **+2.9** | **+1.2** | **+0.3** | **+0.2** |

Top-1 accuracy (%), 3 seeds. Gains are computed before rounding. The probe tunes its regularization on extra labeled images; TAP uses only the support images.

- **Any text encoder.** The names can come from CLIP, SigLIP2 or a text-only model such as Qwen3-Embedding. It does not have to
  be trained with the vision model.
- **Frozen encoders, no tuning.** Only a small map on cached features is trained, in about 20 s for 16-shot ImageNet on one A100.
- **Not only DINOv3-B.** At one shot TAP also beats the probe on ImageNet with DINOv3-L (+7.5), CAPI-L (+5.8) and DINOv2-L (+4.1).

## How it works

![TAP: align the class names, learn a residual map, move part of the way](figs/method.png)

1. **Align.** An orthogonal map, in closed form, takes the class-name embeddings into the visual space.
2. **Learn.** A small residual map is trained to carry each support image to its aligned class name.
3. **Move part of the way.** At inference the query moves a fraction τ toward the map's output, and each class name moves the
   remaining 1 − τ toward the mean of its support images. Two scalars control this, and both are set from the support alone.

## Quick start

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DanielShalam/TAP/blob/main/demo/quickstart.ipynb)
The [notebook](demo/quickstart.ipynb) compares TAP with a linear probe on 37 pet breeds in a few minutes.

```bash
pip install git+https://github.com/DanielShalam/TAP
```

```python
from tap_fewshot import TAPClassifier

clf = TAPClassifier("dinov2-b").fit(images, labels, class_names)      # paths or PIL images, a few per class
clf.predict(new_images)                                               # class names; clf.scores(...) gives probabilities
clf.save("classifier.pt")                                             # and TAPClassifier.load("classifier.pt")
```

**From the command line**, with one folder of images per class, named after the class (clone the repository first):

```bash
python scripts/custom.py --train my_data/train --test my_data/test --image-encoder dinov2-b --save classifier.pt
python scripts/custom.py --load classifier.pt --test more_images
```

The predictions go to `predictions.csv`. If the test images are in class folders too, it also prints the accuracy, next to that of a
linear probe.

**Adapt it**

- **Class names** are what TAP learns from, so make them clear, and say what they are: `templates=["a photo of a {}, a type of bird."]`
  (`--template` on the command line).
- **Image encoder:** `dinov3-b` (default), `dinov3-s`, `dinov3-l`, `dinov2-b`, `dinov2-l`, `capi-l`, or the Hugging Face id of any ViT
  with a CLS token, such as `facebook/dino-vitb16`. DINOv3 is gated: accept the licence on its
  [model page](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) and run `hf auth login` once. CAPI also needs
  `pip install einops jaxtyping omegaconf rich`.
- **Text encoder:** `clip-b` (default), `siglip2-b`, `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b` or `mini-gte`.
- **Your own features**, from any model: `clf.fit_features(x, labels, class_names)` and `clf.predict_features(x)` never load an image
  encoder. Pass features of augmented views as `views=` if you can: without them TAP loses 0.7 to 0.9 points on the 11-dataset
  mean, and with 4 views instead of 32 about 0.3. `text=` takes your own class-name embeddings.
- **Inside your code**, the method takes five calls:

```python
from tap_fewshot import TAP, align_names, class_means
from tap_fewshot.train import recipe, train_map

means = class_means(x, y, num_classes)              # x: normalized support features [N, D], y: labels
names = align_names(text, means)                    # text: class-name embeddings [C, D_text]
fmap = train_map(views, y, names, **recipe("ImageNet", shots))      # views: features of augmented views [N, V, D]
prediction = TAP(names, means, fmap, shots)(query).argmax(1)
```

The rest of this page reproduces the paper, from a clone:

```bash
git clone https://github.com/DanielShalam/TAP && cd TAP && pip install -e ".[dev]"
```

## Data

**Download:** follow [CoOp's dataset instructions](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md), which link every
dataset used here.

Put the images in one folder with the layout below, which is CoOp's. Only the images are needed: the class names and the support,
validation and test lists used in the paper are in `splits/`.

```
datasets/
  imagenet/{train,val}/n01440764/*.JPEG            original file names, both sets in class folders
  imagenetv2/imagenetv2-matched-frequency-format-val/0/*
  imagenet-sketch/images/n01440764/*
  imagenet-adversarial/imagenet-a/n01498041/*
  imagenet-rendition/imagenet-r/n01443537/*
  caltech-101/101_ObjectCategories/     dtd/images/             eurosat/2750/
  fgvc_aircraft/images/                 food-101/images/        oxford_flowers/jpg/
  oxford_pets/images/                   sun397/SUN397/          ucf101/UCF-101-midframes/
  stanford_cars/{cars_train,cars_test}/
```

## Reproduce the paper

Encode the images once, then train and evaluate from the cached features. Training then takes about 20 s for 16-shot ImageNet on
one A100, and less for the other datasets.

```bash
# 1- and 16-shot ImageNet and its four shifts, one seed
python scripts/extract_features.py --data /path/to/datasets --datasets ImageNet --shots 1 16 --seeds 42
python scripts/run.py --datasets ImageNet --shots 1 16 --seeds 42

# everything: 11 datasets, 5 shot counts, 3 seeds, all baselines
python scripts/extract_features.py --data /path/to/datasets
python scripts/run.py --baselines
python scripts/summarize.py results/main
```

Finished files are skipped, so both scripts can be interrupted, or split over GPUs with `--datasets`, `--shots` and `--seeds`.

These are the numbers this code gives (3 seeds). Rows marked (val) choose hyperparameters on min(K, 4) extra labeled images per
class; the others use only the K support images.

**Mean over the 11 datasets**

| method | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|
| Linear probe (val) | 60.03 | 69.96 | 78.07 | 82.81 | 85.78 |
| Cross-modal probe (val) | 62.59 | 71.80 | 78.56 | 82.90 | 85.89 |
| Procrustes only | 62.90 | 69.55 | 74.83 | 77.64 | 79.42 |
| Names only | 63.09 | 70.32 | 76.36 | 79.64 | 81.72 |
| TAP | 64.64 | 72.84 | 79.24 | 83.09 | 86.02 |
| TAP (val) | 64.37 | 72.89 | 79.58 | 83.40 | 86.07 |
| TAP + cross-modal probe (val) | 64.54 | 72.96 | 79.74 | 83.62 | 86.45 |

**ImageNet**

| method | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|
| Linear probe (val) | 47.46 | 59.05 | 67.57 | 72.63 | 75.91 |
| Cross-modal probe (val) | 55.95 | 64.98 | 70.74 | 74.05 | 76.46 |
| Procrustes only | 54.92 | 61.57 | 65.72 | 68.15 | 69.23 |
| Names only | 55.51 | 63.70 | 69.62 | 73.19 | 75.11 |
| TAP | 57.44 | 65.28 | 70.59 | 74.29 | 76.92 |
| TAP (val) | 57.60 | 65.03 | 70.96 | 74.37 | 76.93 |
| TAP + cross-modal probe (val) | 57.63 | 65.29 | 71.23 | 74.55 | 77.18 |

**Mean over ImageNet-V2, -Sketch, -A and -R**, adapted on ImageNet only

| method | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|
| Linear probe (val) | 40.00 | 48.32 | 53.89 | 57.83 | 59.90 |
| Cross-modal probe (val) | 46.64 | 53.88 | 58.05 | 60.37 | 61.33 |
| Procrustes only | 47.12 | 52.19 | 55.45 | 57.31 | 58.07 |
| Names only | 48.13 | 54.24 | 58.53 | 61.46 | 63.00 |
| TAP | 49.36 | 54.57 | 57.96 | 60.44 | 61.92 |
| TAP (val) | 49.29 | 54.84 | 58.50 | 60.70 | 62.11 |
| TAP + cross-modal probe (val) | 49.39 | 55.11 | 58.96 | 61.11 | 62.73 |

Runs with other random numbers differ by about 0.1 points in the 11-dataset mean of TAP. LFA depends on a random projection and
varies by about one point between draws at one shot.

### Ablations

| paper | command |
|---|---|
| training objective | `run.py --objective cross-entropy` (or `flow-geodesic`, `flow-linear`) |
| size of the map | `run.py --width 2560`, `run.py --depth 0` (linear map) |
| training length | `run.py --epochs 10` |
| regression onto class means | `run.py --target means` |
| shuffled names, random alignment | `run.py --shuffle-names`, `run.py --random-alignment` |
| text encoders | `run.py --text-encoder siglip2-b` (or `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`, `mini-gte`) |
| image encoders | `extract_features.py --encoder dinov3-l` (or `dinov2-l`, `capi-l`), then `run.py --image-encoder dinov3-l` |
| linear probes on CLIP and other encoders | `extract_features.py --encoder clip-b16 --datasets ImageNet --shots 16 --views 1` (or `clip-b32`, `clip-l14`, `dinov3-s`), then `run.py --image-encoder clip-b16 --datasets ImageNet --shots 16 --baselines` |
| accuracy against τ, decomposition, interpolation, grid of separate fractions, cap on α, probe on the map's endpoints | `analyze_transport.py results/main --grid --probe` |
| agreement between class names and images | `analyze_names.py` |
| cost | `benchmark_cost.py` |
| result figures | `figs/plot_results.py` (`frontier`, `tau`, `grid`, `neighbours`) |
| Fig. 1 | `export_teaser.py results/main`, then `figs/teaser/make_teaser_tap.py` |

Give each `run.py` variant its own folder, for example `--datasets ImageNet --shots 16 --out results/width2560`.

## CLIP text features need QuickGELU

OpenAI trained CLIP with the QuickGELU activation. `open_clip.create_model("ViT-B-16", pretrained="openai")` builds a standard GELU
instead and only prints a warning, which gives weaker text features. This code passes `force_quick_gelu=True`. Do the same if you
compute the class-name embeddings yourself.

## Files

```
tap_fewshot/
          classifier.py  TAPClassifier: images or features in, class names out
          geometry.py    slerp, Procrustes, class means
          maps.py        the residual map, and the flow controls
          method.py      partial transport and the schedule
          train.py       training from cached views
          encoders.py    image and text encoders, prompts
          baselines.py   linear probe, GDA, Tip-Adapter, cross-modal probe, LFA, prior mixture
          data.py, features.py, task.py      splits, feature cache, one few-shot task
scripts/  custom.py (your own images), extract_features.py, run.py, summarize.py, analyze_transport.py, analyze_names.py,
          benchmark_cost.py, export_teaser.py
figs/     plot_results.py, teaser/make_teaser_tap.py
splits/   support, validation and test lists
tests/    python -m pytest            (CPU, no downloads)
demo/     quickstart.ipynb
```

## Citation

```bibtex
@inproceedings{shalam2027adapt,
  title     = {Adapt Part of the Way: Class Text as a Prior for Few-Shot Self-Supervised Vision Models},
  author    = {Shalam, Daniel and Korman, Simon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2612.48575},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2612.48575}
}
```

The dataset protocol, prompts and class names follow [CoOp](https://github.com/KaiyangZhou/CoOp). The residual map follows
[RCG](https://github.com/LTH14/rcg).

## License

MIT, see [LICENSE](LICENSE). The datasets and the pretrained encoders keep their own licenses.
