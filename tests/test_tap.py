"""CPU tests, no downloads: python -m pytest"""
import pytest
import torch

from tap_fewshot import TAP, TAPClassifier, ResidualMap, align_names, class_means, normalize, procrustes, schedule, slerp
from tap_fewshot import baselines, data
from tap_fewshot.maps import FlowMap
from tap_fewshot.task import wrong_names
from tap_fewshot.train import OBJECTIVES, train_map


@pytest.fixture
def toy():
    """Ten classes whose names are a rotated, noisy copy of the class means, in fewer dimensions."""
    g = torch.Generator().manual_seed(0)
    C, K, D = 10, 4, 32
    centers = normalize(torch.randn(C, D, generator=g))
    y = torch.arange(C).repeat_interleave(K)
    draw = lambda labels: normalize(centers[labels] + 0.15 * torch.randn(len(labels), D, generator=g))
    text = normalize(centers @ torch.linalg.qr(torch.randn(D, 24, generator=g))[0])
    q = torch.arange(C).repeat_interleave(20)
    return {"x": draw(y), "y": y, "text": text, "q": draw(q), "qy": q, "C": C}


def test_slerp_endpoints_and_angle():
    a, b = normalize(torch.randn(5, 16)), normalize(torch.randn(5, 16))
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5) and torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)
    angle = lambda u, v: torch.acos((u * v).sum(-1))
    assert torch.allclose(angle(a, slerp(a, b, 0.3)), 0.3 * angle(a, b), atol=1e-3)


def test_procrustes_is_orthogonal_and_recovers_a_rotation():
    x, R = torch.randn(50, 12), torch.linalg.qr(torch.randn(12, 12))[0]
    R[:, 0] *= torch.sign(torch.det(R))
    assert torch.allclose(procrustes(x, x @ R), R, atol=1e-4)
    W = procrustes(torch.randn(50, 8), torch.randn(50, 12))
    assert torch.allclose(W @ W.T, torch.eye(8), atol=1e-5)


def test_schedule():
    assert schedule(1, 0.4) == (0.6, pytest.approx(0.76))
    assert schedule(16, 0.5) == (0.0625, pytest.approx(0.53125))


def test_untrained_maps_are_the_identity():
    x = normalize(torch.randn(6, 32))
    for fmap in (ResidualMap(32, 64), ResidualMap(32, depth=0), FlowMap(32, 64), FlowMap(32, 64, geodesic=False)):
        assert torch.allclose(fmap.transport(x, 0.5), x, atol=1e-3)


def test_parameter_count():
    assert sum(p.numel() for p in ResidualMap(768).parameters()) == pytest.approx(11.8e6, rel=0.01)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_training_improves_the_objective(toy, objective):
    means = class_means(toy["x"], toy["y"], toy["C"])
    names = align_names(toy["text"], means)
    fmap = train_map(toy["x"][:, None], toy["y"], names, epochs=60, batch_size=16, lr=2e-3, weight_decay=1e-3, width=64,
                     objective=objective, scale=10.0)
    if objective == "cross-entropy":
        loss = lambda z: torch.nn.functional.cross_entropy(10.0 * z @ names.T, toy["y"])
    else:                                                  # the others carry the image to its aligned class name
        loss = lambda z: 1 - (z * names[toy["y"]]).sum(-1).mean()
    assert loss(fmap.endpoint(toy["x"])) < 0.9 * loss(toy["x"])
    tap = TAP(names, means, fmap, shots=4)
    assert baselines.accuracy(tap(toy["q"]), toy["qy"]) > 80


def test_transport_endpoints(toy):
    means = class_means(toy["x"], toy["y"], toy["C"])
    names = align_names(toy["text"], means)
    tap = TAP(names, means, ResidualMap(32, 64), shots=4)
    assert torch.equal(tap.anchors(1.0), names) and torch.allclose(tap.anchors(0.0), means, atol=1e-5)
    assert baselines.accuracy(tap.validate(toy["q"], toy["qy"])(toy["q"]), toy["qy"]) >= baselines.accuracy(tap.scores(toy["q"], 0.0)[0], toy["qy"])


def test_baselines(toy):
    x, y, C, val = toy["x"], toy["y"], toy["C"], (toy["q"], toy["qy"])
    names = align_names(toy["text"], class_means(x, y, C))
    for _, f in (baselines.linear_probe(x, y, C, val), baselines.gda(x, y, C, val), baselines.cross_modal_probe(x, y, names),
                 baselines.tip_adapter(x, y, names, 100.0, val), baselines.lfa(x, y, toy["text"])):
        assert baselines.accuracy(f(toy["q"]), toy["qy"]) > 60


def test_probe_matches_scikit_learn(toy):
    linear_model = pytest.importorskip("sklearn.linear_model")
    f = baselines.logistic_regression(toy["x"], toy["y"], toy["C"], 10.0)
    ref = linear_model.LogisticRegression(C=10.0, max_iter=2000, tol=1e-8).fit(toy["x"].numpy(), toy["y"].numpy())
    assert torch.allclose(f(toy["q"]).softmax(1), torch.tensor(ref.predict_proba(toy["q"].numpy())).float(), atol=1e-3)


@pytest.mark.parametrize("with_views", [False, True])
def test_classifier_on_features(toy, tmp_path, with_views):
    names = [f"class {i}" for i in range(toy["C"])]
    clf = TAPClassifier(epochs=20, device="cpu")
    with pytest.raises(RuntimeError, match="fit"):
        clf.predict_features(toy["q"])
    clf.fit_features(toy["x"].numpy(), [names[i] for i in toy["y"]], names, views=toy["x"][:, None] if with_views else None, text=toy["text"])
    assert sum(p == names[i] for p, i in zip(clf.predict_features(toy["q"]), toy["qy"])) > 0.8 * len(toy["qy"])
    clf.save(tmp_path / "clf.pt")
    again = TAPClassifier.load(tmp_path / "clf.pt", device="cpu")
    assert again.class_names == names and torch.equal(again.scores_features(toy["q"]), clf.scores_features(toy["q"]))
    with pytest.raises(ValueError, match="every class"):
        clf.fit_features(toy["x"], toy["y"].clamp(max=8), names, text=toy["text"])


def test_pil_images_and_paths_give_the_same_views(tmp_path):
    from PIL import Image
    from tap_fewshot.encoders import IMAGENET_STATS, transforms
    image = Image.fromarray(torch.randint(255, (80, 60, 3), dtype=torch.uint8).numpy())
    image.save(tmp_path / "a.png")
    a, b = (data.Images([(i, 0)], "", *transforms(*IMAGENET_STATS), views=2)[0][0] for i in (image, str(tmp_path / "a.png")))
    assert a.shape == (3, 3, 224, 224) and torch.equal(a, b)


def test_class_folders(tmp_path):
    for f in ("cat/b.jpg", "cat/a.PNG", "cat/notes.txt", "golden_retriever/sub/c.jpeg", ".cache/x.jpg"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).touch()
    assert data.class_folders(tmp_path) == (["cat", "golden_retriever"],
                                            [("cat/a.PNG", 0), ("cat/b.jpg", 0), ("golden_retriever/sub/c.jpeg", 1)])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no images in empty"):
        data.class_folders(tmp_path)


def test_name_agreement():
    from scripts.analyze_names import agreement
    z = normalize(torch.randn(60, 16, generator=torch.Generator().manual_seed(0)))
    R = torch.linalg.qr(torch.randn(16, 16))[0]
    assert agreement(z, z @ R) == pytest.approx(1.0) and agreement(z, z[wrong_names(60)]) < 0.4
    assert (wrong_names(60) != torch.arange(60)).all()


@pytest.mark.parametrize("dataset", data.DATASETS)
def test_splits(dataset):
    C = len(data.classnames(dataset))
    test = {p for p, _ in data.split(dataset).get("test", [])}
    for k in data.SHOTS:
        for s in data.SEEDS:
            sup, val = data.support(dataset, k, s), data.validation(dataset, k, s)
            for items, n in ((sup, k), (val, min(k, 4))):
                assert torch.bincount(torch.tensor([y for _, y in items]), minlength=C).tolist() == [n] * C
            a, b = {p for p, _ in sup}, {p for p, _ in val}
            assert len(a) == len(sup) and not a & b and not (a | b) & test
