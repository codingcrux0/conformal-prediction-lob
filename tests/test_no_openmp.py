"""Live mode must work on a computer where LightGBM cannot load (a Mac before `brew install libomp`)."""

import gzip
import json

import numpy as np
import pytest

import suretick.live as live
import suretick.models as models
from suretick.data.synthetic import generate, make_scenario
from suretick.live import LiveEngine, SavedModel, build_live_model, load_live_model, save_live_model
from suretick.models import make_model
from suretick.treemodel import TextBooster

lgb = pytest.importorskip("lightgbm")


def _trained(n_classes, nan=False, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(1500, 7))
    score = X[:, 0] + 0.5 * X[:, 1] + 0.2 * rng.normal(size=len(X))
    y = (
        np.digitize(score, np.linspace(-0.8, 0.8, n_classes - 1))
        if n_classes > 2
        else (score > 0).astype(int)
    )
    if nan:
        X[rng.random(X.shape) < 0.05] = np.nan
    return X, y


@pytest.mark.parametrize("n_classes,nan", [(3, False), (3, True), (2, False)])
def test_the_text_reader_gives_the_same_probabilities_as_lightgbm(n_classes, nan):
    X, y = _trained(n_classes, nan)
    params = {"n_estimators": 30, "learning_rate": 0.15, "verbose": -1, "min_child_samples": 5}
    booster = lgb.LGBMClassifier(**params).fit(X, y).booster_
    reader = TextBooster(booster.model_to_string())
    np.testing.assert_allclose(reader.predict(X), booster.predict(X), atol=1e-12)
    for i in (0, 7, 100):
        want = np.atleast_1d(booster.predict(X[i : i + 1])[0])
        np.testing.assert_allclose(reader.predict_row(X[i]), want, atol=1e-12)


def test_every_shipped_model_reads_the_same_with_and_without_lightgbm():
    rng = np.random.default_rng(1)
    for path in live.MODEL_DIR.glob("*.json.gz"):
        d = json.load(gzip.open(path, "rt"))["model"]
        if d["kind"] != "lightgbm":
            continue
        booster = lgb.Booster(model_str=d["booster"])
        n = booster.num_feature()
        X = rng.normal(size=(400, n)) * rng.choice([0.01, 1, 30], size=n)
        np.testing.assert_allclose(TextBooster(d["booster"]).predict(X), booster.predict(X), atol=1e-12)


def test_the_text_reader_refuses_models_it_cannot_read():
    X, y = _trained(3)
    text = lgb.LGBMClassifier(n_estimators=3, verbose=-1).fit(X, y).booster_.model_to_string()
    with pytest.raises(ValueError):
        TextBooster(text.replace("objective=multiclass", "objective=regression"))
    with pytest.raises(ValueError):
        TextBooster(text).predict(X[:, :3])  # too few features


def go_dark(monkeypatch):
    """From now on LightGBM cannot be loaded, as on a Mac without libomp."""

    def refuse():
        raise RuntimeError("LightGBM could not load its OpenMP library")

    monkeypatch.setattr(models, "load_lightgbm", refuse)
    monkeypatch.setattr(live, "load_lightgbm", refuse)
    models.lightgbm_ready.cache_clear()
    monkeypatch.setattr(live, "lightgbm_ready", models.lightgbm_ready)


@pytest.fixture(autouse=True)
def fresh_cache():
    models.lightgbm_ready.cache_clear()
    yield
    models.lightgbm_ready.cache_clear()


def test_a_saved_model_forecasts_without_lightgbm(monkeypatch):
    X, y = _trained(3)
    model = make_model("lightgbm").fit(X, y)
    art = json.loads(json.dumps(live.model_to_dict(model)))
    go_dark(monkeypatch)
    saved = SavedModel(art)
    assert isinstance(saved.booster, TextBooster)
    np.testing.assert_allclose(saved.predict_proba(X[:50]), model.predict_proba(X[:50]), atol=1e-9)
    np.testing.assert_allclose(saved.predict_row(X[3]), model.predict_proba(X[3:4])[0], atol=1e-9)


def test_the_live_engine_runs_and_says_once_that_retraining_is_off(tmp_path, monkeypatch):
    from test_live import FAST, sides

    book = generate(make_scenario("null", n_steps=9000), seed=5)
    book["time"] = np.arange(len(book))
    art = build_live_model(book, "testusdt", FAST, n_train=5000, n_cal=2000)
    save_live_model(art, tmp_path / "testusdt.json.gz")
    go_dark(monkeypatch)
    eng = LiveEngine.from_saved(load_live_model("testusdt", tmp_path), background=False)
    assert isinstance(eng.head["model"].booster, TextBooster)
    bp, bs, ap, as_ = sides(book)
    for t in range(1500):
        eng.step(bp[t], bs[t], ap[t], as_[t])
    s = eng.snapshot()  # probabilities are shown rounded to 4 places, so allow 1e-3 on their sum
    assert not s["learning"] and s["forecast"] is not None and abs(sum(s["forecast"]["probs"]) - 1) < 1e-3
    assert not eng._can_train(1500, "Retraining")  # a retrain was asked for: told once, never an error
    assert not eng._can_train(1600, "Retraining")
    notes = [e for e in eng.events if e["type"] == "note"]
    assert len(notes) == 1 and "brew install libomp" in notes[0]["text"]
    assert not [e for e in eng.events if e["type"] == "error"]
