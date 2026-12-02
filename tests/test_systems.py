import numpy as np
import pandas as pd

from stage4.features import features
from stage4.systems import FLOOR, WordFilter, score_pairs


def test_floor_rejects_all_systems():
    for s in ["cosine", "guard"]:
        assert np.isneginf(score_pairs(s, ["a"], ["b"], np.array([0.5]))).all()


def test_guard_rejects_number_change():
    assert np.isneginf(score_pairs("guard", ["top 10 films"], ["top 100 films"], np.array([.95])))[0]


def test_features_detect_slot_changes():
    assert features("Why is it hot?", "Why isn't it hot?")[2] == 1
    assert features("How do I learn Python?", "How can I learn Python?").sum() == 0


def test_features_name_order():
    assert features("Is Alice taller than Bob?", "Is Bob taller than Alice?")[4] == 1
    assert features("Difference between Alice and Bob?", "Difference between Bob and Alice?")[4] == 0


def test_wordfilter_fit_and_floor():
    df = pd.DataFrame({
        "a": ["top 10 films", "how to learn python", "top 5 books", "best way to cook rice"] * 5,
        "b": ["top 100 films", "how can i learn python", "top 50 books", "best way to cook rice well"] * 5,
        "label": [0, 1, 0, 1] * 5,
        "cos": [.95, .9, .92, .85] * 5,
    })
    wf = WordFilter().fit(df)
    s = wf.score(["top 10 films", "how to learn python", "x"], ["top 100 films", "how can i learn python", "y"],
                 np.array([.95, .9, .5]))
    assert s[1] > s[0] and np.isneginf(s[2]) and 0 <= s[0] <= 1
    assert score_pairs("wordfilter", ["top 10 films"], ["top 100 films"], np.array([.95]), wordfilter=wf).shape == (1,)


def test_verifier_scores_in_unit_interval(tiny_model_path):
    s = score_pairs("verifier", ["q"], ["q"], np.array([.99]), tiny_model_path)
    assert 0 <= s[0] <= 1
    assert np.isneginf(score_pairs("verifier", ["q"], ["q"], np.array([.5]), tiny_model_path)[0])


def test_cross_encoder_applies_single_sigmoid():
    import pytest
    from stage4 import systems

    class Fake:
        def predict(self, pairs, **kw):
            return np.array([-2.0, 0.0, 2.0])

    systems._CE_CACHE["fake"] = Fake()
    try:
        s = score_pairs("verifier", ["a"] * 3, ["b"] * 3, np.array([.9, .9, .9]), "fake")
    finally:
        systems._CE_CACHE.pop("fake")
    assert s == pytest.approx([0.1192, 0.5, 0.8808], abs=1e-4)


def test_mixed_batch_positions():
    a = ["how to learn python", "how to learn python", "top 10 films"]
    b = ["how can i learn python", "how can i learn python", "top 100 films"]
    cos = np.array([.9, .5, .95])
    c = score_pairs("cosine", a, b, cos)
    assert c[0] == .9 and np.isneginf(c[1]) and c[2] == .95
    g = score_pairs("guard", a, b, cos)
    assert g[0] == .9 and np.isneginf(g[1]) and np.isneginf(g[2])


def test_invalid_args_raise():
    import pytest
    with pytest.raises(ValueError):
        score_pairs("nope", ["a"], ["b"], np.array([.1]))
    with pytest.raises(ValueError):
        score_pairs("wordfilter", ["a"], ["b"], np.array([.9]))
    with pytest.raises(ValueError):
        score_pairs("verifier", ["a"], ["b"], np.array([.9]))
