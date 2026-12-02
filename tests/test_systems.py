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
