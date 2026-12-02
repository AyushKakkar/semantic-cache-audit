import pandas as pd

from stage4.data import clean, drop_leaked, make_edits, norm, split_by_component


def test_norm_catches_case_and_spacing():
    assert norm("  How do I  learn Python? ") == norm("how do i learn python?")


def test_clean_drops_empty_and_missing():
    df = pd.DataFrame({"a": ["q1", "", None, "q4"], "b": ["x", "y", "z", " "], "label": [1, 0, 0, 1]})
    assert list(clean(df).a) == ["q1"]


def test_drop_leaked_uses_normalised_text():
    df = pd.DataFrame({"a": ["What IS AI?", "Fine q"], "b": ["other", "ok"], "label": [0, 1]})
    assert len(drop_leaked(df, {norm("what is ai?")})) == 1


def test_split_by_component_shares_no_question():
    df = pd.DataFrame({"a": list("abcdefgh") * 3, "b": list("bcdefgha") * 3, "label": [1] * 24})
    df2 = pd.DataFrame({"a": [f"q{i}" for i in range(200)], "b": [f"r{i}" for i in range(200)], "label": [0] * 200})
    rest, held = split_by_component(pd.concat([df, df2]), 0.1)
    qs = lambda d: set(map(norm, d.a)) | set(map(norm, d.b))
    assert not (qs(rest) & qs(held)) and len(held) > 0


def test_make_edits_excludes_types_and_labels_correctly():
    qs = ["How do I lose 10 kg in 2 months?", "Why is Python better than Java?",
          "What is the best way to travel from Delhi to Mumbai?"] * 50
    e = make_edits(qs, 60, exclude=frozenset({"role_swap", "antonym"}))
    assert not set(e.type) & {"role_swap", "antonym"}
    assert set(e[e.type.str.startswith("ctrl_")].label) <= {1} and set(e[~e.type.str.startswith("ctrl_")].label) <= {0}
