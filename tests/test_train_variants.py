from stage4_train import VARIANTS


def test_heldout_excludes_edits_all():
    assert VARIANTS["heldout"] == ["qqp_train", "paws_train", "edits_heldout"]
    assert "edits_all" not in VARIANTS["heldout"]


def test_main_uses_edits_all_not_heldout():
    assert "edits_all" in VARIANTS["main"]
    assert "edits_heldout" not in VARIANTS["main"]
