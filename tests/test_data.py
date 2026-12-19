from src.data import label_names, load_splits


def test_splits_have_all_77_intents_and_no_overlap():
    s = load_splits()
    assert len(label_names()) == 77
    assert label_names() == sorted(label_names())
    for name in ("train", "val", "test"):
        assert s[name]["label"].nunique() == 77
    assert len(s["train"]) + len(s["val"]) == 10003
    assert len(s["test"]) == 3080
