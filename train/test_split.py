"""Checks two spec rules on the REAL saved split and step-1 sets
(spec, "How we split the big set"):
  - No person is in two groups.
  - Hidden words never appear in training.
Plus the spec's hidden-word counts: 250 for Tune; 500 others + wifi + billing for Test B.

Run:  uv run python -I -m pytest test_split.py   (after split.py and data.py)
"""

import csv
import gzip

import data


def groups():
    with gzip.open(data.SPLITS / "speaker_groups.csv.gz", "rt") as f:
        return {r["speaker"]: int(r["group"]) for r in csv.DictReader(f)}


def test_hidden_word_counts():
    tune = (data.SPLITS / "hidden_tune.txt").read_text().split()
    test_b = (data.SPLITS / "hidden_test_b.txt").read_text().split()
    assert len(set(tune)) == 250
    assert {"wifi", "billing"} <= set(test_b)
    assert len(set(test_b) - {"wifi", "billing"}) == 500
    assert not set(tune) & set(test_b)


def test_no_speaker_in_two_groups_and_no_hidden_word_in_training():
    g = groups()
    hidden = data.hidden_words()
    _, train_words, train_spk = data.load("train")
    _, tune_words, tune_spk = data.load("tune")
    assert {g[s] for s in train_spk} == {1}
    assert {g[s] for s in tune_spk} == {2}
    assert not set(train_spk) & set(tune_spk)
    assert not set(train_words) & hidden


def test_step2_sets_keep_groups_apart_and_hidden_words_out_of_training():
    import sets2
    g = groups()
    hidden = data.hidden_words()
    want_group = {"train": 1, "tune_known": 2, "tune_hidden": 2, "test_a": 3, "test_b": 3}
    speakers = {}
    for name, group in want_group.items():
        _, _, words, spk = sets2.load(name)
        assert {g[s] for s in spk} == {group}, name
        speakers.setdefault(group, set()).update(spk)
        if name in ("train", "tune_known", "test_a"):
            assert not set(words) & hidden, name
    assert not speakers[1] & speakers[2] and not speakers[1] & speakers[3] and not speakers[2] & speakers[3]
    _, _, sc_words, _ = sets2.load("sc_train")
    assert not set(sc_words) & hidden
    assert set(sets2.load("tune_hidden")[2]) <= set((data.SPLITS / "hidden_tune.txt").read_text().split())
    assert set(sets2.load("test_b")[2]) <= set((data.SPLITS / "hidden_test_b.txt").read_text().split())


def test_fresh_set_is_unused():
    """Fresh test set (step 3, Conformer round). Spec: never train or tune on a test set.
    Reads only the clip lists, never scores. fresh_a: speakers used nowhere before.
    fresh_b: words never trained, tuned or tested, from test-group speakers."""
    import fresh
    import sets2
    g = groups()
    used_spk, used_words = set(), set()
    for name in [*sets2.SETS, "sc_train", "sc_tune", "test_c"]:
        _, _, words, spk = sets2.load(name)
        used_spk |= set(spk)
        used_words |= set(words)
    lists = sets2.word_lists()
    for name in ["fresh_a", "fresh_b"]:
        with open(fresh.OUT / f"{name}.tsv") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        spk, words = {r["speaker"] for r in rows}, {r["word"] for r in rows}
        if name == "fresh_a":
            assert {g[s] for s in spk} <= {2, 3} and not spk & used_spk
            assert words <= set(lists["vocab"])
        else:
            assert {g[s] for s in spk} == {3}
            assert not words & (used_words | set(lists["vocab"]) | data.hidden_words())


def test_final_set_is_unused():
    """Final test set (accuracy round). Spec: never train or tune on a test set; no person in two groups.
    Reads only the clip lists, never scores. Every clip is new; speakers are test-group only; final_b words
    were never trained or tuned."""
    import final
    import sets2
    g = groups()
    used, lists = final.used_clips(), sets2.word_lists()
    for name in final.SETS:
        with open(final.OUT / f"{name}.tsv") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        words = {r["word"] for r in rows}
        assert not {r["clip"] for r in rows} & used
        assert {g[r["speaker"]] for r in rows} == {3}
        if name == "final_a":
            assert words <= set(lists["vocab"])
        else:
            assert not words & (set(lists["vocab"]) | set(lists["hidden_tune"]))
