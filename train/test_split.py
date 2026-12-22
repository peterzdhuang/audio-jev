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
