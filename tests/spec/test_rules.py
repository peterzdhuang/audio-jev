"""Spec "Rules" tests for the Python score() interface.
DRAFT: awaiting owner review, not locked. Each test names the rule it checks.
Tests for (proposed) rules say so and stay unapproved until the owner agrees the rule.
"""

import csv
import random
from pathlib import Path

import pytest

from conftest import RATE, top, write_wav

KNOWN_WORDS = Path(__file__).parents[2] / "splits" / "known_words.tsv"


# Rule 1: any training-vocabulary word can be an option, with no new training.
def test_rule_01_any_vocab_word_is_an_option(score, silence):
    with KNOWN_WORDS.open() as f:
        vocab = [r["word"] for r in csv.DictReader(f, delimiter="\t")]
    words = random.Random(1).sample(vocab, 50)
    for i in range(0, 50, 10):  # lists of 10, as in "How we score it"
        options = words[i : i + 10]
        assert set(score(silence, options)) == set(options) | {"none"}


# Rule 2 (proposed): 2 to 20 options. (Too few is an error: see rule 6.)
def test_rule_02_proposed_two_to_twenty_options(score, silence):
    assert len(score(silence, ["wifi", "phone"])) == 3
    twenty = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
              "ten", "wifi", "billing", "phone", "yes", "no", "up", "down", "left",
              "right", "stop"]
    assert len(score(silence, twenty)) == 21


# Rule 4: WAV clips up to 2 seconds are taken. Rule 6: a clip too long is an error.
def test_rule_04_wav_up_to_two_seconds(score, tmp_path):
    ok = write_wav(tmp_path / "two.wav", [0] * (2 * RATE))
    assert set(score(ok, ["wifi", "phone"])) == {"wifi", "phone", "none"}
    too_long = write_wav(tmp_path / "long.wav", [0] * int(2.5 * RATE))
    with pytest.raises(Exception) as e:
        score(too_long, ["wifi", "phone"])
    assert str(e.value)  # a clear error, not a blank one


# Rule 5: capitals and dashes don't matter.
def test_rule_05_capitals_and_dashes(score, clip):
    wifi = clip("wifi")
    plain = score(wifi, ["wifi", "billing", "phone"])
    fancy = score(wifi, ["Wi-Fi", "billing", "phone"])
    assert sorted(plain.values()) == pytest.approx(sorted(fancy.values()), abs=1e-6)
    for key in ("billing", "phone", "none"):
        assert fancy[key] == pytest.approx(plain[key], abs=1e-6)
    with pytest.raises(Exception):  # so they are "the same option twice"
        score(wifi, ["wifi", "Wi-Fi", "phone"])


# Rule 6: bad input gets a clear error, never a guess.
@pytest.mark.parametrize("case", ["no_sound", "broken_file", "too_few", "none_at_all",
                                  "duplicate", "not_in_dictionary"])
def test_rule_06_bad_input_is_a_clear_error(score, silence, tmp_path, case):
    audio, options = silence, ["wifi", "billing", "phone"]
    if case == "no_sound":
        audio = write_wav(tmp_path / "empty.wav", [])
    elif case == "broken_file":
        audio = tmp_path / "broken.wav"
        audio.write_bytes(b"RIFF\x00\x00not really a wav file")
    elif case == "too_few":
        options = ["wifi"]
    elif case == "none_at_all":
        options = []
    elif case == "duplicate":
        options = ["wifi", "wifi", "phone"]
    elif case == "not_in_dictionary":
        options = ["wifi", "qzxqvbnk"]  # made-up string, not an English word
    with pytest.raises(Exception) as e:
        score(audio, options)
    assert str(e.value)


# Rules 7, 8, 9: a confidence for every option, `none` always added, all add up to 1.
@pytest.mark.parametrize("name", ["silence", "wifi"])
def test_rules_07_08_09_every_option_plus_none_summing_to_one(score, silence, clip, name):
    audio = silence if name == "silence" else clip("wifi")
    options = ["wifi", "billing", "phone"]
    result = score(audio, options)
    assert set(result) == set(options) | {"none"}
    assert all(0.0 <= v <= 1.0 for v in result.values())
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(v >= 0.9 for v in result.values()) <= 1  # two can't both get 90%


# Rule 10: changing the order of the options never changes the result.
def test_rule_10_order_does_not_matter(score, clip):
    wifi = clip("wifi")
    a = score(wifi, ["wifi", "billing", "phone"])
    b = score(wifi, ["phone", "wifi", "billing"])
    assert a.keys() == b.keys()
    for key in a:
        assert b[key] == pytest.approx(a[key], abs=1e-6)


# Rule 11: the same sound always gives the same output.
def test_rule_11_same_sound_same_output(score, clip):
    wifi = clip("wifi")
    options = ["wifi", "billing", "phone"]
    assert score(wifi, options) == score(wifi, options)


# Rule 12: silence and background noise give `none`.
@pytest.mark.parametrize("name", ["silence", "noise"])
def test_rule_12_silence_and_noise_give_none(score, silence, noise, name):
    audio = silence if name == "silence" else noise
    assert top(score(audio, ["wifi", "billing", "phone"])) == "none"
