"""Step 2 scores on the TUNE sets (spec, "How we score it"). Test A, B, C are not touched.

Run:  uv run python evaluate2.py [checkpoint]     (default: step 2 last checkpoint)

Every list has 10 options, and `none` is always added (spec rule 8), so each clip gets
11 confidences. "Right" = the right answer has the highest confidence:
  - lists WITH the right word: the right word must beat the 9 others AND `none`;
  - lists WITHOUT it (spec: "to test none, leave the right word out"): `none` must win.

Kinds of list (spec: "test two kinds of lists: random words, and words that sound alike"):
  random   the right word + 9 random words
  alike    the right word + its 9 nearest sound-alikes (words.py)
  none_*   the same, but the right word is swapped for one more distractor

Where distractors come from (default, owner to confirm):
  known words   from the training vocabulary
  hidden words  random: from the other hidden Tune words;
                alike: from vocabulary + hidden Tune words
  Speech Comm.  random: from the other 34 Speech Commands words
Homophones of the right word ("for"/"four") are never distractors.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

import sets2
from evaluate import bootstrap
from model import Matcher, phones_to_ids
from train import DEVICE, center, MAX_SHIFT
from words import WordTable, load_prons, sound_alikes

ROOT = Path(__file__).resolve().parents[2]
STEP2 = ROOT / "audio-decider-data" / "step2"
N_OPTIONS = 10
NONE = N_OPTIONS            # index of `none` in the 11 confidences


class Universe:
    """The words options can come from, with pronunciations, homophones and sound-alikes."""

    def __init__(self, words, prons, cache=None):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self.table = WordTable(words, prons)
        if cache and cache.exists():
            self.alikes = np.load(cache)
        else:
            self.alikes = sound_alikes(words, words, prons, k=N_OPTIONS)
            if cache:
                np.save(cache, self.alikes)
        self.homo = [set(h.tolist()) for h in self.table.homophones]


def make_lists(right, uni: Universe, kind: str, pool: np.ndarray, seed: int):
    """right [N] word indices -> options [N, 10], target [N] (0 = right word, 10 = none)."""
    rng = np.random.default_rng(seed)
    with_right = not kind.startswith("none_")
    options = np.empty((len(right), N_OPTIONS), dtype=np.int64)
    for c, r in enumerate(right):
        need = N_OPTIONS - 1 if with_right else N_OPTIONS
        if kind.endswith("alike"):
            others = list(uni.alikes[r][:need])
        else:
            others = []
            while len(others) < need:                  # draw a few extra, keep the valid ones
                for w in rng.choice(pool, min(len(pool), need + 4), replace=False):
                    if w not in uni.homo[r] and w not in others and len(others) < need:
                        others.append(w)
        options[c] = [r, *others] if with_right else others
    target = np.zeros(len(right), dtype=np.int64) if with_right else np.full(len(right), NONE)
    return options, target


@torch.no_grad()
def confidences(model, windows_fn, n, options, uni: Universe, batch=512):
    """-> [n, 11] confidences. windows_fn(i, j) gives the 1.5 s windows for clips i..j."""
    model.eval()
    w = model.word(phones_to_ids(uni.table.prons).to(DEVICE))          # [P, 128]
    out = []
    for i in range(0, n, batch):
        s = model.sound(model.spec(windows_fn(i, min(i + batch, n))))   # [b, 128]
        word_scores = uni.table.word_scores(s @ w.T)                    # [b, V]
        opts = torch.from_numpy(options[i:i + batch]).to(DEVICE)
        out.append(model.option_scores(s, word_scores, opts).softmax(-1).cpu())
    return torch.cat(out).numpy()


def clip_windows(audio, rows):
    """Clips placed in the middle of the 1.5 s window, no noise."""
    return lambda i, j: center(torch.from_numpy(np.array(audio[rows[i:j]])).to(DEVICE))


def noise_windows(noise_int16, step=12000):
    """Cut a long noise recording into 1.5 s windows (0.75 s apart), plus as many silent ones."""
    starts = np.arange(0, len(noise_int16) - MAX_SHIFT - 16000, step)
    wins = np.stack([noise_int16[s:s + 24000] for s in starts])
    silent = np.random.default_rng(0).normal(0, 3, wins.shape).astype(np.int16)   # near silence
    return np.concatenate([wins, silent])


def score(conf, target, speakers, words):
    right = (conf.argmax(1) == target).astype(float)
    lo, hi = bootstrap(right, np.asarray(speakers), np.asarray(words))
    return {"n": len(right), "right": round(right.mean(), 4), "ci95": [round(lo, 4), round(hi, 4)]}


def run_all(model, max_clips=None, seed=0):
    """All step 2 tune scores. max_clips: use a random part, for quick checks while training.
    -> (results dict, raw confidences for step 3)"""
    prons = load_prons()
    lists = sets2.word_lists()
    vocab = Universe(lists["vocab"], prons, cache=STEP2 / "alikes_vocab.npy")
    hidden_words = lists["vocab"] + lists["hidden_tune"]
    hidden = Universe(hidden_words, prons, cache=STEP2 / "alikes_vocab_hidden_tune.npy")
    rng = np.random.default_rng(seed)
    results, raw = {}, {}

    def subset(rows, words, speakers):
        if max_clips and len(rows) > max_clips:
            keep = np.sort(rng.choice(len(rows), max_clips, replace=False))
            return rows[keep], [words[k] for k in keep], [speakers[k] for k in keep]
        return rows, words, speakers

    jobs = [
        ("known", "tune_known", vocab, np.arange(len(lists["vocab"]))),
        ("hidden", "tune_hidden", hidden, np.array([hidden.index[w] for w in lists["hidden_tune"]])),
        ("speech_commands", "sc_tune", vocab, np.array([vocab.index[w] for w in sets2.SPEECH_COMMANDS_WORDS])),
    ]
    for label, set_name, uni, pool in jobs:
        audio, rows, words, speakers = sets2.load(set_name)
        rows, words, speakers = subset(rows, words, speakers)
        right = np.array([uni.index[w] for w in words])
        kinds = ["random", "none_random"] if label == "speech_commands" else \
                ["random", "alike", "none_random", "none_alike"]
        for k, kind in enumerate(kinds):
            options, target = make_lists(right, uni, kind, pool, seed=100 + k)
            conf = confidences(model, clip_windows(audio, rows), len(rows), options, uni)
            results[f"{label}_{kind}"] = score(conf, target, speakers, words)
            raw[f"{label}_{kind}"] = (conf, target, np.asarray(speakers), np.asarray(words))

    # Only noise or quiet: `none` must win (spec rule 12). Options: 10 random vocab words.
    wins = noise_windows(np.load(sets2.OUT / "noise_tune.npy"))
    options, _ = make_lists(rng.integers(0, len(vocab.words), len(wins)), vocab, "none_random",
                            np.arange(len(vocab.words)), seed=200)
    fn = lambda i, j: torch.from_numpy(wins[i:j]).to(DEVICE).float() / 32768.0
    conf = confidences(model, fn, len(wins), options, vocab)
    ids = np.arange(len(wins)).astype(str)
    results["noise_or_quiet"] = score(conf, np.full(len(wins), NONE), ids, np.zeros(len(wins), dtype=str))
    raw["noise_or_quiet"] = (conf, np.full(len(wins), NONE), ids, np.zeros(len(wins), dtype=str))
    return results, raw


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(STEP2 / "checkpoints" / "last.pt")
    model = Matcher().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)["model"])
    results, raw = run_all(model)
    results["scale"] = round(model.scale().item(), 2)
    print(json.dumps(results, indent=1))
    np.savez_compressed(STEP2 / "tune_confidences.npz",
                        **{f"{k}__{i}": v[i] for k, v in raw.items() for i in range(4)})


if __name__ == "__main__":
    main()
