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
  fresh_b       new words; like hidden words, with the other fresh_b words in place of hidden Tune words
Homophones of the right word ("for"/"four") are never distractors.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

import sets2
from evaluate import bootstrap
from model import Bank, ListNone, Matcher, phones_to_ids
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
def option_logits(model, windows_fn, n, options, uni: Universe, batch=512):
    """-> [n, 11] scores before softmax (10 options, then `none`).
    softmax of these = the 11 confidences. windows_fn(i, j) gives the 1.5 s windows for clips i..j."""
    model.eval()
    w = model.word(phones_to_ids(uni.table.prons).to(DEVICE))          # [P, 128]
    bank = Bank(model, uni.words, load_prons()) if isinstance(model.none, ListNone) else None
    out = []
    for i in range(0, n, batch):
        s = model.sound(model.spec(windows_fn(i, min(i + batch, n))))   # [b, 128]
        word_scores = uni.table.word_scores(s @ w.T)                    # [b, V]
        opts = torch.from_numpy(options[i:i + batch]).to(DEVICE)
        best = bank.best_unlisted(s, opts) if bank else None
        out.append(model.option_scores(s, word_scores, opts, best).cpu())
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


def score(logits, target, speakers, words):
    """Right = the right answer has the highest confidence (same as the highest score)."""
    right = (logits.argmax(1) == target).astype(float)
    lo, hi = bootstrap(right, np.asarray(speakers), np.asarray(words))
    return {"n": len(right), "right": round(right.mean(), 4), "ci95": [round(lo, 4), round(hi, 4)]}


# stage -> sets: (label, set name, hidden-word list or None for the vocabulary)
STAGES = {
    "tune": [("known", "tune_known", None), ("hidden", "tune_hidden", "hidden_tune"),
             ("speech_commands", "sc_tune", "speech_commands"), ("noise_or_quiet", "noise_tune", None)],
    # Step 3 only, scored once (spec).
    "test": [("test_a", "test_a", None), ("test_b", "test_b", "hidden_test_b"),
             ("test_c", "test_c", "speech_commands"), ("noise_or_quiet", "noise_test", None)],
    # Conformer round: the fresh test set (fresh.py), scored once by fresh_once.py.
    "fresh": [("fresh_a", "fresh_a", None), ("fresh_b", "fresh_b", "fresh_b")],
    # Accuracy round: the final test set (final.py), scored once by final_once.py.
    "final": [("final_a", "final_a", None), ("final_b", "final_b", "final_b")],
}


def run_all(model, max_clips=None, seed=0, stage="tune"):
    """All scores of one stage. max_clips: use a random part, for quick checks while training.
    -> (results dict, raw: name -> (logits, target, speakers, words))"""
    prons = load_prons()
    lists = sets2.word_lists()
    if stage == "fresh":
        import fresh
        lists["fresh_b"] = fresh.new_words()
    if stage == "final":
        import final
        lists["final_b"] = final.new_words()
    vocab = Universe(lists["vocab"], prons, cache=STEP2 / "alikes_vocab.npy")
    rng = np.random.default_rng(seed)
    results, raw = {}, {}

    def subset(rows, words, speakers):
        if max_clips and len(rows) > max_clips:
            keep = np.sort(rng.choice(len(rows), max_clips, replace=False))
            return rows[keep], [words[k] for k in keep], [speakers[k] for k in keep]
        return rows, words, speakers

    for label, set_name, hidden in STAGES[stage]:
        if set_name.startswith("noise"):
            # Only noise or quiet: `none` must win (spec rule 12). Options: 10 random vocab words.
            wins = noise_windows(np.load(sets2.OUT / f"{set_name}.npy"))
            options, target = make_lists(rng.integers(0, len(vocab.words), len(wins)), vocab,
                                         "none_random", np.arange(len(vocab.words)), seed=200)
            fn = lambda i, j: torch.from_numpy(wins[i:j]).to(DEVICE).float() / 32768.0
            logits = option_logits(model, fn, len(wins), options, vocab)
            ids, nowords = np.arange(len(wins)).astype(str), np.zeros(len(wins), dtype=str)
            results[label] = score(logits, target, ids, nowords)
            raw[label] = (logits, target, ids, nowords)
            continue
        if hidden in (None, "speech_commands"):
            uni = vocab
            pool_words = lists["vocab"] if hidden is None else sets2.SPEECH_COMMANDS_WORDS
        else:
            uni = Universe(lists["vocab"] + lists[hidden], prons, cache=STEP2 / f"alikes_vocab_{hidden}.npy")
            pool_words = lists[hidden]
        pool = np.array([uni.index[w] for w in pool_words])
        folder = sets2.OUT
        if set_name.startswith("fresh"):
            import fresh
            folder = fresh.OUT
        if set_name.startswith("final"):
            import final
            folder = final.OUT
        audio, rows, words, speakers = sets2.load(set_name, folder)
        rows, words, speakers = subset(rows, words, speakers)
        right = np.array([uni.index[w] for w in words])
        kinds = ["random", "none_random"] if hidden == "speech_commands" else \
                ["random", "alike", "none_random", "none_alike"]
        for k, kind in enumerate(kinds):
            options, target = make_lists(right, uni, kind, pool, seed=100 + k)
            logits = option_logits(model, clip_windows(audio, rows), len(rows), options, uni)
            results[f"{label}_{kind}"] = score(logits, target, speakers, words)
            raw[f"{label}_{kind}"] = (logits, target, np.asarray(speakers), np.asarray(words))
    return results, raw


def save_raw(raw, path):
    np.savez_compressed(path, **{f"{k}__{i}": v[i] for k, v in raw.items() for i in range(4)})


def load_raw(path):
    z = np.load(path)
    names = sorted({k.split("__")[0] for k in z.files})
    return {n: tuple(z[f"{n}__{i}"] for i in range(4)) for n in names}


def load_model(ckpt) -> Matcher:
    return Matcher.from_weights(torch.load(ckpt, map_location=DEVICE)["model"]).to(DEVICE)


def main():
    """uv run python evaluate2.py [checkpoint] [tune_logits.npz out]"""
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(STEP2 / "checkpoints" / "last.pt")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else STEP2 / "tune_logits.npz"
    model = load_model(ckpt)
    results, raw = run_all(model)
    results["scale"] = round(model.scale().item(), 2)
    print(json.dumps(results, indent=1))
    out.with_suffix(".json").write_text(json.dumps(results, indent=1))
    save_raw(raw, out)


if __name__ == "__main__":
    main()
