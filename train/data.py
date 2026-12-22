"""Step 1 data: pick the train and tune clips from the prepared chunks.

  train = group 1 speakers, the N_WORDS most common known words, at most CAP_TRAIN clips per word
  tune  = group 2 speakers, the same words, at most CAP_TUNE clips per word

Both are saved once as one big int16 file each (memory-mapped: read from disk
as needed, so 10 GB of sound does not have to fit in memory), plus a .tsv with
one line per clip (word, speaker). Delete ../../audio-decider-data/step1/sets/
to rebuild with other numbers.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STEP1 = ROOT / "audio-decider-data" / "step1"
SPLITS = ROOT / "audio-decider" / "splits"

N_WORDS = 2000
CAP_TRAIN = 300
CAP_TUNE = 20
SEED = 1


def vocab() -> tuple[list[str], dict[str, list[str]]]:
    """The N_WORDS most common known words, and each word's speech sounds."""
    with open(SPLITS / "known_words.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))[:N_WORDS]
    return [r["word"] for r in rows], {r["word"]: r["sounds"].split() for r in rows}


def hidden_words() -> set[str]:
    return set((SPLITS / "hidden_tune.txt").read_text().split()) | \
           set((SPLITS / "hidden_test_b.txt").read_text().split())


def build():
    out = STEP1 / "sets"
    if (out / "tune.tsv").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    words, _ = vocab()
    word_set = set(words)
    assert not word_set & hidden_words(), "a hidden word got into the vocab"

    # Every usable clip: (chunk file, row in chunk, word, speaker), by group and word.
    by_group_word = {1: defaultdict(list), 2: defaultdict(list)}
    for tsv in sorted((STEP1 / "chunks").glob("*.tsv")):
        with open(tsv) as f:
            for row_i, r in enumerate(csv.DictReader(f, delimiter="\t")):
                if r["word"] in word_set:
                    by_group_word[int(r["group"])][r["word"]].append((tsv.stem, row_i, r["word"], r["speaker"]))

    rng = random.Random(SEED)
    for name, group, cap in [("train", 1, CAP_TRAIN), ("tune", 2, CAP_TUNE)]:
        picked = []
        for w in words:
            clips = by_group_word[group][w]
            picked += rng.sample(clips, min(cap, len(clips)))
        picked.sort()                                   # read chunks in order
        audio = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.int16,
                                          shape=(len(picked), 16000))
        chunk_cache = (None, None)
        for i, (stem, row_i, _, _) in enumerate(picked):
            if chunk_cache[0] != stem:
                chunk_cache = (stem, np.load(STEP1 / "chunks" / f"{stem}.npy", mmap_mode="r"))
            audio[i] = chunk_cache[1][row_i]
        audio.flush()
        with open(out / f"{name}.tsv", "w") as f:
            f.write("word\tspeaker\n")
            f.writelines(f"{w}\t{s}\n" for _, _, w, s in picked)
        print(f"{name}: {len(picked)} clips, {len({p[3] for p in picked})} speakers, "
              f"{len({p[2] for p in picked})} words")


def load(name: str):
    """-> (audio memmap [N, 16000] int16, words list, speakers list)."""
    audio = np.load(STEP1 / "sets" / f"{name}.npy", mmap_mode="r")
    with open(STEP1 / "sets" / f"{name}.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return audio, [r["word"] for r in rows], [r["speaker"] for r in rows]


if __name__ == "__main__":
    build()
