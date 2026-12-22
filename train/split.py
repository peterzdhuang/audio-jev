"""Step 1a: make our own split of Multilingual Spoken Words (MSWC), English.

Run once:  uv run python -I split.py

What it does (spec, "How we split the big set"):
  1. Reads every clip listed in MSWC's own train/dev/test CSVs (all 6.6 M).
  2. Puts every SPEAKER in exactly one group, so no person is in two groups:
       group 1 = Train, group 2 = Tune, group 3 = Test A / Test B.
     The group comes from a hash of the speaker id, so it never changes.
  3. Picks the hidden words and saves them:
       250 hidden words for Tune, 500 other hidden words + wifi + billing for Test B.
     Hidden words never go into training.
  4. Drops words that are not in the CMU Pronouncing Dictionary (we need their
     speech sounds) and counts how many were dropped.

Outputs go to ../splits/ (small text files, kept in git).
The input files are downloaded data; this script only reads them as text.
"""

import csv
import gzip
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "audio-decider-data" / "raw"
OUT = Path(__file__).resolve().parents[1] / "splits"

# Share of speakers per group, out of 100 hash buckets.
TRAIN_BUCKETS = range(0, 80)   # group 1: 80%
TUNE_BUCKETS = range(80, 90)   # group 2: 10%
# buckets 90..99           -> group 3: 10%

N_HIDDEN_TUNE = 250
N_HIDDEN_TEST_B = 500
FORCED_TEST_B = ["wifi", "billing"]   # named in the spec
MIN_CLIPS_FOR_HIDDEN = 100            # so a hidden word has enough clips to score
SEED = 20261221

# The 35 Speech Commands v0.02 words. They must stay "known": Speech Commands
# clips may be mixed into training, and its test set (Test C) uses these words.
SPEECH_COMMANDS_WORDS = """yes no up down left right on off stop go zero one two three
four five six seven eight nine bed bird cat dog happy house marvin sheila tree wow
backward forward follow learn visual""".split()


def speaker_group(speaker: str) -> int:
    """Map a speaker id to group 1, 2 or 3. Same id -> same group, always."""
    bucket = int(hashlib.sha256(speaker.encode()).hexdigest(), 16) % 100
    if bucket in TRAIN_BUCKETS:
        return 1
    if bucket in TUNE_BUCKETS:
        return 2
    return 3


def load_cmudict(path: Path) -> dict[str, list[str]]:
    """word -> speech sounds of its FIRST pronunciation, stress digits removed.
    `wifi  W AY1 F AY2` becomes  ['W', 'AY', 'F', 'AY']."""
    sounds = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()          # some lines have comments
        if not line:
            continue
        word, *phones = line.split()
        if "(" in word:                            # `wifi(2)` = 2nd pronunciation
            continue
        sounds[word] = [p.rstrip("012") for p in phones]
    return sounds


def main():
    OUT.mkdir(exist_ok=True)
    cmu = load_cmudict(DATA / "cmudict" / "cmudict.dict")

    clips_per_word = Counter()
    clips_per_word_group = defaultdict(Counter)    # word -> {group: clips}
    speakers = {}                                  # speaker -> group
    for part in ["train", "dev", "test"]:
        with open(DATA / "splits" / f"{part}.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["VALID"] != "True":         # 2,998 rows, no speaker
                    continue
                spk = row["SPEAKER"]
                if spk not in speakers:
                    speakers[spk] = speaker_group(spk)
                w = row["WORD"].lower()
                clips_per_word[w] += 1
                clips_per_word_group[w][speakers[spk]] += 1

    in_dict = {w for w in clips_per_word if w in cmu}
    skipped = sorted(set(clips_per_word) - in_dict)

    # Hidden words: random, from dictionary words with enough clips,
    # never a Speech Commands word, never wifi/billing twice.
    pool = sorted(
        w for w in in_dict
        if clips_per_word[w] >= MIN_CLIPS_FOR_HIDDEN
        and w not in SPEECH_COMMANDS_WORDS
        and w not in FORCED_TEST_B
    )
    rng = random.Random(SEED)
    picked = rng.sample(pool, N_HIDDEN_TUNE + N_HIDDEN_TEST_B)
    hidden_tune = sorted(picked[:N_HIDDEN_TUNE])
    hidden_test_b = sorted(picked[N_HIDDEN_TUNE:] + FORCED_TEST_B)
    hidden = set(hidden_tune) | set(hidden_test_b)
    known = sorted(in_dict - hidden)

    # ---- save ----
    with gzip.open(OUT / "speaker_groups.csv.gz", "wt", encoding="utf-8") as f:
        f.write("speaker,group\n")
        for spk in sorted(speakers):
            f.write(f"{spk},{speakers[spk]}\n")
    (OUT / "hidden_tune.txt").write_text("\n".join(hidden_tune) + "\n")
    (OUT / "hidden_test_b.txt").write_text("\n".join(hidden_test_b) + "\n")
    with open(OUT / "known_words.tsv", "w") as f:
        f.write("word\tclips_all\tclips_g1\tclips_g2\tclips_g3\tsounds\n")
        for w in sorted(known, key=lambda w: (-clips_per_word[w], w)):
            g = clips_per_word_group[w]
            f.write(f"{w}\t{clips_per_word[w]}\t{g[1]}\t{g[2]}\t{g[3]}\t{' '.join(cmu[w])}\n")
    (OUT / "skipped_not_in_cmudict.txt").write_text("\n".join(skipped) + "\n")

    groups = Counter(speakers.values())
    clips_in = sum(clips_per_word[w] for w in in_dict)
    summary = [
        f"speakers: {len(speakers)}  group1={groups[1]} group2={groups[2]} group3={groups[3]}",
        f"words with clips: {len(clips_per_word)}",
        f"words in CMU dict: {len(in_dict)}  skipped (not in dict): {len(skipped)}"
        f"  clips skipped: {sum(clips_per_word.values()) - clips_in}",
        f"hidden: tune={len(hidden_tune)} test_b={len(hidden_test_b)}"
        f"  (pool of eligible words: {len(pool)})",
        f"known words: {len(known)}",
    ]
    (OUT / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
