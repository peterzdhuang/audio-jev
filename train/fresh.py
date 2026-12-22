"""Fresh test set (step 3, Conformer round): a new held-out test, built BEFORE training the Conformer.

Run once:  uv run python -I fresh.py      (reads the MSWC tars; about an hour)

Why: Test A, B and C were scored once on v1 (test_once.py). A new model needs a test nobody has seen.

What it holds (MSWC only; speaker groups and words from splits/, unchanged):

| Set     | Speakers                                              | Words                                 |
|---------|-------------------------------------------------------|---------------------------------------|
| fresh_a | group 2 or 3, with NO clip in any step 2 set           | vocab (known words), all their clips  |
|         | (train, tune_known, tune_hidden, test_a, test_b)       |                                       |
| fresh_b | group 3                                               | NEW words: known words outside vocab  |
|         |                                                       | (< 20 group-1 clips, so never trained),|
|         |                                                       | with >= 5 group-3 clips; up to 100    |

- fresh_a speakers were never used anywhere: not in train, tune or the old tests.
- fresh_b words were never used anywhere: not in training, not tune, not old tests, not even as a
  distractor. Its clips were never used. Its speakers are group 3 (never train or tune); some of
  them said OTHER words in the old Test A/B (no model was ever fit on those).
- No fresh Speech Commands or noise: all of Speech Commands is already in train/tune/Test C.

After writing, the set is frozen: fresh_hash.json holds the sha256 of every file.
Nothing here scores anything. fresh_once.py scores it, once.
"""

import csv
import gzip
import hashlib
import json
import random
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import sets2

OUT = sets2.ROOT / "audio-decider-data" / "fresh"
MIN_NEW_WORD_CLIPS = 5
CAP_NEW_WORD = 100
SEED = 4
SETS = ["fresh_a", "fresh_b"]


def select():
    groups = {}
    with gzip.open(sets2.SPLITS / "speaker_groups.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            groups[r["speaker"]] = int(r["group"])
    used = set()
    for name in sets2.SETS:
        with open(sets2.OUT / f"{name}.tsv") as f:
            used |= {r["speaker"] for r in csv.DictReader(f, delimiter="\t")}
    lists = sets2.word_lists()
    vocab = set(lists["vocab"])
    with open(sets2.SPLITS / "known_words.tsv") as f:
        new_words = {r["word"] for r in csv.DictReader(f, delimiter="\t")} - vocab
    assert not new_words & (set(lists["hidden_tune"]) | set(lists["hidden_test_b"]))

    a, b = [], defaultdict(list)
    for part in ["train", "dev", "test"]:
        with open(sets2.RAW / "splits" / f"{part}.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["VALID"] != "True":
                    continue
                spk, w, g = r["SPEAKER"], r["WORD"].lower(), groups[r["SPEAKER"]]
                clip = r["LINK"].rsplit(".", 1)[0].replace("/", "_", 1)
                if g in (2, 3) and spk not in used and w in vocab:
                    a.append((w, spk, clip))
                elif g == 3 and w in new_words:
                    b[w].append((w, spk, clip))
    rng = random.Random(SEED)
    rows_b = []
    for w in sorted(b):
        if len(b[w]) >= MIN_NEW_WORD_CLIPS:
            have = sorted(b[w])
            rows_b += rng.sample(have, min(CAP_NEW_WORD, len(have)))
    for name, rows in [("fresh_a", sorted(a)), ("fresh_b", rows_b)]:
        with open(OUT / f"{name}.tsv", "w") as f:
            f.write("word\tspeaker\tclip\n")
            f.writelines(f"{w}\t{s}\t{c}\n" for w, s, c in rows)
        print(f"{name}: {len(rows)} clips picked, {len({r[0] for r in rows})} words, "
              f"{len({r[1] for r in rows})} speakers")


def new_words() -> list[str]:
    """The fresh_b words (read from its clip list, never from its audio)."""
    with open(OUT / "fresh_b.tsv") as f:
        return sorted({r["word"] for r in csv.DictReader(f, delimiter="\t")})


def check_frozen():
    """Stop unless every fresh file still has the hash saved when it was built."""
    saved = json.loads((sets2.SPLITS / "fresh_hash.json").read_text())
    for name, h in saved.items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h, f"{name} changed since it was frozen"


def where_is_each_clip():
    where = {}
    for name in SETS:
        with open(OUT / f"{name}.tsv") as f:
            for row, r in enumerate(csv.DictReader(f, delimiter="\t")):
                where[r["clip"]] = (name, row)
    return where


def read_tar(tar_path: Path):
    """-> [(set, row, int16 clip)] for every picked clip in one tar."""
    where = where_is_each_clip()
    found = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".wav"):
                continue
            hit = where.get(Path(m.name).name[:-4])
            if hit is not None:
                x = sets2.read_wav(tar.extractfile(m).read())
                if x is not None:
                    found.append((*hit, x))
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "fresh_hash.json").exists():
        raise SystemExit("stop: the fresh test set is already built and frozen")
    select()
    n = {name: sum(1 for _ in open(OUT / f"{name}.tsv")) - 1 for name in SETS}
    audio = {name: np.zeros((n[name], sets2.SAMPLES), dtype=np.int16) for name in SETS}
    found = {name: np.zeros(n[name], dtype=bool) for name in SETS}
    tars = sorted((sets2.RAW / "mswc").glob("*/*.tar.gz"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for t, hits in zip(tars, pool.map(read_tar, tars)):
            for name, row, x in hits:
                audio[name][row] = x
                found[name][row] = True
            print(f"{t.parent.name}/{t.name}: {len(hits)} clips", flush=True)
    hashes = {}
    for name in SETS:
        np.save(OUT / f"{name}.npy", audio[name])
        np.save(OUT / f"{name}_found.npy", found[name])
        print(f"{name}: {found[name].sum()} of {n[name]} clips found")
    for p in sorted(OUT.glob("fresh_*")):
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "fresh_hash.json").write_text(json.dumps(hashes, indent=1))
    print(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main()
