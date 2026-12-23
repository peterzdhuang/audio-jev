"""Final test set (accuracy round): a third held-out test, built BEFORE any training of this round.

Run once:  uv run python -I final.py      (reads the MSWC tars)

Test A/B/C and the fresh test were each scored once already. This one holds only clips no step ever used
(not in train, tune, Test A/B or fresh):

| Set     | Speakers | Words                                                                    | Clips per word |
|---------|----------|--------------------------------------------------------------------------|----------------|
| final_a | group 3  | vocab (known words)                                                      | up to 8        |
| final_b | group 3  | never trained or tuned: the hidden Test B words that have clips left,     | up to 8        |
|         |          | and known words outside vocab that are not in fresh_b                    |                |

Limit: the CLIPS are new, the speakers are not. Every group 3 speaker with clips left was heard (scored, never
trained or tuned on) in Test A/B or fresh. No Speech Commands or noise is left for a new test.

After writing, the set is frozen: splits/final_hash.json holds the sha256 of every file.
Nothing here scores anything. final_once.py scores it, once.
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

import fresh
import sets2

OUT = sets2.ROOT / "audio-decider-data" / "final"
HASHES = sets2.SPLITS / "final_hash.json"
CAP = 8
SEED = 6
SETS = ["final_a", "final_b"]


def used_clips() -> set[str]:
    out = set()
    for folder, names in [(sets2.OUT, sets2.SETS), (fresh.OUT, fresh.SETS)]:
        for name in names:
            with open(folder / f"{name}.tsv") as f:
                out |= {r["clip"] for r in csv.DictReader(f, delimiter="\t")}
    return out


def select():
    with gzip.open(sets2.SPLITS / "speaker_groups.csv.gz", "rt") as f:
        groups = {r["speaker"]: int(r["group"]) for r in csv.DictReader(f)}
    used, lists = used_clips(), sets2.word_lists()
    vocab = set(lists["vocab"])
    with open(sets2.SPLITS / "known_words.tsv") as f:
        new = {r["word"] for r in csv.DictReader(f, delimiter="\t")} - vocab - set(fresh.new_words())
    new |= set(lists["hidden_test_b"])
    assert not new & (vocab | set(lists["hidden_tune"]))
    clips = {"final_a": defaultdict(list), "final_b": defaultdict(list)}
    for part in ["train", "dev", "test"]:
        with open(sets2.RAW / "splits" / f"{part}.csv", newline="") as f:
            for r in csv.DictReader(f):
                w, spk = r["WORD"].lower(), r["SPEAKER"]
                clip = r["LINK"].rsplit(".", 1)[0].replace("/", "_", 1)
                if r["VALID"] == "True" and groups[spk] == 3 and clip not in used and (w in vocab or w in new):
                    clips["final_a" if w in vocab else "final_b"][w].append((w, spk, clip))
    rng = random.Random(SEED)
    for name in SETS:
        rows = [x for w in sorted(clips[name])
                for x in rng.sample(sorted(clips[name][w]), min(CAP, len(clips[name][w])))]
        with open(OUT / f"{name}.tsv", "w") as f:
            f.write("word\tspeaker\tclip\n")
            f.writelines("\t".join(r) + "\n" for r in rows)
        print(f"{name}: {len(rows)} clips picked, {len({r[0] for r in rows})} words, "
              f"{len({r[1] for r in rows})} speakers", flush=True)


def new_words() -> list[str]:
    """The final_b words (read from its clip list, never from its audio)."""
    with open(OUT / "final_b.tsv") as f:
        return sorted({r["word"] for r in csv.DictReader(f, delimiter="\t")})


def check_frozen():
    for name, h in json.loads(HASHES.read_text()).items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h, f"{name} changed since it was frozen"


def read_tar(tar_path: Path):
    """-> [(set, row, int16 clip)] for every picked clip in one tar."""
    where = {}
    for name in SETS:
        with open(OUT / f"{name}.tsv") as f:
            for row, r in enumerate(csv.DictReader(f, delimiter="\t")):
                where[r["clip"]] = (name, row)
    found = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar:
            hit = where.get(Path(m.name).name[:-4]) if m.isfile() and m.name.endswith(".wav") else None
            x = sets2.read_wav(tar.extractfile(m).read()) if hit else None
            if x is not None:
                found.append((*hit, x))
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if HASHES.exists():
        raise SystemExit("stop: the final test set is already built and frozen")
    select()
    n = {name: sum(1 for _ in open(OUT / f"{name}.tsv")) - 1 for name in SETS}
    audio = {name: np.zeros((n[name], sets2.SAMPLES), dtype=np.int16) for name in SETS}
    found = {name: np.zeros(n[name], dtype=bool) for name in SETS}
    tars = sorted((sets2.RAW / "mswc").glob("*/*.tar.gz"))
    with ProcessPoolExecutor(max_workers=10) as pool:
        for hits in pool.map(read_tar, tars):
            for name, row, x in hits:
                audio[name][row] = x
                found[name][row] = True
    for name in SETS:
        np.save(OUT / f"{name}.npy", audio[name])
        np.save(OUT / f"{name}_found.npy", found[name])
        print(f"{name}: {found[name].sum()} of {n[name]} clips found")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("final_[ab]*"))}
    HASHES.write_text(json.dumps(hashes, indent=1))
    for name in hashes:
        (OUT / name).chmod(0o444)
    print(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main()
