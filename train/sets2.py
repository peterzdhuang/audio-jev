"""Step 2 data: pick clips from ALL of MSWC English and pull them out of the tars.

Run:  uv run python -I sets2.py      (safe to run again: it only reads tars not done yet,
                                      so it can run while downloads are still coming in)

Sets (speaker groups from splits/speaker_groups.csv.gz; never mixed):

| Set          | Group | Words                                         | Clips per word |
|--------------|-------|-----------------------------------------------|----------------|
| train        | 1     | vocab = known words with >= 20 group-1 clips,  | up to 100      |
|              |       |   plus the 35 Speech Commands words            |                |
| tune_known   | 2     | vocab                                          | up to 8        |
| tune_hidden  | 2     | the 250 hidden Tune words                      | up to 100      |
| test_a       | 3     | vocab                                          | up to 8        |
| test_b       | 3     | the 502 hidden Test B words                    | up to 100      |

test_a and test_b are pulled out now but are NOT scored until step 3, once.
Clips are picked at random (fixed seed) from MSWC's CSV lists, so the pick does not
depend on which tar arrives first. All picked clips of a set go into one int16 file
([clips, 16000], 1 s at 16 kHz); a `found` file marks which ones were in the tars.

The tars are downloaded data: we only read wav bytes from them, never unpack to disk.
"""

import csv
import gzip
import io
import random
import tarfile
import wave
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "audio-decider-data" / "raw"
OUT = ROOT / "audio-decider-data" / "step2" / "sets"
SPLITS = ROOT / "audio-decider" / "splits"

MIN_TRAIN_CLIPS = 20
SAMPLES = 16000
SEED = 2
SPEECH_COMMANDS_WORDS = """yes no up down left right on off stop go zero one two three
four five six seven eight nine bed bird cat dog happy house marvin sheila tree wow
backward forward follow learn visual""".split()

# name -> (group, which words, cap per word)
SETS = {
    "train": (1, "vocab", 100),
    "tune_known": (2, "vocab", 8),
    "tune_hidden": (2, "hidden_tune", 100),
    "test_a": (3, "vocab", 8),
    "test_b": (3, "hidden_test_b", 100),
}


def word_lists() -> dict[str, list[str]]:
    with open(SPLITS / "known_words.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    vocab = [r["word"] for r in rows if int(r["clips_g1"]) >= MIN_TRAIN_CLIPS]
    # All 35 are in the CMU dictionary. Some ("no", "up", "on", "go") have no MSWC clips
    # and get theirs from Speech Commands only.
    vocab += [w for w in SPEECH_COMMANDS_WORDS if w not in vocab]
    return {
        "vocab": vocab,
        "hidden_tune": (SPLITS / "hidden_tune.txt").read_text().split(),
        "hidden_test_b": (SPLITS / "hidden_test_b.txt").read_text().split(),
    }


def select():
    """Pick the clips of every set from the CSV lists and save <set>.tsv. Runs once."""
    groups = {}
    with gzip.open(SPLITS / "speaker_groups.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            groups[r["speaker"]] = int(r["group"])
    lists = word_lists()
    wanted = {}                                     # (group, word) -> set name
    for name, (group, which, _) in SETS.items():
        for w in lists[which]:
            wanted[(group, w)] = name
    clips = defaultdict(list)                       # (group, word) -> [(clip name, speaker)]
    for part in ["train", "dev", "test"]:
        with open(RAW / "splits" / f"{part}.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["VALID"] != "True":
                    continue
                key = (groups[r["SPEAKER"]], r["WORD"].lower())
                if key in wanted:
                    # LINK 'word/common_voice_en_123.opus' -> tar member 'word_common_voice_en_123'
                    clips[key].append((r["LINK"].rsplit(".", 1)[0].replace("/", "_", 1), r["SPEAKER"]))
    rng = random.Random(SEED)
    for name, (group, which, cap) in SETS.items():
        rows = []
        for w in lists[which]:
            have = sorted(clips[(group, w)])
            rows += [(w, spk, clip) for clip, spk in rng.sample(have, min(cap, len(have)))]
        with open(OUT / f"{name}.tsv", "w") as f:
            f.write("word\tspeaker\tclip\n")
            f.writelines(f"{w}\t{s}\t{c}\n" for w, s, c in rows)
        np.lib.format.open_memmap(OUT / f"{name}.npy", mode="w+", dtype=np.int16, shape=(len(rows), SAMPLES))
        np.save(OUT / f"{name}_found.npy", np.zeros(len(rows), dtype=bool))
        print(f"{name}: {len(rows)} clips picked, {len({r[0] for r in rows})} words")


def read_wav(data: bytes):
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                return None
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except (wave.Error, EOFError):
        return None
    out = np.zeros(SAMPLES, dtype=np.int16)
    out[: min(len(x), SAMPLES)] = x[:SAMPLES]
    return out


def where_is_each_clip():
    """clip name -> (set name, row)."""
    where = {}
    for name in SETS:
        with open(OUT / f"{name}.tsv") as f:
            for row, r in enumerate(csv.DictReader(f, delimiter="\t")):
                where[r["clip"]] = (name, row)
    return where


def process_tar(tar_path: Path):
    """Copy every picked clip in one tar into its set file. Returns [(set, row)] found."""
    where = where_is_each_clip()
    audio = {name: np.load(OUT / f"{name}.npy", mmap_mode="r+") for name in SETS}
    found = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".wav"):
                continue
            hit = where.get(Path(m.name).name[:-4])
            if hit is None:
                continue
            x = read_wav(tar.extractfile(m).read())
            if x is not None:
                audio[hit[0]][hit[1]] = x
                found.append(hit)
    for a in audio.values():
        a.flush()
    return found


def load(name: str, folder: Path = OUT):
    """A finished set -> (audio memmap [all picked, 16000], rows found, words, speakers).
    Only the rows in `rows` hold sound; words and speakers are given for those rows."""
    audio = np.load(folder / f"{name}.npy", mmap_mode="r")
    rows = np.flatnonzero(np.load(folder / f"{name}_found.npy"))
    with open(folder / f"{name}.tsv") as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    return audio, rows, [table[i]["word"] for i in rows], [table[i]["speaker"] for i in rows]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "test_b.tsv").exists():
        select()
    done_file = OUT / "done_tars.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    tars = sorted((RAW / "mswc").glob("*/*.tar.gz"))      # finished downloads only
    todo = [t for t in tars if f"{t.parent.name}/{t.name}" not in done]
    print(f"{len(todo)} tars to read, {len(done)} done before")
    found_masks = {name: np.load(OUT / f"{name}_found.npy") for name in SETS}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for t, found in zip(todo, pool.map(process_tar, todo)):
            for name, row in found:
                found_masks[name][row] = True
            for name, mask in found_masks.items():          # save after every tar
                np.save(OUT / f"{name}_found.npy", mask)
            with open(done_file, "a") as f:
                f.write(f"{t.parent.name}/{t.name}\n")
            print(f"{t.parent.name}/{t.name}: {len(found)} clips", flush=True)
    for name, mask in found_masks.items():
        print(f"{name}: {mask.sum()} of {len(mask)} clips found")


if __name__ == "__main__":
    main()
