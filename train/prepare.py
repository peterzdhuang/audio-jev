"""Step 1b: pull the clips we need out of the downloaded MSWC tar files.

Run:  uv run python -I prepare.py          (safe to run again; it skips done tars)

For each downloaded tar (MSWC's dev and test parts, about 20% of all clips,
every word), keep a clip only if
  - its word is one of the TOP_WORDS most common KNOWN words (never hidden), and
  - its speaker is in group 1 (train) or group 2 (tune).
Group 3 clips (Test A / B) are not even unpacked: they are scored once, at step 3.

Each tar becomes two files in ../../audio-decider-data/step1/chunks/:
  <part>_<n>.npy   int16 sound, shape [clips, 16000]  (1 s at 16 kHz)
  <part>_<n>.tsv   one line per clip: word, speaker, group, file name

The tars are downloaded data: we only read wav bytes from them with the
standard `wave` module, we never unpack them to disk or run anything in them.
"""

import csv
import gzip
import io
import tarfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "audio-decider-data" / "raw"
CHUNKS = ROOT / "audio-decider-data" / "step1" / "chunks"
SPLITS = ROOT / "audio-decider" / "splits"

TOP_WORDS = 3000          # we train on fewer; extra words keep later choices open
SAMPLES = 16000           # 1 s at 16 kHz


def load_vocab() -> set[str]:
    with open(SPLITS / "known_words.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {r["word"] for r in rows[:TOP_WORDS]}   # file is sorted by clip count


def load_speakers(vocab: set[str]) -> dict[str, tuple[str, int]]:
    """'word_common_voice_en_123' -> (speaker, group), for vocab words only."""
    groups = {}
    with gzip.open(SPLITS / "speaker_groups.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            groups[row["speaker"]] = int(row["group"])
    clips = {}
    for part in ["train", "dev", "test"]:
        with open(RAW / "splits" / f"{part}.csv", newline="") as f:
            for row in csv.DictReader(f):
                if row["VALID"] != "True":
                    continue
                word = row["WORD"].lower()
                if word not in vocab:
                    continue
                # LINK looks like 'word/common_voice_en_123.opus'
                name = row["LINK"].rsplit(".", 1)[0].replace("/", "_", 1)
                clips[name] = (row["SPEAKER"], groups[row["SPEAKER"]])
    return clips


def read_wav(data: bytes) -> np.ndarray | None:
    """wav bytes -> int16 array of exactly 1 s, or None if it is not 16 kHz mono 16-bit."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                return None
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except (wave.Error, EOFError):
        return None
    out = np.zeros(SAMPLES, dtype=np.int16)      # pad short clips with silence
    out[: min(len(x), SAMPLES)] = x[:SAMPLES]    # crop long ones
    return out


def process_tar(tar_path: Path, out_stem: Path, vocab, clips):
    sounds, lines, bad = [], [], 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".wav"):
                continue
            name = Path(m.name).name[:-4]                  # 'word_common_voice_en_123'
            word = name.split("_common_voice_")[0].lower()
            if word not in vocab or name not in clips:
                continue
            speaker, group = clips[name]
            if group == 3:                                  # Test A/B: leave alone
                continue
            x = read_wav(tar.extractfile(m).read())
            if x is None:
                bad += 1
                continue
            sounds.append(x)
            lines.append(f"{word}\t{speaker}\t{group}\t{name}")
    np.save(out_stem.with_suffix(".npy"), np.stack(sounds) if sounds else np.zeros((0, SAMPLES), np.int16))
    # .tsv is written last: its presence means this tar is done.
    out_stem.with_suffix(".tsv").write_text("word\tspeaker\tgroup\tname\n" + "\n".join(lines) + "\n")
    print(f"{tar_path.parent.name}/{tar_path.name}: kept {len(lines)} clips, {bad} bad wav", flush=True)


def main():
    CHUNKS.mkdir(parents=True, exist_ok=True)
    tars = sorted((RAW / "mswc").glob("*/*.tar.gz"))      # only finished downloads
    todo = [t for t in tars if not (CHUNKS / f"{t.parent.name}_{t.name[:-7]}.tsv").exists()]
    if not todo:
        print("nothing to do")
        return
    vocab = load_vocab()
    clips = load_speakers(vocab)
    print(f"vocab {len(vocab)} words, {len(clips)} listed clips for them")
    for t in todo:
        process_tar(t, CHUNKS / f"{t.parent.name}_{t.name[:-7]}", vocab, clips)


if __name__ == "__main__":
    main()
