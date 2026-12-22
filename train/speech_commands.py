"""Step 2 data: Speech Commands v0.02 (words said alone; CC BY 4.0).

Run:  uv run python -I speech_commands.py     (after the tarball is downloaded)

Uses the dataset's own lists, unchanged:
  testing_list.txt    -> test_c       Test C. Not scored until step 3, once.
  validation_list.txt -> sc_tune      tune
  everything else     -> sc_train     mixed into training (spec, Training rule 3)
The speaker is the part of the file name before `_nohash_`.

Background noise (_background_noise_/*.wav, about 6 minutes in total): each file is cut
in three, by time: first 80% -> noise_train, next 10% -> noise_tune, last 10% -> noise_test.
Noise is used to make "only noise or quiet" practice clips (label `none`) and to add
real noise to words.

Writes to ../../audio-decider-data/step2/sets/. The tarball is downloaded data: we only
read wav bytes and two text lists from it, never unpack it to disk.
"""

import io
import tarfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TARBALL = ROOT / "audio-decider-data" / "raw" / "speech_commands" / "speech_commands_v0.02.tar.gz"
OUT = ROOT / "audio-decider-data" / "step2" / "sets"
SAMPLES = 16000
WORDS = set("""yes no up down left right on off stop go zero one two three
four five six seven eight nine bed bird cat dog happy house marvin sheila tree wow
backward forward follow learn visual""".split())


def read_wav(data: bytes):
    """-> int16 array (any length), or None if it is not 16 kHz mono 16-bit."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                return None
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()
    except (wave.Error, EOFError):
        return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = {"sc_train": [], "sc_tune": [], "test_c": []}
    noise = {"noise_train": [], "noise_tune": [], "noise_test": []}
    lists, bad = {}, 0
    with tarfile.open(TARBALL, "r:gz") as tar:
        members = []
        for m in tar:                                   # the lists come first or last; read all
            if not m.isfile():
                continue
            name = m.name.removeprefix("./")
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name] = set(tar.extractfile(m).read().decode().split())
            elif name.endswith(".wav"):
                members.append((name, tar.extractfile(m).read()))
    for name, data in members:
        x = read_wav(data)
        if x is None:
            bad += 1
            continue
        folder = name.split("/")[0]
        if folder == "_background_noise_":
            a, b = int(len(x) * 0.8), int(len(x) * 0.9)
            noise["noise_train"].append(x[:a])
            noise["noise_tune"].append(x[a:b])
            noise["noise_test"].append(x[b:])
            continue
        if folder not in WORDS:
            continue
        part = ("test_c" if name in lists["testing_list.txt"] else
                "sc_tune" if name in lists["validation_list.txt"] else "sc_train")
        one = np.zeros(SAMPLES, dtype=np.int16)          # pad to 1 s
        one[: min(len(x), SAMPLES)] = x[:SAMPLES]
        speaker = name.split("/")[1].split("_nohash_")[0]
        clips[part].append((folder, speaker, name, one))
    for part, rows in clips.items():
        np.save(OUT / f"{part}.npy", np.stack([r[3] for r in rows]))
        np.save(OUT / f"{part}_found.npy", np.ones(len(rows), dtype=bool))
        with open(OUT / f"{part}.tsv", "w") as f:
            f.write("word\tspeaker\tclip\n")
            f.writelines(f"{w}\t{s}\t{c}\n" for w, s, c, _ in rows)
        print(f"{part}: {len(rows)} clips, {len({r[1] for r in rows})} speakers, {len({r[0] for r in rows})} words")
    for part, pieces in noise.items():
        np.save(OUT / f"{part}.npy", np.concatenate(pieces))
        print(f"{part}: {sum(map(len, pieces)) / SAMPLES:.0f} s")
    print(f"bad wav: {bad}")


if __name__ == "__main__":
    main()
