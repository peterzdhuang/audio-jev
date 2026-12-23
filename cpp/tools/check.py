"""Run the C++ program and Python on the same clips and the same model, and check the spec rules.

    uv run check.py [models_dir]        (default: ../models, made by export_random.py)

models_dir holds the ONNX files, scale.txt and weights.pt (the same weights for PyTorch).
Python scores the product's way (train/model.py option_scores): every pronunciation of an option,
the best one wins, then `none` last in the softmax. So rule 16 covers `none` too. One clip is
near silence, where `none` should be large (rule 12 is not judged here, only C++ vs Python).

Rule 16: top option matches Python on every clip; confidences differ by at most 0.01. Run twice:
  A. C++ gets the spectrogram Python made: checks everything after the spectrogram.
  B. C++ makes its own with TemporaryLogMel (stand-in until open question #1): the whole path,
     plus the largest gap between the two spectrograms.
Also rules 5, 6, 9, 10, 11 on the C++ program (rule 6: each bad input gives a clear error).
"""

import csv
import json
import random
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import torch

CPP = Path(__file__).resolve().parents[1]
ROOT = CPP.parents[1]                                   # holds audio-decider and audio-decider-data
sys.path.insert(0, str(CPP.parent / "train"))
from model import WINDOW_SAMPLES, Bank, ListNone, Matcher, phones_to_ids  # noqa: E402
from words import WordTable, load_prons  # noqa: E402

BIN = CPP / "build" / "audio_decider"
DICT = ROOT / "audio-decider-data" / "raw" / "cmudict" / "cmudict.dict"
CHUNKS = ROOT / "audio-decider-data" / "step1" / "chunks"
WORK = CPP / "build" / "check"
TOLERANCE = 0.01                                        # rule 16

# Clip word -> options. Sound-alikes on purpose (issue #9 notes), plus the spec's tricky cases.
LISTS = {
    "wife": ["wifi", "wife", "billing", "phone"],
    "four": ["one", "two", "three", "four", "five"],
    "for": ["four", "five"],
    "five": ["five", "fine", "nine", "wifi"],
    "internet": ["internet", "wifi", "billing", "phone"],
}
N_RANDOM = 5                                            # more clips, each with 10 random known words


def write_wav(path, samples_int16):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(np.asarray(samples_int16, dtype="<i2").tobytes())


def read_wav(path):
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def window(x_int16):
    """Clip in the middle of 1.5 s, like train.py center(). Clips over 1.5 s: issue #9 question 1."""
    assert len(x_int16) <= WINDOW_SAMPLES, "clips over 1.5 s wait on issue #9 question 1"
    x = torch.from_numpy(x_int16.astype(np.float32) / 32768.0)
    pad = (WINDOW_SAMPLES - len(x)) // 2
    return torch.nn.functional.pad(x, (pad, WINDOW_SAMPLES - len(x) - pad))


def pick_clips():
    """One clip per word in LISTS, then N_RANDOM more, from the prepared chunks (fixed seed)."""
    rng = random.Random(0)
    want, out = dict(LISTS), []
    for tsv in sorted(CHUNKS.glob("test_*.tsv")) + sorted(CHUNKS.glob("dev_*.tsv")):
        rows = list(csv.DictReader(open(tsv), delimiter="\t"))
        audio = np.load(tsv.with_suffix(".npy"), mmap_mode="r")
        for i, r in enumerate(rows):
            if r["word"] in want:
                out.append((r["word"], np.array(audio[i]), want.pop(r["word"])))
        if not want:
            for i in rng.sample(range(len(rows)), N_RANDOM):
                out.append((rows[i]["word"], np.array(audio[i]), None))
            silence = np.random.default_rng(0).normal(0, 3, 16000).astype(np.int16)   # near silence
            out.append(("silence", silence, ["wifi", "billing", "phone"]))
            return out
    sys.exit(f"no clips found for {sorted(want)}")


def cpp(spec, wav, options, dump=None):
    """spec: a Python-made spectrogram to use, or None to let C++ make it (and write it to dump)."""
    flags = ["--spec", spec] if spec else ["--dump-spectrogram", dump]
    r = subprocess.run([BIN, *flags, MODELS, DICT, wav, *options], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr.strip()


def load_model(models):
    return Matcher.from_weights(torch.load(Path(models) / "weights.pt")).eval()


def clip_lists():
    """[(word, int16 audio, options)]: the clips in LISTS, random lists of 10 known words, and silence."""
    known = [r["word"] for r in csv.DictReader(open(CPP.parent / "splits" / "known_words.tsv"), delimiter="\t")]
    rng = random.Random(1)
    out = []
    for word, audio, options in pick_clips():
        if options is None:
            options = rng.sample([w for w in known if w != word], 9) + [word]
            rng.shuffle(options)
        out.append((word, audio, options))
    return out


@torch.no_grad()
def python_confidences(m, prons, audio_int16, options, bank=None):
    """The product's confidences, the way training scores (train/model.py option_scores):
    best pronunciation per option, then `none` last. -> [options..., none]"""
    x = window(audio_int16)[None]
    table = WordTable(options, prons)
    s = m.sound(m.spec(x))
    word_scores = table.word_scores(s @ m.word(phones_to_ids(table.prons)).T)
    best = bank.best_unlisted(s, torch.tensor([[bank.index[o] for o in options]])) if bank else None
    return m.option_scores(s, word_scores, torch.arange(len(options))[None], best).softmax(-1)[0].tolist()


class DictionaryBank(Bank):
    """The word bank, for options given as words: built once, since it encodes the whole dictionary."""

    def __init__(self, m, prons):
        words = list(prons)
        super().__init__(m, words, prons)
        self.index = {w: i for i, w in enumerate(words)}


def main():
    global MODELS
    MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else CPP / "models"
    WORK.mkdir(parents=True, exist_ok=True)
    m = load_model(MODELS)
    prons = load_prons()
    bank = DictionaryBank(m, prons) if isinstance(m.none, ListNone) else None
    failures = []

    clips = []
    for n, (word, audio, options) in enumerate(clip_lists()):
        wav, spec = WORK / f"{n}_{word}.wav", WORK / f"{n}_{word}.f32"
        write_wav(wav, audio)
        audio = read_wav(wav)
        with torch.no_grad():
            m.spec(window(audio)[None])[0, 0].numpy().astype("<f4").tofile(spec)
        clips.append((wav, spec, options, python_confidences(m, prons, audio, options, bank)))

    for part, use_python_spec in [("A, Python spectrogram", True), ("B, C++ TemporaryLogMel", False)]:
        print(f"Rule 16 part {part}: C++ vs Python, same model")
        print(f"{'clip':<24} {'options':>7}  {'top Python':<13} {'top C++':<13} {'conf diff':>9} {'spec gap':>9}")
        worst = worst_spec = 0.0
        for wav, spec, options, py in clips:
            dump = spec.with_suffix(".cpp.f32")
            code, out, err = cpp(spec if use_python_spec else None, wav, options, dump)
            if code:
                failures.append(f"rule 16 {part}: C++ failed on {wav.name}: {err}")
                continue
            c = json.loads(out)
            names = options + ["none"]
            top_py, top_c = names[int(np.argmax(py))], max(c, key=c.get)
            diff = max(abs(c[o] - p) for o, p in zip(names, py))
            gap = 0.0 if use_python_spec else float(np.abs(np.fromfile(dump, "<f4") - np.fromfile(spec, "<f4")).max())
            worst, worst_spec = max(worst, diff), max(worst_spec, gap)
            print(f"{wav.name:<24} {len(options):>7}  {top_py:<13} {top_c:<13} {diff:>9.2e} {gap:>9.2e}")
            if top_py != top_c:
                failures.append(f"rule 16 {part}: top option differs on {wav.name}: {top_py} vs {top_c}")
            if diff > TOLERANCE:
                failures.append(f"rule 16 {part}: confidence differs by {diff} on {wav.name}")
        print(f"largest confidence difference: {worst:.2e} (limit {TOLERANCE}); "
              f"largest spectrogram gap: {worst_spec:.2e}\n")

    print("Rules 5, 6, 9, 10, 11 on the C++ program")
    spec, wav = WORK / "0_wife.f32", WORK / "0_wife.wav"
    (WORK / "broken.wav").write_bytes(b"RIFF this is not a wav file")
    write_wav(WORK / "empty.wav", [])
    write_wav(WORK / "long.wav", np.random.default_rng(0).integers(-3000, 3000, 40000))   # 2.5 s
    bad = {
        "broken file": (WORK / "broken.wav", ["wifi", "phone"]),
        "no sound data": (WORK / "empty.wav", ["wifi", "phone"]),
        "clip too long": (WORK / "long.wav", ["wifi", "phone"]),
        "too few options": (wav, ["wifi"]),
        "the same option twice": (wav, ["wifi", "Wi-Fi", "phone"]),
        "word missing from dictionary": (wav, ["wifi", "qzxvbn"]),
    }
    for name, (w, opts) in bad.items():
        code, out, err = cpp(spec, w, opts)
        ok = code != 0 and not out and err.startswith("error:")
        print(f"  rule 6, {name:<30} {'ok' if ok else 'FAIL'}  {err}")
        if not ok:
            failures.append(f"rule 6: {name} gave exit {code}, out {out!r}")

    base = json.loads(cpp(spec, wav, ["wifi", "billing", "phone"])[1])
    checks = {
        "rule 5, Wi-Fi same as wifi": json.loads(cpp(spec, wav, ["Wi-Fi", "billing", "phone"])[1]) == base,
        "rule 10, order does not matter": json.loads(cpp(spec, wav, ["phone", "wifi", "billing"])[1]) == base,
        "rule 11, same clip, same output": cpp(spec, wav, ["wifi", "billing", "phone"])[1] == cpp(spec, wav, ["wifi", "billing", "phone"])[1],
        "rule 9, adds up to 1 (+-1e-5)": abs(sum(base.values()) - 1) < 1e-5,
    }
    for name, ok in checks.items():
        print(f"  {name:<38} {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)

    print("\n" + ("PASS" if not failures else "FAIL\n" + "\n".join(failures)))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
