"""Shared setup for the spec tests. DRAFT: awaiting owner review, not locked.

Public interface under test (from the task brief, not yet built):
    score(audio, options) -> dict[str, float]
      audio:   path to a WAV clip (spec rule 4: "It also takes WAV clips up to 2 seconds")
      options: list of option words
      returns: one confidence per option, plus "none"
    Bad input raises an exception with a clear message (rule 6).

Where score() lives is not decided. Set AUDIO_DECIDER_SCORE="module:function";
the default "audio_decider:score" is a placeholder.

Recorded clips (a person saying "wife", a cough, TV talk, ...) are the spec's
"Our own clips ... Ask each person first". Where they live is open (issue #5,
question 4). Until decided they are looked up in AUDIO_DECIDER_CLIPS, default
tests/spec/clips/. A missing clip FAILS the test; it is never skipped.
"""

import importlib
import os
import random
import struct
import wave
from pathlib import Path

import pytest

RATE = 16_000  # spec, "Parts": 16 kHz sound
CLIPS = Path(os.environ.get("AUDIO_DECIDER_CLIPS", Path(__file__).parent / "clips"))


def load(env: str, default: str):
    target = os.environ.get(env, default)
    module, func = target.split(":")
    try:
        return getattr(importlib.import_module(module), func)
    except (ImportError, AttributeError) as e:
        pytest.fail(f"{env}: nothing at {target!r}: {e}")


@pytest.fixture
def score():
    return load("AUDIO_DECIDER_SCORE", "audio_decider:score")


@pytest.fixture
def cpp_score():
    """The C++ program, behind the same score(audio, options) shape.
    How tests call the binary is not decided; the default is a placeholder."""
    return load("AUDIO_DECIDER_CPP_SCORE", "audio_decider_cpp:score")


def write_wav(path: Path, samples: list[int]) -> Path:
    """16 kHz mono 16-bit WAV."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


@pytest.fixture
def silence(tmp_path) -> Path:
    return write_wav(tmp_path / "silence.wav", [0] * int(1.5 * RATE))


@pytest.fixture
def noise(tmp_path) -> Path:
    rng = random.Random(0)
    return write_wav(
        tmp_path / "noise.wav", [rng.randint(-3000, 3000) for _ in range(int(1.5 * RATE))]
    )


@pytest.fixture
def clip():
    def get(name: str) -> Path:
        path = CLIPS / f"{name}.wav"
        if not path.exists():
            pytest.fail(f"recorded clip missing: {path} (issue #5, question 4)")
        return path

    return get


def top(result: dict) -> str:
    return max(result, key=result.get)
