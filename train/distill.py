"""Distillation (owner, 2026-12-23): cache what the teacher (the fine-tuned Whisper-tiny) hears in every training step.

Run:  uv run python distill.py      (about 1.9 GB; run it again after a stop: it goes on from the last full pass)
      then train2.py --distill

What is cached: the teacher's sound vector (128 numbers) of every augmented clip of every pass. Its soft scores for ANY
option list, and its `none` score, follow exactly from that vector and the teacher's fixed word vectors, so one small
cache serves the word loss (thousands of words) and the 10-option lists. Training clips only.
"""

import hashlib
import json

import numpy as np
import torch

import train2
from evaluate2 import Universe, load_model
from words import load_prons

TEACHER = train2.ROOT / "audio-decider-data" / "whisper" / "checkpoints" / "last.pt"
OUT = train2.ROOT / "audio-decider-data" / "distill" / "cache"


def about():
    """What the cache depends on. Another teacher or other settings must not reuse it."""
    c = train2.DISTILL
    return {"teacher": hashlib.sha256(TEACHER.read_bytes()).hexdigest(), "seed": c["SEED"], "speed": c["SPEED"]}


class Teacher:
    """The frozen teacher, with its sound vectors read from the cache."""

    @torch.no_grad()
    def __init__(self, pron_ids):
        assert json.loads((OUT / "about.json").read_text()) == about(), "the cache is from another teacher or settings"
        self.model = load_model(TEACHER).eval().requires_grad_(False)
        self.word_vectors = self.model.word(pron_ids)

    @torch.no_grad()
    def sound_vectors(self, epoch, step, wav=None):
        """-> [256, 128]. With wav: also check that the cache was made from this very audio."""
        s = torch.from_numpy(np.load(OUT / f"pass{epoch}.npy", mmap_mode="r")[step].astype(np.float32)).to(train2.DEVICE)
        if wav is not None:
            gap = (self.model.sound(self.model.spec(wav)) - s).abs().max().item()
            assert gap < 0.01, f"pass {epoch} step {step}: the cache does not match the audio (gap {gap:.3f})"
        return s


@torch.no_grad()
def main():
    train2.__dict__.update(train2.DISTILL)
    OUT.mkdir(parents=True, exist_ok=True)
    note = OUT / "about.json"
    assert not note.exists() or json.loads(note.read_text()) == about(), f"{OUT} holds another teacher's cache"
    note.write_text(json.dumps(about()))
    data = train2.Clips(Universe(train2.sets2.word_lists()["vocab"], load_prons(), cache=train2.STEP2 / "alikes_vocab.npy"))
    model = load_model(TEACHER).eval()
    for epoch in range(train2.EPOCHS):
        done = OUT / f"pass{epoch}.npy"
        if done.exists():
            continue
        out = np.empty((data.steps, train2.N_SPEECH + train2.N_QUIET, 128), dtype=np.float16)
        for step in range(data.steps):
            wav, _ = data.repeatable_batch(epoch, step)
            out[step] = model.sound(model.spec(wav)).cpu().numpy()
        np.save(OUT / "tmp.npy", out)
        (OUT / "tmp.npy").replace(done)
        print(f"pass {epoch} cached", flush=True)


if __name__ == "__main__":
    main()
