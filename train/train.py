"""Step 1 training: teach both encoders to match a clip to its word.

Run:  uv run python -I train.py

Each step:
  1. Take a batch of 1 s training clips.
  2. Put each one at a random place inside a 1.5 s window and add some noise
     (spec, Training rule 2: "the word moves around inside the 1.5 s").
  3. Score every clip against ALL training words (2,000 options), softmax,
     and use cross-entropy: the loss is small when the right word gets most of
     the confidence. This is a big version of the spec's "right word + random
     words" practice list.
After each pass over the data (epoch), score the 10-option tune lists.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
from model import SAMPLE_RATE, WINDOW_SAMPLES, Matcher, count_params, phones_to_ids

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "audio-decider-data" / "step1" / "checkpoints"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

EPOCHS = 12
BATCH = 256
LR = 2e-3
SEED = 0
CLIP = SAMPLE_RATE                                    # 1 s clips
MAX_SHIFT = WINDOW_SAMPLES - CLIP                     # 0.5 s of room to move the word


def to_float(x_int16):
    return x_int16.float() / 32768.0


def center(x_int16):
    """[B, 16000] int16 -> [B, 24000] float, clip in the middle, no noise (for scoring)."""
    x = to_float(x_int16)
    pad = MAX_SHIFT // 2
    return F.pad(x, (pad, MAX_SHIFT - pad))


def augment(x_int16):
    """[B, 16000] int16 -> [B, 24000] float: random place, random loudness, random noise."""
    b = x_int16.shape[0]
    x = to_float(x_int16) * torch.empty(b, 1, device=x_int16.device).uniform_(0.3, 1.5)
    shift = torch.randint(0, MAX_SHIFT + 1, (b, 1), device=x.device)
    pos = shift + torch.arange(CLIP, device=x.device)            # where each sample goes
    window = torch.zeros(b, WINDOW_SAMPLES, device=x.device).scatter_(1, pos, x)
    # Noise 5 to 40 dB quieter than the word (bigger dB = quieter noise).
    rms = x.pow(2).mean(1, keepdim=True).sqrt() + 1e-4
    snr_db = torch.empty(b, 1, device=x.device).uniform_(5, 40)
    noise = torch.randn_like(window) * rms * 10 ** (-snr_db / 20)
    return window + noise


def quick_tune_score(model, vocab_words, vocab_sounds, tune):
    """Right-on-top on 10-option lists over the tune clips (no interval; see evaluate.py)."""
    from evaluate import confidences, option_lists
    audio, words, _ = tune
    conf = confidences(model, audio, option_lists(words, vocab_words), vocab_sounds)
    return float((conf.argmax(1) == 0).mean())


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    CKPT.mkdir(parents=True, exist_ok=True)
    data.build()
    vocab_words, sounds = data.vocab()
    vocab_sounds = [sounds[w] for w in vocab_words]
    word_ids = phones_to_ids(vocab_sounds).to(DEVICE)              # all 2,000 words
    audio, words, _ = data.load("train")
    index = {w: i for i, w in enumerate(vocab_words)}
    labels = torch.tensor([index[w] for w in words])
    tune = data.load("tune")

    model = Matcher().to(DEVICE)
    print(f"device {DEVICE}  train clips {len(words)}  words {len(vocab_words)}")
    print(f"params: sound encoder {count_params(model.sound):,}  word encoder {count_params(model.word):,}")

    steps_per_epoch = len(words) // BATCH
    total = EPOCHS * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    # Learning rate: warm up for 3% of steps, then slide down along a cosine curve.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / (0.03 * total)) * 0.5 * (1 + math.cos(math.pi * s / total)))

    best, start = 0.0, time.time()
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(words))
        loss_sum = right = seen = 0
        for step in range(steps_per_epoch):
            idx = np.sort(order[step * BATCH:(step + 1) * BATCH])  # sorted = faster disk reads
            wav = augment(torch.from_numpy(audio[idx]).to(DEVICE))
            y = labels[idx].to(DEVICE)
            scores = model.scores(wav, word_ids)                   # [B, 2000]
            loss = F.cross_entropy(scores, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            right += (scores.argmax(1) == y).sum().item()
            seen += len(idx)
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.3f}", flush=True)
        acc = quick_tune_score(model, vocab_words, vocab_sounds, tune)
        mins = (time.time() - start) / 60
        print(f"epoch {epoch}: train loss {loss_sum / seen:.3f}  train top-1 of 2000 {right / seen:.3f}  "
              f"tune right-on-top (10 options) {acc:.4f}  scale {model.log_scale.exp().item():.1f}  "
              f"{mins:.1f} min", flush=True)
        state = {"model": model.state_dict(), "epoch": epoch, "tune": acc, "minutes": mins}
        torch.save(state, CKPT / "last.pt")
        if acc > best:
            best = acc
            torch.save(state, CKPT / "best.pt")
    print(f"done: best tune right-on-top {best:.4f}, {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
