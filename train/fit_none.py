"""Accuracy round, second part of training: a `none` score that also sees the option list.

Run:  uv run python fit_none.py <checkpoint> <out.pt>
      uv run python fit_none.py --shift <out.pt> <its tune_logits.npz>      (then evaluate2.py again)

--shift sets how eager `none` is, on tune clips, by a rule written before the new model was scored: add the largest
number <= 0 to the `none` score that puts known random lists at 95% (the spec's "right on top" goal). 0 if already there.

The old `none` part looks at the sound vector alone, so it cannot tell "the best option fits well" from "a word
that is not listed fits better". Here the encoders are frozen and only a new small `none` part is trained
(model.ListNone). Besides the sound vector it sees three numbers about the list:
  top     cosine of the best option
  margin  best option minus second best
  bank    cosine of the best word that is NOT listed, out of every pronunciation in the sounds
          dictionary, minus `top`. Pronunciations of the listed words are left out, so a homophone never competes.
None of the three depends on the order of the options (rule 10).

Training data: training clips only (group 1 and Speech Commands' training list), with the same noise, shift and
speed changes as train2.py, and the same practice lists. Tune clips are only scored, never fit on.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

import sets2
import train2
from evaluate2 import NONE, Universe, load_model, load_raw
from model import Bank, ListNone, phones_to_ids
from train import to_float
from words import load_prons

N_MSWC, N_SC, N_QUIET = 200_000, 20_000, 20_000
STEPS, BATCH, LR = 6000, 1024, 2e-3
P_ONE_CLOSE = 0.3            # share of left-out lists that get one sound-alike and 9 random words


@torch.no_grad()
def sound_vectors(model, rng):
    """Sound vectors of augmented training clips and quiet windows -> [N, 128], word label (-1 = nothing said)."""
    noise = torch.from_numpy(np.load(sets2.OUT / "noise_train.npy")).float().to(train2.DEVICE) / 32768
    vecs, labels = [], []
    for name, n in [("train", N_MSWC), ("sc_train", N_SC)]:
        audio, rows, words, _ = sets2.load(name)
        pick = np.sort(rng.choice(len(rows), n, replace=False))
        for i in range(0, n, 512):
            clips = torch.from_numpy(audio[rows[pick[i:i + 512]]]).to(train2.DEVICE)
            vecs.append(model.sound(model.spec(train2.place(to_float(clips), noise))).cpu())
        labels += [words[k] for k in pick]
    for _ in range(0, N_QUIET, 500):
        vecs.append(model.sound(model.spec(train2.quiet_windows(noise, 500))).cpu())
    return torch.cat(vecs), labels


def practice_lists(labels, uni, rng):
    options, target = train2.make_batch_lists(labels, uni, rng)
    for c in np.flatnonzero((target == NONE) & (labels >= 0)):
        if rng.random() < P_ONE_CLOSE:
            options[c] = rng.integers(0, len(uni.words), options.shape[1])
            options[c, 0] = uni.alikes[labels[c], rng.integers(0, 3)]
            options[c][np.isin(options[c], list(uni.homo[labels[c]]))] = uni.alikes[labels[c], 9]
    return options, target


def fit(model, vecs, labels, uni, seed=0):
    """-> a trained ListNone. The option scores are fixed; only `none` learns."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    bank = Bank(model, uni.words, load_prons())
    # Word vectors per pronunciation, plus a dummy row for the table's unused slots: all zeros, cosine set to -1.
    word_vecs = F.pad(model.word(phones_to_ids(uni.table.prons).to(dev)).detach(), (0, 0, 0, 1))
    table = uni.table.table.to(dev)
    head = ListNone().to(dev).train()
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    scale, vecs = model.scale().detach(), vecs.to(dev)
    for step in range(STEPS):
        pick = rng.integers(0, len(vecs), BATCH)
        options, target = practice_lists(labels[pick], uni, rng)
        s, o = vecs[torch.from_numpy(pick).to(dev)], torch.from_numpy(options).to(dev)
        with torch.no_grad():
            slots = table[o]                                           # [B, 10, pronunciations]
            cos = torch.einsum("bd,bokd->bok", s, word_vecs[slots])
            cos = cos.masked_fill(slots == len(word_vecs) - 1, -1.0).amax(2)
            best = bank.best_unlisted(s, o)
        logits = torch.cat([cos * scale, head(s, cos, best)], 1)
        loss = F.cross_entropy(logits, torch.from_numpy(target).to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f"  step {step} loss {loss.item():.3f}", flush=True)
    return head.eval()


def shift(ckpt, logits_npz):
    logits, target, _, _ = load_raw(logits_npz)["known_random"]
    for b in np.arange(0, -6, -0.05):
        moved = logits.copy()
        moved[:, NONE] += b
        if (moved.argmax(1) == target).mean() >= 0.95:
            break
    else:
        raise SystemExit("stop: no shift down to -6 reaches 95%")
    saved = torch.load(ckpt, map_location="cpu")
    saved["model"]["none.net.2.bias"] += b
    torch.save(saved, ckpt)
    print(f"none shifted by {b:.2f}")


def main():
    if sys.argv[1] == "--shift":
        return shift(*sys.argv[2:4])
    ckpt, out = sys.argv[1:3]
    train2.__dict__.update({k: v for k, v in train2.ROUND.items() if k != "CKPT"})    # same lists and augmentation
    model = load_model(ckpt).eval()
    uni = Universe(sets2.word_lists()["vocab"], load_prons(), cache=train2.STEP2 / "alikes_vocab.npy")
    vecs, words = sound_vectors(model, np.random.default_rng(0))
    labels = np.r_[[uni.index[w] for w in words], np.full(len(vecs) - len(words), -1)]
    model.none = fit(model, vecs, labels, uni)
    torch.save({"model": model.state_dict()}, out)


if __name__ == "__main__":
    main()
