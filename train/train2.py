"""Step 2 training: many more words, `none`, sound-alikes, words said alone, all pronunciations.

Run:  uv run python train2.py

Each step takes a batch of:
  - 224 speech clips: about 90% MSWC (words cut from sentences), 10% Speech Commands
    (words said alone; spec, Training rule 3). Each clip is moved around inside the
    1.5 s window, with Gaussian or real background noise added (rule 2).
  - 32 "nothing said" windows: background noise at a random loudness, or near-silence.

Two losses, added together:
  A. Word loss (speech clips only): score each clip against the step's words (right
     words, list options and 2,000 random vocabulary words; best of each word's
     pronunciations). Cross-entropy where any homophone of the right word
     also counts as right. This teaches the encoders to tell words apart.
  B. List loss (all clips): the spec's practice lists (Training table). Each clip gets a
     10-option list plus `none`:
       - right word + 9 random words, or right word + its 9 nearest sound-alikes (half each);
       - 30% of speech clips: the right word is swapped out, so `none` is right;
       - every "nothing said" window: 10 random words, `none` is right.
     This teaches `none` and the hard sound-alike cases.
Hidden words are not in the vocabulary, so they never go in (rule 4).
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sets2
from evaluate2 import NONE, N_OPTIONS, Universe, run_all
from model import Matcher, count_params, phones_to_ids
from train import CLIP, MAX_SHIFT, to_float
from words import load_prons

ROOT = Path(__file__).resolve().parents[2]
STEP2 = ROOT / "audio-decider-data" / "step2"
CKPT = STEP2 / "checkpoints"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

EPOCHS = 3
N_SPEECH, N_QUIET = 224, 32
SC_SHARE = 0.1               # share of speech clips from Speech Commands
P_ALIKE = 0.5                # share of lists made of sound-alikes
P_DROP = 0.3                 # share of speech lists with the right word swapped out
P_DROP_ALIKE = None          # None: lists with the right word left out use P_ALIKE too
N_NEGATIVES = 2000           # random vocabulary words added to the word loss each step
LR = 2e-3
SEED = 0

# Step 2b (owner, after step 2: "train more for none first"): continue from the
# step 2 model with many more sound-alike lists where the right word is left out.
# Speech lists then are: right word in 55% (half sound-alikes), `none` with
# sound-alikes 36% (was 15%), `none` with random words 9% (was 15%).
# Run:  uv run python train2.py --from <step 2 checkpoint>
MORE_NONE = dict(EPOCHS=1, LR=5e-4, P_DROP=0.45, P_DROP_ALIKE=0.8, SEED=1)

# Step 3, Conformer round (owner: "sure try the conformer"): same data, lists and passes as v1,
# only the sound encoder is a small Conformer. Peak LR 1e-3 (attention is less stable at 2e-3).
# Run:  uv run python train2.py --conformer      (checkpoints go to step3c/, v1 is untouched)
ARCH = "cnn"
CONFORMER = dict(ARCH="conformer", LR=1e-3, CKPT=ROOT / "audio-decider-data" / "step3c" / "checkpoints")

# Accuracy round (owner: "Go", one combined run): continue from the Conformer for 6 more passes (9 in all) with a
# fresh LR schedule, more sound-alike lists (60% all sound-alikes, 20% some, 20% random), every clip's 10
# sound-alikes in the word loss, small speed changes and a light SpecAugment.
# Run:  uv run python train2.py --round <step 3c checkpoint>      (then fit_none.py)
SPEED = 0.0                  # clips are played up to this share faster or slower
SPEC_MASK = None             # (bands, moments): longest masked strip, on half the clips
P_MIX = 0.0                  # share of lists with 1 to 9 sound-alikes, the rest random
ALIKES_IN_WORD_LOSS = False
ROUND = dict(ARCH="conformer", EPOCHS=6, LR=7e-4, SEED=2, P_ALIKE=0.6, P_MIX=0.2, SPEED=0.1, SPEC_MASK=(10, 5),
             ALIKES_IN_WORD_LOSS=True, N_NEGATIVES=1000,
             CKPT=ROOT / "audio-decider-data" / "accuracy" / "checkpoints")

# Whisper round (owner, 2026-12-23): the Whisper-tiny encoder as the sound encoder, with the same lists, noise and
# number of passes as ROUND. Lower LR, because the encoder starts pretrained. Start file: whisper.py.
# Run:  uv run python train2.py --whisper <start.pt>      (run it again after a stop: it goes on from the last full pass)
RESUME = False
WHISPER = dict(ROUND, ARCH="whisper", LR=3e-4, SEED=3, RESUME=True, CKPT=ROOT / "audio-decider-data" / "whisper" / "checkpoints")
# Distillation (owner, 2026-12-23): the same Conformer goes on from cc8cb6c, and also learns to give the scores of the
# fine-tuned Whisper-tiny teacher. Loss = half the usual loss + half "match the teacher", both scores softened by KD_T.
# The teacher heard exactly the same audio (same clips, place, noise, speed): distill.py caches its sound vectors first.
# Run:  uv run python train2.py --distill <cc8cb6c checkpoint>      (after distill.py; goes on after a stop, as above)
TEACHER = False
KD_SHARE, KD_T = 0.5, 2.0
DISTILL = dict(ROUND, TEACHER=True, LR=5e-4, SEED=4, RESUME=True,
               CKPT=ROOT / "audio-decider-data" / "distill" / "checkpoints")
CONFIGS = {"--from": MORE_NONE, "--round": ROUND, "--whisper": WHISPER, "--distill": DISTILL}


def change_speed(x, amount):
    """[B, 16000] -> the same length, each clip played up to `amount` faster or slower around its middle.
    A slower clip loses its outer edges (at most 5% each side at 0.1); a faster one gets silence there."""
    b, n = x.shape
    rate = 1 + torch.empty(b, 1, device=x.device).uniform_(-amount, amount)
    at = (torch.arange(n, device=x.device) - n / 2) * rate + n / 2
    inside = (at >= 0) & (at < n - 1)
    lo = at.clamp(0, n - 2).floor()
    frac, lo = at - lo, lo.long()
    return (x.gather(1, lo) * (1 - frac) + x.gather(1, lo + 1) * frac) * inside


def mask_spec(spec, bands, moments):
    """Light SpecAugment: on half the clips, one strip of bands and one of moments become 0 (the clip's mean)."""
    b, _, f, t = spec.shape
    for size, longest, shape in [(f, bands, (b, 1, f, 1)), (t, moments, (b, 1, 1, t))]:
        width = torch.randint(0, longest + 1, (b, 1), device=spec.device) * (torch.rand(b, 1, device=spec.device) < 0.5)
        start = (torch.rand(b, 1, device=spec.device) * (size - width)).long()
        at = torch.arange(size, device=spec.device)
        spec = spec.masked_fill(((at >= start) & (at < start + width)).view(shape), 0.0)
    return spec


def place(x, noise_bank):
    """[B, 16000] float clips -> [B, 24000]: random place, loudness and noise."""
    b, dev = x.shape[0], x.device
    if SPEED:
        x = change_speed(x, SPEED)
    x = x * torch.empty(b, 1, device=dev).uniform_(0.3, 1.5)
    pos = torch.randint(0, MAX_SHIFT + 1, (b, 1), device=dev) + torch.arange(CLIP, device=dev)
    window = torch.zeros(b, CLIP + MAX_SHIFT, device=dev).scatter_(1, pos, x)
    rms = x.pow(2).mean(1, keepdim=True).sqrt() + 1e-4
    noise = torch.randn_like(window)
    real = torch.rand(b, device=dev) < 0.5                      # half get real noise instead
    noise[real] = noise_cut(noise_bank, int(real.sum()))
    noise = noise / (noise.pow(2).mean(1, keepdim=True).sqrt() + 1e-6)
    snr_db = torch.empty(b, 1, device=dev).uniform_(5, 40)
    return window + noise * rms * 10 ** (-snr_db / 20)


def noise_cut(bank, n):
    """n random 1.5 s pieces of the background-noise recordings."""
    start = torch.randint(0, len(bank) - CLIP - MAX_SHIFT, (n, 1), device=bank.device)
    return bank[start + torch.arange(CLIP + MAX_SHIFT, device=bank.device)]


def quiet_windows(bank, n):
    """Nothing said: noise at a random loudness (0.1% to 100%), a quarter near-silent."""
    x = noise_cut(bank, n) * 10 ** torch.empty(n, 1, device=bank.device).uniform_(-3, 0)
    silent = torch.rand(n, device=bank.device) < 0.25
    x[silent] = torch.randn(int(silent.sum()), x.shape[1], device=bank.device) * 1e-4
    return x


def make_batch_lists(labels, uni: Universe, rng):
    """labels [B] word index, or -1 for "nothing said" -> options [B, 10], target [B]."""
    V = len(uni.words)
    options = rng.integers(0, V, (len(labels), N_OPTIONS))
    target = np.full(len(labels), NONE)
    for c, r in enumerate(labels):
        if r < 0:
            continue                                            # 10 random words, `none`
        drop = rng.random() < P_DROP
        p_alike = P_DROP_ALIKE if drop and P_DROP_ALIKE is not None else P_ALIKE
        kind = rng.random()
        others = uni.alikes[r] if kind < p_alike else options[c]
        if p_alike <= kind < p_alike + P_MIX:
            others = np.r_[rng.permutation(uni.alikes[r])[:rng.integers(1, N_OPTIONS)], options[c]]
        # shortcut: a random distractor that is a homophone of the right word is
        # replaced by its neighbour index; rare, and good enough for practice lists.
        others = [w if w not in uni.homo[r] else (w + 1) % V for w in others]
        if drop:
            options[c] = others[:N_OPTIONS]                     # right word left out
        else:
            options[c] = [r, *others[:N_OPTIONS - 1]]
            target[c] = 0
    return options, target


class Clips:
    """The training clips and noise, and how one step's audio is made from them."""

    def __init__(self, uni):
        self.mswc, self.mswc_rows, words, _ = sets2.load("train")
        self.sc, self.sc_rows, sc_words, _ = sets2.load("sc_train")
        self.mswc_labels = np.array([uni.index[w] for w in words])
        self.sc_labels = np.array([uni.index[w] for w in sc_words])
        self.noise = torch.from_numpy(np.load(sets2.OUT / "noise_train.npy")).float().to(DEVICE) / 32768
        self.n_sc = int(N_SPEECH * SC_SHARE)
        self.n_mswc = N_SPEECH - self.n_sc
        self.steps = len(self.mswc_rows) // self.n_mswc

    def batch(self, order, step, rng):
        """-> audio [256, 24000], word labels [256] (-1 = nothing said)"""
        mi = np.sort(order[step * self.n_mswc:(step + 1) * self.n_mswc])
        si = np.sort(rng.choice(len(self.sc_rows), self.n_sc, replace=False))
        clips = np.concatenate([self.mswc[self.mswc_rows[mi]], self.sc[self.sc_rows[si]]])
        labels = np.concatenate([self.mswc_labels[mi], self.sc_labels[si], np.full(N_QUIET, -1)])
        wav = torch.cat([place(to_float(torch.from_numpy(clips).to(DEVICE)), self.noise),
                         quiet_windows(self.noise, N_QUIET)])
        return wav, labels

    def repeatable_batch(self, epoch, step):
        """The same audio every time for one (epoch, step): the teacher and the student must hear the same."""
        if getattr(self, "epoch", None) != epoch:
            self.epoch, self.order = epoch, np.random.default_rng([SEED, epoch]).permutation(len(self.mswc_rows))
        torch.manual_seed(SEED * 10**6 + epoch * 10**5 + step)
        return self.batch(self.order, step, np.random.default_rng([SEED, epoch, step]))


def match_teacher(student, teacher):
    """How far the student's softened confidences are from the teacher's (KL), per clip. T^2 keeps its pull the
    same size whatever KD_T is (Hinton et al. 2015)."""
    return KD_T ** 2 * F.kl_div((student / KD_T).log_softmax(1), (teacher / KD_T).log_softmax(1),
                                reduction="batchmean", log_target=True)


def main():
    start_from = sys.argv[2] if sys.argv[1:2] and sys.argv[1] in CONFIGS else None
    if start_from:
        globals().update(CONFIGS[sys.argv[1]])
    if sys.argv[1:2] == ["--conformer"]:
        globals().update(CONFORMER)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    CKPT.mkdir(parents=True, exist_ok=True)
    uni = Universe(sets2.word_lists()["vocab"], load_prons(), cache=STEP2 / "alikes_vocab.npy")
    pron_ids = phones_to_ids(uni.table.prons).to(DEVICE)
    homophones = uni.table.homophones.to(DEVICE)
    table = uni.table

    data = Clips(uni)

    model = Matcher(ARCH).to(DEVICE)
    if start_from:
        model.load_state_dict(torch.load(start_from, map_location=DEVICE)["model"])
        print(f"continuing from {start_from} with {CONFIGS[sys.argv[1]]}")
    print(f"arch {ARCH}  LR {LR}  checkpoints {CKPT}")
    print(f"device {DEVICE}  MSWC clips {len(data.mswc_rows)}  Speech Commands clips {len(data.sc_rows)}  "
          f"words {len(uni.words)}  pronunciations {len(uni.table.prons)}")
    print(f"params: sound {count_params(model.sound):,}  word {count_params(model.word):,}  "
          f"none {count_params(model.none):,}")

    if TEACHER:
        import distill
        teacher = distill.Teacher(pron_ids)
    steps_per_epoch = data.steps
    total = EPOCHS * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / (0.03 * total)) * 0.5 * (1 + math.cos(math.pi * s / total)))

    first = 0
    if RESUME and (CKPT / "last.pt").exists():
        saved = torch.load(CKPT / "last.pt", map_location=DEVICE)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        first = saved["epoch"] + 1
        torch.manual_seed(SEED + 100 * first)
        rng = np.random.default_rng(SEED + 100 * first)
        print(f"going on from {CKPT / 'last.pt'}, pass {first}")

    start = time.time()
    for epoch in range(first, EPOCHS):
        model.train()
        order = rng.permutation(len(data.mswc_rows))
        sums = np.zeros(3)
        for step in range(steps_per_epoch):
            wav, labels = data.repeatable_batch(epoch, step) if TEACHER else data.batch(order, step, rng)
            options, target = make_batch_lists(labels, uni, rng)

            # Words used this step: right words and their homophones, every list option,
            # and N_NEGATIVES random words. Encoding all 17k pronunciations every step
            # would take 1.2 s; this takes about 0.2 s.
            used = np.zeros(len(uni.words), dtype=bool)
            speech = labels[:N_SPEECH]
            used[uni.table.homophones[speech].numpy().ravel()] = True
            used[options.ravel()] = True
            if ALIKES_IN_WORD_LOSS:
                used[uni.alikes[speech].ravel()] = True
            used[rng.choice(len(uni.words), N_NEGATIVES, replace=False)] = True
            used_t = torch.from_numpy(used).to(DEVICE)
            pron_used = torch.from_numpy(used[uni.table.pron_word.numpy()]).to(DEVICE)

            spec = model.spec(wav)
            if SPEC_MASK:
                spec = mask_spec(spec, *SPEC_MASK)
            s = model.sound(spec)                                  # [B, 128]
            w = torch.zeros(len(pron_ids), s.shape[1], device=DEVICE)
            w[pron_used] = model.word(pron_ids[pron_used])         # unused words stay 0
            word_scores = table.word_scores(s @ w.T)               # [B, V] cosine
            # A. word loss over the words used this step, speech clips only
            y = torch.from_numpy(speech).to(DEVICE)
            logits = (word_scores[:N_SPEECH] * model.scale()).masked_fill(~used_t, float("-inf"))
            right = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, homophones[y], True)
            loss_a = (logits.logsumexp(1) - logits.masked_fill(~right, float("-inf")).logsumexp(1)).mean()
            # B. list loss with `none`
            list_logits = model.option_scores(s, word_scores, torch.from_numpy(options).to(DEVICE))
            loss_b = F.cross_entropy(list_logits, torch.from_numpy(target).to(DEVICE))
            loss = loss_a + loss_b
            if TEACHER:
                t = teacher.sound_vectors(epoch, step, wav if step == 0 else None)
                t_words = table.word_scores(t @ teacher.word_vectors.T)
                t_list = teacher.model.option_scores(t, t_words, torch.from_numpy(options).to(DEVICE))
                t_logits = t_words[:N_SPEECH][:, used_t] * teacher.model.scale()
                kd = match_teacher(logits[:, used_t], t_logits) + match_teacher(list_logits, t_list)
                loss = (1 - KD_SHARE) * loss + KD_SHARE * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            sums += [loss_a.item(), loss_b.item(), 1]
            if step % 500 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} word loss {loss_a.item():.3f} "
                      f"list loss {loss_b.item():.3f}  {f'teacher gap {kd.item():.3f}  ' if TEACHER else ''}{(time.time() - start) / 60:.1f} min", flush=True)
        mins = (time.time() - start) / 60
        torch.save({"model": model.state_dict(), "epoch": epoch, "minutes": mins, "arch": ARCH,
                    "opt": opt.state_dict(), "sched": sched.state_dict()}, CKPT / "tmp.pt")
        (CKPT / "tmp.pt").replace(CKPT / "last.pt")         # a stop while saving cannot break the last good file
        res, _ = run_all(model, max_clips=2000)
        print(f"epoch {epoch}: word loss {sums[0] / sums[2]:.3f} list loss {sums[1] / sums[2]:.3f} "
              f"scale {model.scale().item():.1f} {mins:.1f} min | quick tune: "
              + "  ".join(f"{k} {v['right']:.3f}" for k, v in res.items()), flush=True)
    print(f"done: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
