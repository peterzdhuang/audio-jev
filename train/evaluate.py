"""Step 1 score: "right on top" on known tune words (spec, "How we score it").

For each tune clip we build a list of 10 options: the right word plus 9 other
random known words. The clip counts as right when the right word gets the
highest confidence. Guessing would get 10%.

The 95% interval re-draws SPEAKERS and WORDS (not single clips), because clips
from one person, or of one word, are alike. Each re-draw picks speakers with
replacement and words with replacement; a clip's weight is
(times its speaker was picked) x (times its word was picked).

Run:  uv run python evaluate.py [checkpoint]   (default: last checkpoint, so the score is not picked by peeking)
"""

import json
import sys

import numpy as np
import torch

import data
from model import Matcher, phones_to_ids
from train import CKPT, DEVICE, center

N_OPTIONS = 10
LIST_SEED = 7
BOOT_SEED = 11
N_BOOT = 1000


def option_lists(words_of_clips, vocab_words):
    """For each clip: 10 vocab indices, the right one first. Fixed by LIST_SEED."""
    rng = np.random.default_rng(LIST_SEED)
    index = {w: i for i, w in enumerate(vocab_words)}
    lists = np.empty((len(words_of_clips), N_OPTIONS), dtype=np.int64)
    for c, w in enumerate(words_of_clips):
        right = index[w]
        others = rng.choice(len(vocab_words) - 1, N_OPTIONS - 1, replace=False)
        others[others >= right] += 1          # skip the right word
        lists[c] = [right, *others]
    return lists


@torch.no_grad()
def confidences(model, audio, lists, vocab_sounds, batch=512):
    """-> [clips, 10] confidences (softmax over each clip's own 10 options)."""
    model.eval()
    word_vecs = model.word(phones_to_ids(vocab_sounds).to(DEVICE))       # [V, 128]
    scale = model.log_scale.exp().clamp(max=100)
    out = []
    for i in range(0, len(audio), batch):
        wav = center(torch.from_numpy(np.array(audio[i:i + batch])).to(DEVICE))
        snd = model.sound(model.spec(wav))                                # [b, 128]
        opts = word_vecs[torch.from_numpy(lists[i:i + batch]).to(DEVICE)] # [b, 10, 128]
        scores = torch.einsum("bd,bkd->bk", snd, opts) * scale
        out.append(scores.softmax(-1).cpu())
    return torch.cat(out).numpy()


def bootstrap(correct, speakers, words):
    """95% interval of mean(correct), re-drawing speakers and words."""
    rng = np.random.default_rng(BOOT_SEED)
    spk_ids, spk_idx = np.unique(speakers, return_inverse=True)
    word_ids, word_idx = np.unique(words, return_inverse=True)
    accs = []
    for _ in range(N_BOOT):
        w_spk = rng.multinomial(len(spk_ids), np.full(len(spk_ids), 1 / len(spk_ids)))
        w_word = rng.multinomial(len(word_ids), np.full(len(word_ids), 1 / len(word_ids)))
        weight = w_spk[spk_idx] * w_word[word_idx]
        accs.append((weight * correct).sum() / weight.sum())
    return np.percentile(accs, [2.5, 97.5])


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(CKPT / "last.pt")
    model = Matcher().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)["model"])
    vocab_words, sounds = data.vocab()
    vocab_sounds = [sounds[w] for w in vocab_words]

    audio, words, speakers = data.load("tune")
    lists = option_lists(words, vocab_words)
    conf = confidences(model, audio, lists, vocab_sounds)
    correct = (conf.argmax(1) == 0).astype(float)
    lo, hi = bootstrap(correct, np.array(speakers), np.array(words))
    result = {
        "clips": len(words), "speakers": len(set(speakers)), "words": len(set(words)),
        "right_on_top": round(correct.mean(), 4), "ci95": [round(lo, 4), round(hi, 4)],
        "scale": round(model.log_scale.exp().item(), 2),
    }
    print(json.dumps(result))

    # A few example outputs: confidences for each option, right word first.
    rng = np.random.default_rng(3)
    wrong = np.flatnonzero(correct == 0)
    examples = [*rng.choice(len(words), 6, replace=False), *rng.choice(wrong, min(4, len(wrong)), replace=False)]
    for c in examples:
        pairs = sorted(zip([vocab_words[j] for j in lists[c]], conf[c]), key=lambda p: -p[1])
        shown = ", ".join(f"{w} {p:.2f}" for w, p in pairs[:4])
        print(f"said '{words[c]}' -> {shown}  ({'right' if correct[c] else 'WRONG'})")


if __name__ == "__main__":
    main()
