"""Words -> speech sounds, and which words sound alike.

- Every CMU pronunciation of a word is kept (`wifi` has `W AY F AY` and `W IY F IY`).
  A word's score against a sound is the BEST score over its pronunciations.
- Homophones: words that share a pronunciation ("for" and "four"). They cannot be
  told apart by sound, so in training, any of them counts as right.
- Sound-alikes: for each word, the 9 words whose pronunciations are fewest
  speech-sound edits away (an edit = add, drop or swap one sound), never homophones.
"""

from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from model import PHONES

CMUDICT = Path(__file__).resolve().parents[2] / "audio-decider-data" / "raw" / "cmudict" / "cmudict.dict"


def load_prons() -> dict[str, list[tuple[str, ...]]]:
    """word -> its pronunciations, stress digits removed, no repeats."""
    prons = {}
    for line in CMUDICT.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        word, *phones = line.split()
        word = word.split("(")[0]                          # `wifi(2)` -> `wifi`
        p = tuple(x.rstrip("012") for x in phones)
        if p not in prons.setdefault(word, []):
            prons[word].append(p)
    return prons


class WordTable:
    """All pronunciations of a word list, laid out for the model.

    prons      list of pronunciations (lists of sounds), all words together
    pron_word  [P] which word each pronunciation belongs to
    table      [V, K] pronunciation indices per word; unused slots = P (a dummy column)
    homophones [V, H] word indices that share a pronunciation with each word (itself included;
               unused slots repeat the word itself)
    """

    def __init__(self, words: list[str], all_prons: dict):
        self.words = words
        self.prons, pron_word = [], []
        for i, w in enumerate(words):
            for p in all_prons[w]:
                self.prons.append(list(p))
                pron_word.append(i)
        self.pron_word = torch.tensor(pron_word)
        k = max(len(all_prons[w]) for w in words)
        self.table = torch.full((len(words), k), len(self.prons), dtype=torch.long)
        for j, i in enumerate(pron_word):
            row = self.table[i]
            row[(row == len(self.prons)).nonzero()[0]] = j
        by_pron = {}
        for j, p in enumerate(self.prons):
            by_pron.setdefault(tuple(p), set()).add(pron_word[j])
        homo = [{i} for i in range(len(words))]
        for group in by_pron.values():
            for i in group:
                homo[i] |= group
        h = max(len(s) for s in homo)
        self.homophones = torch.tensor([sorted(s) + [i] * (h - len(s)) for i, s in enumerate(homo)])

    def word_scores(self, pron_scores):
        """[B, P] score per pronunciation -> [B, V] best score per word."""
        pad = torch.full_like(pron_scores[:, :1], float("-inf"))
        return torch.cat([pron_scores, pad], 1)[:, self.table.to(pron_scores.device)].amax(-1)


def _as_text(pron) -> str:
    """One character per speech sound, so a fast string edit distance works on sounds."""
    return "".join(chr(65 + PHONES.index(p)) for p in pron)


def sound_alikes(queries: list[str], candidates: list[str], all_prons: dict, k: int = 9, seed: int = 0):
    """For each query word, k candidate words that sound most alike (fewest edits over any
    pair of pronunciations), never the word itself and never a homophone. -> [Q, k] indices
    into `candidates`. Ties are broken at random (fixed seed)."""
    def flat(words):
        texts, owner = [], []
        for i, w in enumerate(words):
            for p in all_prons[w]:
                texts.append(_as_text(p))
                owner.append(i)
        return texts, np.array(owner)

    q_text, q_owner = flat(queries)
    c_text, c_owner = flat(candidates)
    tie = np.random.default_rng(seed).random(len(candidates)) * 0.5   # < 1 edit
    cand_index = {w: i for i, w in enumerate(candidates)}
    out = np.empty((len(queries), k), dtype=np.int64)
    step = 2000
    for start in range(0, len(queries), step):
        qs = range(start, min(start + step, len(queries)))
        rows = np.isin(q_owner, qs)
        d = cdist([t for t, r in zip(q_text, rows) if r], c_text,
                  scorer=Levenshtein.distance, dtype=np.int32, workers=-1)
        # Best pair of pronunciations per (query word, candidate word).
        d = np.minimum.reduceat(d, np.flatnonzero(np.r_[True, np.diff(c_owner) != 0]), axis=1)
        owners = q_owner[rows]
        d = np.minimum.reduceat(d, np.flatnonzero(np.r_[True, np.diff(owners) != 0]), axis=0)
        d = d.astype(np.float64)
        d[d == 0] = np.inf                                 # homophones and the word itself
        for qi, q in enumerate(qs):
            if queries[q] in cand_index:
                d[qi, cand_index[queries[q]]] = np.inf
        d += tie
        out[start:start + len(qs)] = np.argsort(d, axis=1)[:, :k]
    return out
