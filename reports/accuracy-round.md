# Accuracy round: why it misses, and one combined run of cheap fixes

Date: 2026-12-22. Spec: SPEC.md (draft 5). Owner: "I need the accuracy to be better."
All numbers here are on **tune** clips. The new final test set (section 2) has not been scored.

## 1. Why the current Conformer misses

Full tune sets (91,313 known, 10,103 hidden clips), 10 options + `none`, same lists as before.
"Points" of score below are before softmax, no temperature.

**It is not overfitting.** On 30,000 of its own *training* clips (no noise added) the right word loses to `none` 6.8%
of the time; on tune clips 7.3%. The model has not even learned its training clips fully.

**Training curves** (`reports/step3c_train.log`, 2,000-clip quick tune check per pass):

| Pass | Word loss | List loss | Known random | Known alike | Known alike, left out | Hidden random | Hidden alike |
|---|---|---|---|---|---|---|---|
| 1 | 2.32 | 0.76 | 87.8 | 75.3 | 39.5 | 87.3 | 69.8 |
| 2 | 1.12 | 0.51 | 92.6 | 82.6 | 41.1 | 91.2 | 75.3 |
| 3 | 0.88 | 0.43 | 92.5 | 82.8 | 46.2 | 90.9 | 77.0 |

Loss was still falling at pass 3. Random lists had levelled off; sound-alike and `none` lists had not.

**Half the misses are near misses.** When the right word loses to `none` (known words):

| Gap to `none` | Share of misses |
|---|---|
| Under 1 point | 42% |
| Under 2 points | 66% |
| Over 4.4 points | 10% |

**The old `none` part cannot see the options.** Typical (middle) scores on known-word lists:

| List | Best option | Best minus second | `none` |
|---|---|---|---|
| Random, right word in | 25.6 | 15.4 | 22.1 |
| Random, left out | 9.8 | 2.4 | 22.1 |
| Sound-alike, right word in | 25.7 | 3.3 | 22.1 |
| Sound-alike, left out | 21.7 | 1.6 | 22.1 |

`none` gives the same score to all four, because it only looks at the sound. On random lists there is lots of room.

**Which clips are missed** (known words, right word loses to `none`; average 7.3%):

| Cut | Missed |
|---|---|
| Word of 3 sounds / 5 sounds / 10 or more | 10.5% / 8.3% / 4.0% |
| Spoken part under 200 ms / 300-400 ms / over 550 ms | 13.0% / 8.4% / 4.7% |
| Very quiet clip (under -45 dB) / normal | 13.0% / 6.5% |
| Word with under 30 training clips / 75-99 | 8.6% / 6.2% |
| Speakers with 20+ clips: best tenth / middle / worst tenth | 0% / 5% / 17% or more |

**Sound-alike lists.** A wrong word wins on 11.2% of known clips (18.0% hidden). 25% of those (20% hidden) differ by
two or more sounds. The rest are one sound apart, led by a dropped or added D or T at 12% (hidden 22%), then D/T swaps,
Z and S endings, and close vowels (AE/EH, EY/IY, EH/IH). About half are lost by under 1 point.

**Some clips look bad.** On 9.1% of known clips (45% of misses) the model is sure of a word that sounds nothing like
the label. A separate speech recogniser (wav2vec2 base) on 1,500 misses and 1,500 hits wrote something far from the
label on 51% of misses vs 22% of hits, and it backed our model's word against the label on 4.9% of misses vs 0.7% of
hits. So there are some wrong or badly cut clips, but this recogniser is weak on single cut-out words
(it got only 33% of hits exactly right), so it cannot say how many. No clip was listened to.

**Not a cause:** where the word sits in the window (92.6-92.7% at start, middle, end), playing it at a tenth of the
loudness (92.5%), or Python vs live spectrogram (largest confidence gap 2.1e-6). **Room noise does hurt:** 92.7% clean,
91.0% at 20 dB, 88.7% at 10 dB, 85.6% at 5 dB (10,000 clips).

## 2. New final test set: built, frozen, not scored

Built with `train/final.py` at 19:44, before any training in this round. Hashes in `splits/final_hash.json`.
`train/final_once.py` checks the hashes, scores once, and refuses a second run.
`train/test_split.py::test_final_set_is_unused` passes.

| Set | Words | Clips | Speakers |
|---|---|---|---|
| final_a | 8,282 known words | 52,588 | 4,019 |
| final_b | 11,724 words never trained or tuned on | 20,736 | 2,037 |

Limits:
- The **clips** are new, the **speakers** are not: they are test-group people whose other clips were scored in Test A/B
  or fresh. None was ever trained or tuned on. No unheard test speakers are left.
- final_b is mostly rare words with 1 or 2 clips each. `wifi` and `billing` have no unused clips left.
- No unused Speech Commands clips or noise are left, so words said alone cannot be tested again.

## 3. What was tried

**One training run** (`train/train2.py --round`): continue from the current Conformer for 6 more passes (9 in all),
same size and same clips.

| Change | Before | Now |
|---|---|---|
| Passes | 3 | 9 |
| Learning rate | peak 1e-3, down to 0 | a second round, peak 7e-4, down to 0 |
| Lists of sound-alikes | 50% all, 50% random | 60% all, 20% some, 20% random |
| Word loss | 2,000 random words | 1,000 random words + every clip's 10 sound-alikes |
| Noise, loudness, place in window | on | on, unchanged |
| Speed change | off | up to 10% |
| SpecAugment | off | light: half the clips lose up to 10 bands, half lose up to 50 ms |

**A new `none` score** (`train/fit_none.py`), fitted after that on training clips with the encoders frozen. It sees the
sound, the best option, its margin over the second, and the best word that is **not** listed, out of the whole sounds
dictionary (about 115,000 pronunciations).

Rule for how eager `none` is, written before the new model was scored: if known random lists are under 95% on tune, lower
the `none` score just enough to reach 95%. Otherwise leave it.

### Picking the `none` head, on the current Conformer (no new encoder training)

Right, on tune: 20,000 known clips and all hidden and Speech Commands clips. "One close" is a new list for this check:
the right word is left out, with 1 sound-alike and 9 random words, like the spec's "wife" with `wifi, billing, phone`.
First each head as trained, then lowered to 95% on known random:

| Head | Known random | Known alike | Known alike, left out | Known one close, left out | Hidden random | Hidden alike | Hidden alike, left out | Hidden one close, left out | SC left out |
|---|---|---|---|---|---|---|---|---|---|
| Current | 92.4 | 83.6 | 47.2 | 78.1 | 90.3 | 76.0 | 33.3 | 72.5 | 82.5 |
| Sound only, refitted | 89.6 | 81.8 | 54.4 | 82.2 | 86.5 | 74.0 | 40.9 | 77.7 | 79.9 |
| + top, margin | 94.0 | 82.3 | 53.5 | 73.3 | 92.1 | 74.3 | 41.4 | 68.2 | 84.4 |
| + top, unlisted (15,000 trained words) | 91.1 | 83.5 | 70.0 | 90.0 | 87.9 | 75.4 | 29.1 | 72.1 | 92.3 |
| + top, margin, unlisted (15,000 words) | 94.1 | 83.0 | 73.1 | 85.6 | 91.7 | 74.6 | 33.7 | 65.7 | 93.7 |
| **+ top, margin, unlisted (whole dictionary)** | 94.0 | 82.4 | 64.8 | 81.2 | 92.1 | 74.3 | 50.2 | 74.3 | 92.2 |
| *At 95%:* current | 95.1 | 85.2 | 35.0 | 70.3 | 94.0 | 77.7 | 22.8 | 63.9 | 76.1 |
| *At 95%:* + top, margin | 95.1 | 83.8 | 46.5 | 69.1 | 93.9 | 76.0 | 34.0 | 63.9 | 82.0 |
| *At 95%:* unlisted (15,000 words) + margin | 95.0 | 83.6 | 69.8 | 83.6 | 92.9 | 75.6 | 29.6 | 62.7 | 93.2 |
| ***At 95%:* whole dictionary + margin** | 95.2 | 83.6 | 59.2 | 78.0 | 94.0 | 76.0 | 43.4 | 69.6 | 91.2 |

Picked: the whole dictionary. With only the trained words it is better on known words, but it cannot spot a new word
that is not listed. The margin alone makes the "one close" case worse than today, so it must not be used without the
unlisted-word check.
