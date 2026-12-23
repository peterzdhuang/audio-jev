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
