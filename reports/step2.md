# Step 2 report: hidden words, `none`, sound-alikes

Date: 2026-12-22. Spec: SPEC.md (draft 5).

**Result: 88.2% right on hidden tune words (95% interval 86.5% to 89.8%).** The goal was over 60%.
All scores here are on **tune** clips. Test A, B and C were not touched.

## 1. Before step 2: padding fix

The word encoder's backward GRU read trailing padding first, so a word's vector depended on the
other words in its batch (cosine 0.988 for "wife" alone vs next to "internet"). Fixed in
`train/model.py`; checked by `train/test_model.py` (fails before, passes after). Details in
`reports/step1.md`. Step 2 trained a new model with the fixed encoder.

## 2. Data

All of MSWC English was downloaded this time (88 train + 12 dev + 12 test tars, 74 GB), plus Speech
Commands v0.02. The speaker groups and hidden words are the ones saved in step 1 (`splits/`), unchanged.

| Set | From | Speakers | Words | Clips |
|---|---|---|---|---|
| train | MSWC group 1 | | 14,994 (vocab) | 988,837 (up to 100 per word) |
| train | Speech Commands train list | 2,112 | 35 | 84,843 |
| tune_known | MSWC group 2 | | 14,994 | 91,313 (up to 8 per word) |
| tune_hidden | MSWC group 2 | | 250 hidden Tune words | 10,103 (up to 100 per word) |
| sc_tune | Speech Commands validation list | 256 | 35 | 9,981 |
| noise_tune | Speech Commands background noise, 2nd 10% of each file | | | 40 s |
| test_a, test_b, test_c, noise_test | held back for step 3 | | | 97,168 / 21,114 / 11,005 / 40 s |

- **Vocabulary** = known words with at least 20 group-1 clips (14,959), plus all 35 Speech Commands words.
  "no", "up", "on" and "go" have no MSWC clips; they come from Speech Commands only.
- **Speech Commands** keeps its own lists: train -> training, validation -> tune, test -> Test C.
- **Background noise** (6 files, 6.7 min): each file is cut by time, 80% train / 10% tune / 10% test.
- Clips are picked at random (seed 2) from MSWC's lists. Every picked clip was found in the tars.
- **Check** (`train/test_split.py`, now also on the step 2 sets; passes): every set's speakers are in
  its own group, no speaker in two groups, no hidden word in any training set (MSWC or Speech Commands).

## 3. What changed in the model and training

| Change | How |
|---|---|
| `none` | Its own small part on the sound vector alone (128 -> 64 -> 1; 8,321 numbers). Its score joins the option scores in one softmax, so everything adds up to 1 (rules 8, 9). |
| All pronunciations | Every CMU pronunciation is kept (17,333 for 14,994 words). A word's score = its best pronunciation's. |
| Homophones | Words with a shared pronunciation ("for", "four", "fore") all count as right in training. They are never used as distractors. |
| Sound-alikes | For each word, the 10 words with the fewest speech-sound edits (add, drop or swap one sound), never homophones. `train/words.py`. Example: wife -> wise, knife, wine, whiff, fife, wide, life, wire, wipe. |
| Practice lists | Each clip: 10 options + `none`. Half random, half sound-alikes; 30% of speech clips have the right word left out (`none` is right). |
| Nothing said | 32 of every 256 clips are background noise at a random loudness, or near-silence; `none` is right. |
| Real noise | Half of the speech clips get real background noise (not Gaussian), 5 to 40 dB below the word. |
| Words said alone | 10% of each batch is Speech Commands. |
| Word loss | As in step 1, plus: each clip is scored against the step's words (right words, list options, 2,000 random vocabulary words). Encoding all 17k pronunciations every step took 1.2 s; this takes 0.2 s. |

Sizes: sound encoder 1,205,536 (same small CNN), word encoder 480,896, `none` 8,321.
Training: 3 passes over the MSWC clips, batch 256, 110 minutes on the Mac (MPS). Learned scale ended at 34.9.

## 4. Scores on tune

Every list has 10 options plus `none`. **Right** = the right answer has the highest confidence
(with the right word: it must beat the 9 others **and** `none`; without it: `none` must win).
95% intervals re-draw speakers and words (1,000 times).

| Words | List | Clips | Right | 95% interval |
|---|---|---|---|---|
| **Hidden** | **random** | 10,103 | **88.2%** | 86.5 to 89.8 |
| Hidden | sound-alike | 10,103 | 73.3% | 70.1 to 76.3 |
| Hidden | random, right word left out | 10,103 | 98.4% | 97.9 to 98.8 |
| Hidden | sound-alike, right word left out | 10,103 | 32.5% | 29.1 to 36.0 |
| Known | random | 91,313 | 91.0% | 90.3 to 91.7 |
| Known | sound-alike | 91,313 | 81.3% | 80.4 to 82.2 |
| Known | random, right word left out | 91,313 | 99.2% | 99.1 to 99.3 |
| Known | sound-alike, right word left out | 91,313 | 42.9% | 42.1 to 43.7 |
| Speech Commands (said alone) | random | 9,981 | 97.1% | 96.0 to 98.1 |
| Speech Commands | random, right word left out | 9,981 | 71.7% | 65.5 to 77.5 |
| Only noise or quiet | 10 random words | 104 windows | 100% | 100 to 100 |

Distractors (default, owner to confirm): known words from the vocabulary; hidden words from the other
hidden Tune words (random lists) or from vocabulary + hidden Tune words (sound-alike lists);
Speech Commands words from the other 34 Speech Commands words.

**Where the misses go**

| List | Missed | `none` won | a wrong word won |
|---|---|---|---|
| Known, random | 9.0% | 8.9% | 0.1% |
| Hidden, random | 11.8% | 11.4% | 0.4% |
| Known, sound-alike | 18.7% | 6.5% | 12.2% |
| Hidden, sound-alike | 26.7% | 8.2% | 18.6% |

On random lists the model almost never picks a wrong word; it misses by saying `none`.
With the right word left out of a sound-alike list, it mostly picks the closest-sounding word instead of `none`.
So `none` is too eager on easy lists and too shy on hard ones.
For comparison: step 1 had 98.6% on known words, but with no `none` to lose to, 2,000 words and a different list maker.

## 5. Examples (tune clips, top 4 of the 11 confidences)

```
said 'wife'      sound-alike             -> wife 0.84, wipe 0.15, wide 0.01, none 0.00
said 'wife'      right word left out     -> wipe 0.71, white 0.24, wide 0.03, none 0.02    (should be none)
said 'internet'  sound-alike             -> internet 0.82, internal 0.15, none 0.01, intimate 0.01
said 'internet'  right word left out     -> internal 0.85, none 0.06, intimate 0.05        (should be none)
said 'spot'      sound-alike             -> spot 0.39, spite 0.35, spa 0.22, none 0.03
said 'nine'      sound-alike             -> nine 1.00, mine 0.00, none 0.00, line 0.00
said 'nine'      right word left out     -> mine 0.74, none 0.16, line 0.05, knife 0.04    (should be none)
said 'billion'   sound-alike             -> none 0.74, brilliance 0.12, brilliant 0.08, billion 0.05   (should be billion)
said 'four'      sound-alike             -> ford 0.36, none 0.30, thor 0.22, four 0.07     (should be four)
```

## 6. What went wrong

- **Downloads took about 6 hours** (about 3.5 MB/s; Hugging Face reset connections; the Speech Commands
  server stalled). Each background job also stops after 2 hours, so downloads were restarted (they resume).
- **Step speed:** the first version encoded every pronunciation each step (1.4 s per step, ~7 h per pass).
  Fixed with the per-step word set (0.42 s per step).
- **Training passes cut to 3** (from a planned 4–5) to fit inside a 2-hour job. Scores were still rising
  (hidden random 79.4 -> 86.4 -> 87.6% on the quick check), so more passes would likely help.
- **`none` on sound-alike lists is weak** (33–43% right). The spec's goal for "Right on `none`" is 90%.
  This is the biggest gap.
- **Only 104 noise windows** for "noise or quiet" on tune (40 s of noise plus as much near-silence).
  100% right, but the sample is small and the noise types are the same as in training.

## 7. Defaults chosen here (owner to confirm)

1. Vocabulary: known words with at least 20 group-1 clips, plus the 35 Speech Commands words.
2. Distractor pools for scoring, as in section 4.
3. Sound-alike = fewest speech-sound edits over any pair of pronunciations; homophones excluded.
4. Homophones count as right in training ("for" said, `four` listed -> right; spec's tricky-case row 9).
5. Practice-list mix: 50% sound-alike lists, 30% right word left out, 1 in 8 clips nothing said.
6. "Right" includes `none`: the right word must also beat `none`.

## 8. Ideas, if `none` on sound-alikes must improve

- Train longer (scores were still rising).
- More sound-alike lists with the right word left out, so the model sees that case more often.
- Give the `none` part more to look at. Today it sees only the sound vector (owner decision 2).
  It cannot see how good the best option is, except through the shared softmax.

## How to rerun

```
cd audio-decider/train
uv run python -I sets2.py            # pick and pull MSWC clips (resumable)
uv run python -I speech_commands.py  # Speech Commands sets and noise
uv run python -m pytest test_split.py test_model.py
uv run python train2.py              # ~110 min
uv run python evaluate2.py           # the tables above; saves tune scores for step 3
```

Not done or not checked: wrong clips were not listened to. The "two to twenty options" range (rule 2)
was only scored at 10 options.
