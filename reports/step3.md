# Step 3 report: true confidence, ONNX export (test scores pending)

Date: 2026-12-22. Spec: SPEC.md (draft 5). Model: the step 2 model (`reports/step2.md`).

**Status: temperature set on tune, model exported, C++ check passes. Test A, B and C are NOT scored yet.**
They can be scored only once, and the spec says goals may change only before that. The decision is waiting on the owner (section 5).
Step 2b (more `none` training, section 6) traded right-word lists for `none` and did not improve the model, so the tests were again not scored.

## 1. Temperature, on tune clips only

One number T divides every score (options and `none`) before softmax. It never changes which option is on top.
T was picked by the lowest cross-entropy over **all tune lists together** (the spec's "one number, on the tune clips";
the mix of lists is a default, owner to confirm). **T = 1.47** (`audio-decider-data/step3/temperature.json`).

Expected calibration error (ECE: 10 groups by top confidence, gap between confidence and share right,
weighted by group size), in points:

| Tune list | ECE, T = 1 (none) | ECE, T = 1.47 |
|---|---|---|
| Known, random | 0.9 | 4.2 |
| Known, sound-alike | 2.0 | 10.9 |
| Known, random, right word left out | 0.4 | 1.5 |
| Known, sound-alike, right word left out | 27.5 | 17.2 |
| Hidden, random | 1.6 | 4.3 |
| Hidden, sound-alike | 2.2 | 10.8 |
| Hidden, random, right word left out | 0.7 | 2.6 |
| Hidden, sound-alike, right word left out | 33.8 | 22.9 |
| Speech Commands, random | 0.7 | 3.4 |
| Speech Commands, right word left out | 11.6 | 4.2 |
| Only noise or quiet | 0.2 | 1.0 |
| **All tune lists together** | **6.8** | **0.8** |

Chart (confidence vs share right, with answers per group): `reports/step3_tune_calibration.png`.

![Tune calibration](/Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider/reports/step3_tune_calibration.png)

**What this means.** Without a temperature, confidence is already close to true on most lists.
The exception is sound-alike lists with the right word left out: the model is sure of a wrong, close-sounding word.
That is a ranking error (step 2, section 4), not just over-confidence. One number cannot fix both kinds of list.
The pooled T makes the overall number good (0.8) by softening every list, which makes most single lists worse.

Other choices, for comparison: T fitted only on lists that include the right word = 1.08
(keeps most lists under 3 points, leaves the left-out sound-alike lists near 30).

## 2. How the scale and temperature go to C++

T is folded into the model at export (`train/export.py`), so C++ needs no new number:

- `scale.txt` = learned scale / T = 34.85 / 1.47 = **23.70**. C++ already multiplies cosines by `scale.txt`.
- The `none` part's last layer is divided by T, so the `none` score is divided by T too.

Softmax over [option scores, `none`] then gives the calibrated confidences directly.

## 3. ONNX export

`audio-decider-data/step3/models/` (outside git):

| File | In -> out |
|---|---|
| `sound_encoder.onnx` | spectrogram [N, 1, 80, 151] -> sound vectors [N, 128] |
| `word_encoder.onnx` | sound ids [W, L] int64 -> word vectors [W, 128] (padding-proof, see step 1 report) |
| `none_score.onnx` | sound vectors [N, 128] -> `none` score [N, 1] (**new**; C++ does not read it yet) |
| `scale.txt` | 23.70 |
| `random.pt` | the folded PyTorch weights. The name is what `cpp/tools/check.py` reads; these are the trained weights |

## 4. C++ check on the real model

`cd cpp/tools && uv run check.py <step3 models>`: **PASS**.
Rule 16 part A (C++ gets Python's spectrogram): largest confidence gap 4.2e-7 (limit 0.01). Part B (C++ makes its own
spectrogram): largest gap 4.2e-7, largest spectrogram gap 1.5e-4. Top option matched on all 10 clips.
Rules 5, 6, 9, 10, 11: all ok.

**What `check.py` does not cover yet.** C++ and `check.py` compare the model **without** `none` and with only the
**first** pronunciation of each word. The trained model has `none` and uses every pronunciation (best one wins).
So C++ does not yet give the product's confidences. Changes needed in `cpp/` (not made; the conductor asked to be told first):
1. Read `none_score.onnx` and add the `none` score last in the softmax (rules 8, 9).
2. Use every CMU pronunciation of an option: run the word encoder on each, take the best score.
3. Read the weights from a file not called `random.pt`, or rename it.

In that check, the clip "for" with options `four`, `five` got `five` on top (C++ and Python agree). This is a model miss
on the spec's tricky-case row 9, seen without `none` and with first pronunciations only. One clip; not scored further here.

## 5. Waiting: scoring Test A, B and C once

`train/test_once.py` is ready. It scores Test A (known words, group 3), Test B (502 hidden words incl. wifi and billing),
Test C (Speech Commands test list), and held-out noise, with the folded model. It refuses to run twice.

Not run, because it can only run once, and the spec says goals may be changed before it, not after. On tune, two
goals look out of reach: "Right on `none`" 90% (sound-alike lists with the right word left out: 33–43%), and
"Confidence is true" under 3 points on A (pooled T gives 4.2 on random lists).

## 6. Step 2b: more training for `none` (owner's choice). It did not help; tests still not scored

**What was tried.** The step 2 model (v1) was trained one more pass over the MSWC clips (37 min, LR 5e-4) with many more
sound-alike lists where the right word is left out: 36% of speech lists (was 15%). Lists with the right word: 55%
(was 70%). Random lists with the right word left out: 9% (was 15%). Everything else unchanged.
Code: `train/train2.py --from <checkpoint>` (`MORE_NONE`). Log: `reports/step2b_train.log`.

**Tune scores, v1 vs v2b** (right; full tune sets; 95% intervals over speakers and words in `reports/step2b_eval.json`):

| List | v1 | v2b | Change |
|---|---|---|---|
| Known, random | 91.0% | 80.6% | -10.4 |
| Known, sound-alike | 81.3% | 74.7% | -6.6 |
| Known, random, right word left out | 99.2% | 99.8% | +0.6 |
| **Known, sound-alike, right word left out** | 42.9% | **66.7%** | +23.8 |
| Hidden, random | 88.2% | 74.1% | -14.1 |
| Hidden, sound-alike | 73.3% | 64.9% | -8.4 |
| Hidden, random, right word left out | 98.4% | 99.7% | +1.3 |
| **Hidden, sound-alike, right word left out** | 32.5% | **56.8%** | +24.3 |
| Speech Commands, random | 97.1% | 96.8% | -0.3 |
| Speech Commands, right word left out | 71.7% | 78.4% | +6.7 |
| Only noise or quiet | 100% | 100% | 0 |

**Why it is not a real gain.** v2b only says `none` more often. Adding a fixed number b to the `none` score of each
model shows this. At the same score on known random lists, the two models are the same on every list:

| | Known random | Known alike | Known alike, left out | Hidden random | Hidden alike, left out | SC left out |
|---|---|---|---|---|---|---|
| v1, b = 0 | 91.0% | 81.3% | 42.9% | 88.2% | 32.5% | 71.7% |
| v2b, b = -1.5 | 91.2% | 81.9% | 43.3% | 88.0% | 32.5% | 66.8% |
| v1, b = +1.5 | 80.3% | 73.9% | 65.2% | 74.5% | 55.8% | 82.1% |
| v2b, b = 0 | 80.6% | 74.7% | 66.7% | 74.1% | 56.8% | 78.4% |

So the model does not tell a word from its sound-alikes any better. The limit is how close the scores of a word
and its sound-alikes are. On v1, even b = +3 gives only 85% (known) and 80% (hidden) on sound-alike lists with the
right word left out, while known random lists fall to 60% and hidden random lists to 52%.

**Calibration, v2b.** Refit on tune: T = 1.29 (`audio-decider-data/step3/temperature_v2.json`,
chart `audio-decider-data/step3/step3_tune_calibration_v2.png`). ECE after T, in points: known random 2.6,
known alike 5.4, known alike left out 2.9, hidden random 5.3, hidden alike left out 6.8, SC random 2.7, SC left out 3.3.

**Following the owner's rule ("if it doesn't improve, stop before testing"): stopped. Nothing exported, check.py not
re-run, `test_once.py` not run.** Current files are still v1 (`step2/checkpoints/last.pt` = v1; v2b kept as `v2.pt`;
`step3/models` and `temperature.json` are v1).
