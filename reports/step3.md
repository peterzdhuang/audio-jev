# Step 3 report: true confidence, ONNX export (test scores pending)

Date: 2026-12-22. Spec: SPEC.md (draft 5). Model: the step 2 model (`reports/step2.md`).

**Status: temperature set on tune, model exported, C++ check passes. Test A, B and C are NOT scored yet.**
They can be scored only once, and the spec says goals may change only before that. The decision is waiting on the owner (section 5).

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
