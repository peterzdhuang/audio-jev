# Step 3 report: true confidence, ONNX export, Test A, B and C

Date: 2026-12-22. Spec: SPEC.md (draft 5). Model: the step 2 model, v1 (`reports/step2.md`), T = 1.47.

**Status: done. Temperature set on tune, model exported, C++ check passes, Test A, B and C scored once (section 7).**
Goals unchanged (owner). Pass: right on top on B, `none` on random lists, time per update. Fail: right on top on A
(90.6%, goal 95%), `none` on sound-alike lists (A 43.7%, B 30.8%, goal 90%), confidence gap on A's lists.
Step 2b (more `none` training, section 6) only shifted `none` and was not used.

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

## 5. Before scoring Test A, B and C (kept as written then)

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

## 7. Test A, B and C, scored once (owner: "score the current v1 model now")

Model: v1 with T = 1.47 folded in (the same weights as `step3/models`; `last.pt` = `v1.pt`, same md5).
`uv run python test_once.py`, run once (`audio-decider-data/step3/test_results.json`, `test_logits.npz`).
Confidence-gap intervals: `uv run python test_ece.py` re-uses the saved scores, nothing new is scored
(`audio-decider-data/step3/test_ece.json`). Every list: 10 options + `none`. 95% intervals re-draw speakers and words
(1,000 times). Test A: 97,168 clips (group 3, known words). Test B: 21,114 clips (group 3, 502 hidden words incl. wifi
and billing). Test C: 11,005 clips (Speech Commands test list). Noise: 104 windows of held-out background noise or quiet.

### Against every spec goal

| Goal (spec) | Set and list | Result | 95% interval | Verdict |
|---|---|---|---|---|
| Right on top: 95% on A | A, random | 90.6% | 89.1 to 92.0 | **FAIL** |
| Right on top: 85% on B | B, random | 88.4% | 86.8 to 90.1 | **PASS** |
| Confidence gap: under 3 on A | A, random | 4.1 | 3.3 to 4.8 | **FAIL** |
| | A, sound-alike | 10.5 | 9.6 to 11.4 | FAIL |
| | A, right word left out, random | 1.5 | 1.2 to 1.8 | pass |
| | A, right word left out, sound-alike | 16.7 | 15.5 to 17.7 | FAIL |
| | A, all four lists together | 0.7 | 0.4 to 1.0 | pass |
| Confidence gap: under 5 on B | B, random | 4.0 | 3.1 to 5.0 | **PASS** (interval reaches 5.0) |
| | B, sound-alike | 10.8 | 9.2 to 12.5 | FAIL |
| | B, right word left out, random | 2.0 | 1.7 to 2.4 | pass |
| | B, right word left out, sound-alike | 26.1 | 23.7 to 28.7 | FAIL |
| | B, all four lists together | 2.4 | 1.6 to 3.2 | pass |
| Right on `none`: 90% | A, right word left out, random | 99.2% | 99.0 to 99.3 | pass |
| | A, right word left out, sound-alike | 43.7% | 42.3 to 45.2 | **FAIL** |
| | B, right word left out, random | 98.6% | 98.2 to 98.9 | pass |
| | B, right word left out, sound-alike | 30.8% | 28.1 to 33.2 | **FAIL** |
| | C, right word left out (random) | 70.2% | 63.8 to 76.4 | **FAIL** |
| | Noise or quiet | 100% | 100 to 100 | pass |
| Time per update: under 20 ms (middle and slowest 5%) | C++ server, 1 stream | 4.0 / 4.6 ms | not re-drawn | **PASS** (see note) |
| Time to show: under 300 ms | | not measured | | not checked |
| False alarms: under 1 per 10 min | | not measured | | not checked |

Verdicts in bold are the headline for each goal. The confidence-gap goal row is FAIL on A because the main (random)
list misses; which lists the gap goal covers is not in the spec, so every list is shown (default, owner to confirm).

Other test lists (no goal of their own): A sound-alike 80.9% (79.2 to 82.7); B sound-alike 73.2% (70.7 to 75.8);
C random 97.2% (96.2 to 98.2), gap 3.9 (3.2 to 4.8); C left out gap 5.7 (2.5 to 9.4); noise gap 1.1 (0.6 to 1.6).

Test scores match tune closely (A random 90.6 vs tune known 91.0; B random 88.4 vs tune hidden 88.2;
A/B sound-alike left out 43.7/30.8 vs 42.9/32.5). Nothing was changed after looking at the tests.

Chart (test confidence vs share right, with answers per group): `reports/step3_test_calibration.png`.

![Test calibration](/Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider/reports/step3_test_calibration.png)

**Note on time per update.** Taken from `reports/step6-wired.md` (another worker's run; C++ server, one stream, p50 / p95).
It used random weights in the same network; the weights do not change the work done. It does not include the `none`
part (tiny: 8,321 numbers) or scoring more than one pronunciation per option, since C++ does not do those yet (section 4).

### What fails, in short

1. **`none` on sound-alike lists** (30–44%, goal 90%). The model ranks a close-sounding wrong word above `none`.
   Step 2b showed more `none` training only moves the line between `none` and the options (section 6).
2. **Right on top on A** (90.6%, goal 95%). 98% of the misses are `none` winning (B: 97%), not a wrong word.
   Both point at the same thing: scores of a word and its sound-alikes are too close. The spec's next lever is a
   stronger sound encoder (a Conformer, "only if accuracy falls short"); not tried here (owner chose to score v1).
3. **Confidence gap on sound-alike lists** (10–26 points): one temperature cannot fit them and the other lists (section 1).
