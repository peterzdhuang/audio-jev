# Accuracy round: why it misses, and one combined run of cheap fixes

Date: 2026-12-22. Spec: SPEC.md (draft 5). Owner: "I need the accuracy to be better."
Numbers in sections 1-8 are on **tune** clips. The final test set (section 2) was scored once, on 2026-12-24: see section 9.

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

## 4. Result on tune: new model vs current Conformer

Same clips and lists for both. 95% intervals re-draw speakers and words, paired. Confidence gap (ECE) in points, each
model with its own temperature (new: 1.09). Known random was 94.6% as trained, so by the rule in section 3 the `none`
score was lowered by 0.15. That puts known random at 95.1% **on the same tune clips it was set on**; on new people it can land lower.

| Tune list | Current | New | Change (95%) | Confidence gap, now -> new |
|---|---|---|---|---|
| **Known, random** | 92.6 | **95.1** (94.6-95.6) | **+2.5** (+2.2, +2.8) | 4.4 -> 2.0 |
| Known, sound-alike | 83.6 | 86.0 | **+2.4** (+2.0, +2.7) | 9.6 -> 3.0 |
| Known, random, left out | 99.3 | 99.3 | +0.1 (-0.0, +0.2) | 1.1 -> 1.0 |
| **Known, sound-alike, left out** | 46.7 | **69.4** | **+22.7** (+21.9, +23.6) | 15.7 -> 6.4 |
| **Hidden, random** | 90.3 | **92.4** (90.7-93.8) | **+2.1** (+1.0, +3.0) | 4.6 -> 2.7 |
| Hidden, sound-alike | 76.0 | 76.7 | +0.7 (-0.9, +2.2) | 9.8 -> 1.9 |
| Hidden, random, left out | 98.4 | 98.6 | +0.2 (-0.1, +0.6) | 1.9 -> 2.1 |
| **Hidden, sound-alike, left out** | 33.3 | **52.6** | **+19.3** (+16.9, +21.6) | 24.1 -> 14.9 |
| Speech Commands, random | 97.7 | 98.3 | **+0.5** (+0.1, +1.1) | 3.0 -> 0.4 |
| Speech Commands, left out | 82.5 | 92.7 | **+10.2** (+7.5, +13.1) | 1.2 -> 0.4 |
| Only noise or quiet (104) | 100 | 100 | 0 | 0.5 -> 1.2 |

No list has a lower score. Eight of eleven are better with the interval above 0.

**What helped.** Longer training alone (with the old kind of `none` part, moved so known random equals today's 92.6%):

| | Known alike | Known alike, left out | Hidden random | Hidden alike | Hidden alike, left out | SC left out |
|---|---|---|---|---|---|---|
| Current | 83.6 | 46.7 | 90.3 | 76.0 | 33.3 | 82.5 |
| Longer training only | 86.2 | 58.0 | 89.0 | 77.1 | 41.0 | 81.6 |
| Longer training + new `none` | 83.3 | 78.5 | 88.1 | 72.9 | 65.1 | 94.4 |

Both parts help known sound-alike lists. Longer training was 1.3 points worse on hidden random at the same setting.
The parts inside the training run (speed, SpecAugment, list mix) were not tested one by one.

### Against the spec goals (tune only, not a test)

| Goal | New model, tune | |
|---|---|---|
| Right on top, 95% known | 95.1 | reached, by setting `none` on tune |
| Right on top, 85% new words | 92.4 | reached |
| `none`, 90%: random lists | 99.3 known, 98.6 hidden, 92.7 Speech Commands | reached |
| `none`, 90%: sound-alike lists | 69.4 known, 52.6 hidden | **not reached** |
| Confidence gap under 3, known | 2.0 random; 2.99 alike; 6.4 alike, left out | random reached, alike only just; alike, left out **not** |
| Confidence gap under 5, new words | 2.7 random; 1.9 alike; 14.9 alike, left out | random and alike reached; alike, left out **not** |
| Time per update under 20 ms | 11.1-12.8 ms middle, 14.1 ms slowest 5% (Mac) | reached |

Not measured: time to show, false alarms in talk or TV.

### Other list sizes and room noise

8,000 tune clips of each kind, current -> new. The `none` head was trained on lists of 10 only.
"One close" = right word left out, 1 sound-alike, the rest random.

| Words, list | Random | Sound-alike | Random, left out | Sound-alike, left out | One close, left out |
|---|---|---|---|---|---|
| Known, 3 options | 92.9 -> 96.5 | 88.8 -> 90.5 | 99.8 -> 99.8 | 63.2 -> 79.8 | 78.4 -> 81.8 |
| Known, 10 options | 92.8 -> 95.4 | 84.0 -> 86.5 | 99.2 -> 99.4 | 47.1 -> 69.6 | 78.1 -> 84.8 |
| Known, 20 options | 92.7 -> 94.8 | 84.0 -> 86.5 | 98.4 -> 98.7 | 46.9 -> 69.4 | 77.5 -> 85.6 |
| Known, 10 options, noise 10 dB | 88.3 -> 92.9 | 77.2 -> 80.7 | 98.9 -> 99.0 | 45.4 -> 63.2 | 76.7 -> 81.2 |
| Hidden, 3 options | 90.6 -> 94.4 | 85.1 -> 85.5 | 99.4 -> 99.3 | 55.2 -> 69.9 | 73.7 -> 75.1 |
| Hidden, 10 options | 90.5 -> 92.5 | 76.2 -> 76.8 | 98.4 -> 98.6 | 33.6 -> 52.4 | 73.1 -> 78.5 |
| Hidden, 20 options | 90.2 -> 91.4 | 76.1 -> 76.6 | 97.1 -> 97.6 | 33.4 -> 52.3 | 72.1 -> 78.9 |
| Hidden, 10 options, noise 10 dB | 84.4 -> 88.9 | 68.4 -> 70.6 | 98.0 -> 97.9 | 33.5 -> 47.2 | 71.5 -> 74.5 |

## 5. C++ and speed

- Exported to `audio-decider-data/accuracy/models/`. `cpp/tools/check.py`: **PASS** (largest confidence gap 1.5e-6, limit 0.01;
  same top on all 11 clips). The current Conformer still passes with the changed C++ too.
- Real server, 1 stream, 6 options, 3 runs each, taken in turns, Mac:

| ms per update | Middle (p50) | Slowest 5% (p95) |
|---|---|---|
| Current | 9.9, 10.1, 7.2 | 12.9, 14.1, 10.0 |
| New | 12.8, 11.1, 11.7 | 14.1, 13.8, 13.4 |

- **Railway risk:** the current model's middle time there was 16.4 ms and its slowest 5% was 24.3 ms (`reports/deployed.md`),
  so its slow updates are already over 20 ms. The new one adds about 1 to 4 ms on the Mac; Railway was not measured.
- The models folder grows by 61 MB (the word bank), and the server holds it in memory.
- `deploy/stage.sh` now copies `bank.f32` and `bank_sounds.txt` (added 2026-12-23, see section 7).

**Single clips** (C++, one clip each, so only a hint):

| Said | Options | Current | New | Spec |
|---|---|---|---|---|
| for | four, five | none 46%, four 40% | four 68%, none 32% | four |
| wife | wifi, billing, phone | none 90%, wifi 10% | none 59%, wifi 41% | none |
| internet | wifi, billing, phone | none 100% | none 100% | none |
| five | five, fine, nine, wifi | none 77%, five 23% | none 90%, five 10% | five |

## 6. Next step

**Frozen test: not scored.** It can only be used once, so it waits for the owner's choice on a teacher.

What is left is sound-alike lists with the word left out (69% and 53%, goal 90%). The model does not fully fit even its
training clips (section 1), so a stronger, pretrained sound encoder is the likely next lever. How much it would gain
was not measured. Speed below is the same network shape with random weights, 1.5 s of sound, 1 CPU thread, PyTorch:

| Option | Encoder numbers | Time | License | Note |
|---|---|---|---|---|
| Current Conformer | 2.2 M | 1.4 ms | ours | |
| Whisper-tiny encoder, used directly | 7.6 M | 2.1 ms | Apache 2.0 | small enough to run live; needs its own spectrogram settings in C++ |
| WavLM-base / HuBERT-base, used directly | 94 M | 34 ms | see below / Apache 2.0 | too slow for 20 ms |
| WavLM-base as teacher only | 94 M | no live cost | CC BY-SA 3.0 (`reports/teacher.md`) | about 4 h per pass to train, then scoring the clips, then a new student run; share-alike question open |

Recommendation: try fine-tuning the **Whisper-tiny encoder directly** before the WavLM teacher. It is one training job
instead of three, small enough to run live, and has a clear license.

**Settled (owner, 2026-12-23):** `none` may see the options. Noted in SPEC.md, Parts. The owner also chose Whisper-tiny, used
directly, and dropped the WavLM teacher.

**Not done or not checked:** no clip was listened to; the training changes were not tested one by one; Railway speed, time to
show and false alarms were not measured.

## How to rerun

```
cd audio-decider/train      # A = ../../audio-decider-data/accuracy, C = ../../audio-decider-data/step3c
uv run python final.py                                                  # once; refuses after it is frozen
uv run python train2.py --round $C/checkpoints/last.pt                  # 209 min
uv run python fit_none.py $A/checkpoints/last.pt $A/checkpoints/new.pt
uv run python evaluate2.py $A/checkpoints/new.pt $A/tune_logits.npz
uv run python fit_none.py --shift $A/checkpoints/new.pt $A/tune_logits.npz      # then evaluate2.py again
uv run python calibrate.py $A/tune_logits.npz $A ../reports/accuracy_tune_calibration.png
uv run python compare.py $C/tune_logits.npz $A/tune_logits.npz 1.385 1.09 $A/compare_tune.json
uv run python export.py $A/models $A/checkpoints/new.pt $A/temperature.json
uv run python final_once.py $A/checkpoints/new.pt $A/temperature.json   # once, only on the owner's go
```

## 7. Faster C++ (2026-12-23)

Where one update's time went (Mac, one thread, run back to back, middle of 200):

| Part | Before | Now | How |
|---|---|---|---|
| Spectrogram | 2.12 ms | 0.55 ms | uses the symmetry of the sums (a quarter of the work) and skips the empty part of each band |
| Sound encoder (Conformer) | 1.2-1.3 ms | same | |
| Word bank search | about 0.9 ms | about 0.5 ms | looks at the first 48 of 128 numbers and skips words that can no longer win |

The bank search is still **exact**: no word is dropped and no number is rounded, so accuracy does not change.
A smaller bank was not needed. `check.py`: PASS for the new model (largest confidence gap 1.5e-6) and the current one.
8-bit weights gave no gain on the Mac for the larger Whisper shape, so they are not used.

Real server, 1 stream, 6 options, 3 runs each, taken in turns, while the Mac was training on battery:

| ms per update | Middle | Slowest 5% |
|---|---|---|
| Live today (old code, step3c Conformer) | 6.6, 4.4, 4.1 | 12.9, 9.2, 5.9 |
| cc8cb6c (old code) | 8.5, 6.2, 6.0 | 16.1, 9.4, 9.3 |
| **cc8cb6c model, new code** | 3.5, 3.3, 3.2 | 7.0, 7.3, 6.3 |
| Whisper-tiny shape, random weights, new code | 5.5, 6.0, 5.8 | 9.6, 11.2, 9.8 |

**Railway, estimated, not measured.** Live today it was 16.4 ms middle and 24.3 ms slowest 5% (87 updates). Scaling by the
Mac ratio to today's code (0.68 back to back, 0.75 in the server; Whisper 1.09 and 1.3):

| | Middle | Slowest 5% | Goal 20 ms |
|---|---|---|---|
| cc8cb6c model, new code | 11-12 ms | 17-18 ms (later: 17-21, section 8) | borderline |
| Whisper-tiny | 18-21 ms | 26-32 ms | likely **missed** |

The estimate is rough: Railway has another kind of CPU and shares it with others.

## 8. Whisper-tiny as teacher, and the student (2026-12-23)

**Teacher:** the Whisper-tiny sound encoder, fine-tuned for 6 passes. **Student:** the same Conformer as cc8cb6c (same size),
started from cc8cb6c and trained for 6 more passes to match the teacher's scores as well as the labels.
Both got a new `none` head and the same `none` rule as section 3 (teacher lowered by 0.20, student by 0.10).
Tune clips only. **The frozen test has still not been scored.**

### Student vs cc8cb6c

Same clips and lists, paired 95% intervals. Confidence gap (ECE) in points, each model with its own temperature (student 1.105).

| Tune list | cc8cb6c | Student (95%) | Change (95%) | Confidence gap | Teacher |
|---|---|---|---|---|---|
| Known, random | 95.1 | 95.1 (94.6-95.6) | +0.0 (-0.2, +0.2) | 2.0 -> 1.7 | 95.1 |
| **Known, sound-alike** | 86.0 | 86.8 (86.0-87.7) | **+0.9** (+0.6, +1.1) | 3.0 -> 2.0 | 87.8 |
| Known, random, left out | 99.3 | 99.4 (99.3-99.5) | +0.1 (+0.0, +0.2) | 1.0 -> 1.1 | 99.6 |
| **Known, sound-alike, left out** | 69.4 | 73.9 (73.0-74.7) | **+4.5** (+4.1, +4.8) | 6.4 -> 4.6 | 77.2 |
| Hidden, random | 92.4 | 91.9 (90.3-93.4) | -0.4 (-1.1, +0.2) | 2.7 -> 2.3 | 92.3 |
| Hidden, sound-alike | 76.7 | 76.7 (73.4-79.9) | -0.0 (-1.0, +1.0) | 1.9 -> 0.7 | 78.2 |
| Hidden, random, left out | 98.6 | 98.7 (98.1-99.2) | +0.1 (-0.2, +0.4) | 2.1 -> 2.1 | 99.1 |
| **Hidden, sound-alike, left out** | 52.6 | 56.9 (53.1-61.0) | **+4.4** (+3.1, +5.6) | 14.9 -> 13.0 | 60.5 |
| Speech Commands, random | 98.3 | 98.6 (97.8-99.2) | +0.3 (-0.0, +0.7) | 0.4 -> 0.2 | 98.7 |
| Speech Commands, left out | 92.7 | 93.4 (91.2-95.3) | +0.7 (-0.0, +1.4) | 0.3 -> 1.0 | 94.3 |
| Only noise or quiet (104) | 100 | 100 | 0 | 1.2 -> 0.6 | 100 |

Known random is equal by design: the `none` rule sets every model to 95% there, on these same clips.

**One close word** (like the spec's "wife" with `wifi, billing, phone`): right word left out, 1 of its 3 nearest sound-alikes,
the rest random. 8,000 tune clips each. The close word is drawn differently from section 4, so do not compare across.

| Words, options | cc8cb6c | Student | Change (95%) | Teacher |
|---|---|---|---|---|
| Known, 3 | 86.0 | 88.4 | +2.4 (+1.6, +3.3) | 90.6 |
| Known, 10 | 88.7 | 90.6 | +1.9 (+1.2, +2.8) | 92.0 |
| Hidden, 3 | 79.9 | 81.6 | +1.8 (+0.9, +2.7) | 84.2 |
| Hidden, 10 | 83.1 | 84.7 | +1.6 (+0.6, +2.5) | 86.7 |

### Verdict

- **Better, a little, at one thing: sound-alikes.** Mostly saying `none` when the right word is missing.
- **No real change on random lists or on picking a new (hidden) word.** Hidden random is 0.4 lower, within the noise.
- **The 90% `none` goal on sound-alike lists is still missed:** 73.9% known, 56.9% hidden.
- **It is not proven that the teacher caused the gain.** The student also had 6 more passes and a freshly fitted `none` head.
  No run with the same passes and no teacher was made. The student got about half of the teacher's gain on known sound-alike lists and
  on hidden ones with the word left out, and none of it on hidden sound-alikes with the word in.
- **The quick checks per pass** (2,000 clips, old-style `none` part) are mostly flat. From pass 1 to 6 known random fell, 91.7 -> 89.7, while known
  sound-alike left out rose, 59.1 -> 68.6: much of that is `none` getting more eager. The table above holds known random equal, so
  its gains are not just that. cc8cb6c's last quick check was 89.7 and 64.1.

### Single clips (C++, one clip each, only a hint)

| Said | Options | cc8cb6c | Student | Teacher | Spec |
|---|---|---|---|---|---|
| for | four, five | four 68% | four 56% | four 55% | four |
| wife | wifi, billing, phone | none 59% | **wifi 67%, wrong** | none 73% | none |
| internet | wifi, billing, phone | none 100% | none 100% | none 100% | none |
| five | five, fine, nine, wifi | none 90% | none 75%, wrong | none 79% | five |

The student fails the spec's own "wife" case on this clip; cc8cb6c does not. Over 8,000 clips of that kind it is better, not worse.

### C++ and speed

`check.py`: **PASS** for the student (largest confidence gap 1.2e-6) and the teacher (3.9e-6). `test_split.py`, `test_model.py`: 6 passed.

Real server, 1 stream, 6 options, 3 runs each, taken in turns, Mac otherwise idle:

| ms per update | Middle | Slowest 5% |
|---|---|---|
| Live today (old code, step3c) | 14.0, 14.2, 14.4 | 15.5, 16.6, 15.6 |
| cc8cb6c, new code | 10.4, 11.1, 11.6 | 11.7, 13.1, 13.3 |
| **Student, new code** | 11.5, 11.7, 11.6 | 13.2, 12.8, 13.3 |
| Whisper-tiny itself | 18.1, 18.0, 17.0 | 19.4, 19.4, 19.7 |

All times are higher than in section 7, for the unchanged programs too. A likely cause is that an idle Mac runs its CPU slower;
this was not checked. Only compare rows within one table.

**Railway, estimated, not measured** (live today: 16.4 middle, 24.3 slowest 5%). The student has the same shape and code as cc8cb6c.
Low end uses section 7's back-to-back ratio (0.68), high end this table's (0.82 middle, 0.85 slowest 5%):

| | Middle | Slowest 5% | Goal 20 ms |
|---|---|---|---|
| Student (and cc8cb6c, new code) | 11-13 ms | 17-21 ms | middle met; slowest 5% **borderline** |
| Whisper-tiny itself | 18-21 ms | 26-32 ms | slowest 5% likely missed |

This replaces section 7's "17-18 ms, likely met" for the slowest 5%.

### Not done

Frozen test not scored. No control run without the teacher. Railway not measured. Nothing pushed or deployed.

### How to rerun

```
cd audio-decider/train      # W = ../../audio-decider-data/whisper, A = .../accuracy, S = .../distill
uv run python train2.py --whisper $W/start.pt                # teacher (start.pt is made by whisper.py), about 4.5 h awake
uv run python distill.py                                      # save the teacher's scores, about 1 h, 1.8 GB
uv run python train2.py --distill $A/checkpoints/last.pt      # student, 213 min
# then fit_none.py, evaluate2.py, --shift, evaluate2.py, calibrate.py, compare.py, export.py as in "How to rerun" above, with S for A
```

## 9. Final test, scored once (2026-12-24)

The owner chose the student and said to deploy. `train/final_once.py` scored it once on the frozen set of section 2 (hashes checked first),
next to today's live model (step3c). Nothing was tuned or changed after seeing these numbers. The set is now used up.

Percent right, 10 options + `none`, 95% intervals that re-draw speakers and words; the change is paired. "A" is final_a (known
words, 52,588 clips), "B" is final_b (words never trained or tuned on, 20,736 clips).

| Final test list | Live today | Student (95%) | Change (95%) | Confidence gap, now -> student |
|---|---|---|---|---|
| **A, random** | 92.7 | **95.3** (94.4-96.1) | +2.6 (+2.2, +3.1) | 4.6 -> 2.1 |
| A, sound-alike | 83.6 | 87.2 (85.7-88.7) | +3.6 (+3.1, +4.2) | 10.8 -> 2.9 |
| A, random, left out | 99.2 | 99.3 (99.2-99.5) | +0.1 (+0.0, +0.3) | 1.2 -> 1.2 |
| A, sound-alike, left out | 44.0 | 72.9 (71.2-74.4) | +28.9 (+27.5, +30.1) | 16.9 -> 4.4 |
| **B, random** | 89.6 | **91.7** (90.1-93.0) | +2.1 (+1.4, +2.9) | 1.9 -> 1.4 |
| B, sound-alike | 80.1 | 81.3 (79.0-83.3) | +1.2 (+0.3, +2.1) | 6.6 -> 1.7 |
| B, random, left out | 99.4 | 99.5 (99.3-99.7) | +0.2 (-0.0, +0.4) | 1.0 -> 0.9 |
| B, sound-alike, left out | 46.2 | 67.9 (65.8-69.4) | +21.7 (+20.0, +23.1) | 17.8 -> 9.6 |

Against the spec goals:

| Goal | Student | |
|---|---|---|
| Right on top, 95% on A | 95.3 random; 87.2 sound-alike | random **met**, only just (interval 94.4-96.1); sound-alike **not met** |
| Right on top, 85% on B | 91.7 random; 81.3 sound-alike | random **met**; sound-alike **not met** |
| `none`, 90% | random 99.3 A, 99.5 B; sound-alike 72.9 A, 67.9 B | random **met**; sound-alike **not met** |
| Confidence gap under 3 on A | 2.1 random; 2.9 sound-alike; left out 1.2 random, 4.4 sound-alike | **met** except sound-alike, left out |
| Confidence gap under 5 on B | 1.4 random; 1.7 sound-alike; left out 0.9 random, 9.6 sound-alike | **met** except sound-alike, left out |

The spec does not say which kind of list the goals mean, so both are shown.

**Test C was not scored.** No unused Speech Commands clips are left (section 2). On tune, the student had 98.6 random and 93.4 left out.
The speakers are not new either (section 2). cc8cb6c and the teacher were not scored on this set.

Per-list numbers: `reports/accuracy_final_results.json` ("conformer" is live today, "new" is the student).

## 10. Smaller word bank for the upload (2026-12-24)

The word bank was 58.8 MB of 32-bit floats and the Railway upload timed out. It is now `bank.i8`: 128 int8 numbers and one scale per
word, 15.2 MB. The server turns it back into floats when it starts. Nothing else in the model changed. Chosen on tune only; the final
test was not scored again, so section 9 was measured with the float bank.

Full tune sets, same clips and lists, change in percent right against the float bank. "Moved" = answers (one clip with one list) where some confidence moves by over 0.01:

| Bank | Size | Largest change on any list | Top answer changes | Moved | Largest move |
|---|---|---|---|---|---|
| float16 | 29.4 MB | 0.01 | 11 of 425,730 | 0 | 0.001 |
| **int8, a scale per word** | 15.2 MB | 0.02 | 316 of 425,730 | 1,421 (0.33%) | 0.028 |
| int8, a scale per column | 14.7 MB | 0.09 | 451 of 425,730 | 5,879 (1.4%) | 0.035 |

**Rule 16 (proposed)** asks for the same top option as Python on every test clip and confidences within 0.01. `check.py` still says **PASS** on its 11
clips (largest gap 0.0035, was 0.0000012). On all tune clips int8 breaks the rule on a few answers in a thousand; float16 would keep every
confidence within 0.01.

Mac server, 3 runs each, in turns, ms per update: float bank 10.8, 11.5, 10.6 middle and 11.9, 12.7, 12.1 slowest 5%;
int8 bank 10.6, 11.8, 11.8 and 11.6, 12.8, 12.6. No clear change. Start time is the same.

Models exported before this (`bank.f32`) need `export.py` again to run with the new C++.
