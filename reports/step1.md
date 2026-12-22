# Step 1 report: data split and first model

Date: 2026-12-21. Spec: SPEC.md (draft 5).

**Result: 98.6% right on top on known tune words (95% interval 98.3% to 98.9%).**
The goal was over 80%. Step 1 is done on the first run; no changes were needed.

## 1. Data

**Sources**
- Multilingual Spoken Words (MSWC), English, CC BY 4.0, 16 kHz wav.
- CMU Pronouncing Dictionary (`cmudict.dict`, BSD-style licence), for word -> speech sounds.
- Speech Commands: not used yet (see "What I'd change").

**Which part of MSWC.** The MSWC train tars are sorted by word and filled by volume
(for example, two whole train tars are only "was"), so a few train tars would give
a few words, not a sample. Instead I downloaded all of MSWC's own **dev and test tars**
(24 files, 15.4 GB of 74 GB). Together they hold about 20% of the clips of every word.
MSWC's own train/dev/test labels are ignored: our split is by speaker (below).

**Our split, over all 6.6 M MSWC clips**

| Group | Role | Speakers |
|---|---|---|
| 1 | Train | 42,201 |
| 2 | Tune | 5,237 |
| 3 | Test A / Test B | 5,341 |

| Words | Count |
|---|---|
| Words with clips | 38,150 |
| Skipped, not in CMU dict | 4,306 words (59,152 clips) |
| Hidden, Tune | 250 |
| Hidden, Test B | 500 + wifi + billing = 502 |
| Known (everything else in the dict) | 33,092 |

**What step 1 trained and scored on**

| Set | Speakers from | Words | Clips | Speakers | Clips per word |
|---|---|---|---|---|---|
| Train | group 1 | 2,000 most common known words | 339,887 (94 h) | 25,422 | 62 to 300, median 138 |
| Tune | group 2 | same 2,000 words | 31,964 (9 h) | 2,796 | 3 to 20, median 18 |

The train set has at most 300 clips per word and the tune set at most 20, picked at random (seed 1).
Group 3 clips were never unpacked.

## 2. Split rules and where they live

- **Speaker -> group:** `sha256(speaker id) mod 100`. 0 to 79 = group 1, 80 to 89 = group 2,
  90 to 99 = group 3. So one speaker is always in exactly one group.
- **Hidden words:** picked at random (seed 20261221) from dictionary words with at least
  100 clips in all of MSWC (7,247 words). The 35 Speech Commands words are never hidden,
  because Speech Commands clips may join training and Test C uses those words.
  First 250 -> Tune, next 500 -> Test B, plus `wifi` and `billing` (named in the spec).
  `phone` came out as a Tune hidden word by chance.
- **Speech sounds:** the first CMU pronunciation, stress digits removed (`wifi` -> `W AY F AY`).
- **Checked by a test** (`train/test_split.py`, on the real saved files; 2 passed):
  250 Tune hidden words, 500 + wifi + billing for Test B, no overlap between them;
  every train clip is from group 1, every tune clip from group 2, and no hidden word is in the train set.

Saved in git, folder `audio-decider/splits/`:

| File | What |
|---|---|
| `speaker_groups.csv.gz` | every speaker and their group |
| `hidden_tune.txt` | 250 hidden words for Tune |
| `hidden_test_b.txt` | 502 hidden words for Test B |
| `known_words.tsv` | known words, clip counts per group, speech sounds |
| `skipped_not_in_cmudict.txt` | the 4,306 skipped words |
| `summary.txt` | the counts above |

Large files (sound, checkpoints, logs) are outside git in `audio-decider-data/`
(`raw/` = downloads, `step1/` = unpacked clips, sets, checkpoints, logs).

## 3. Model

| Part | What | Numbers learned |
|---|---|---|
| Spectrogram | 80 log-mel bands, 25 ms windows, 10 ms steps, 1.5 s -> 80 x 151; each clip scaled to mean 0, spread 1 | 0 |
| Sound encoder | small CNN: 4 stages of two 3x3 convolutions (32, 64, 128, 256 channels), average, then 128 numbers, length 1 | 1,205,536 |
| Word encoder | speech-sound embeddings (64) -> 2-layer two-way GRU (128) -> average -> 128 numbers, length 1 | 480,896 |
| Match | cosine x learned scale (ended at 49), softmax | 1 |

The sound encoder is the small CNN the owner chose. No Conformer was needed.

**Training.** Each 1 s clip is put at a random place in the 1.5 s window, with random
loudness (x0.3 to x1.5) and Gaussian noise 5 to 40 dB below the word. Each clip is scored
against **all 2,000 training words** at once, with cross-entropy. That is a large version
of the spec's "right word + random words" list. AdamW, learning rate 0.002 with warm-up and
cosine decay, batch 256, 12 passes over the data.

**Time:** 58 minutes on the Mac (Apple M6, PyTorch 2.16 on MPS), about 4.9 min per pass.

## 4. Step 1 score

10 options per clip: the right word + 9 other random known words (from the 2,000), fixed by seed 7.
Right = the right word has the highest confidence. Guessing gets 10%.
The 95% interval comes from 1,000 re-draws of **speakers and words** (each re-draw picks speakers
with replacement and words with replacement; a clip counts as often as its speaker x its word).

| Set | Clips | Right on top | 95% interval |
|---|---|---|---|
| Known tune words | 31,964 | **98.63%** | 98.32% to 98.89% |

This is the **last** checkpoint, not the best one, so the number was not picked by looking at tune.
(The best epoch was 98.66%, nearly the same.)

Tune score after each pass: 95.1, 96.5, 97.4, 97.7, 97.6, 98.2, 98.3, 98.6, 98.6, 98.6, 98.7, 98.6 (%).

## 5. Example outputs (top 4 of the 10 options)

```
said 'via'       -> via 1.00, amount 0.00, tried 0.00, worked 0.00        right
said 'hope'      -> hope 1.00, culture 0.00, horses 0.00, length 0.00     right
said 'mountain'  -> mountain 1.00, vehicles 0.00, families 0.00           right
said 'famous'    -> famous 0.96, silence 0.04, via 0.00, worth 0.00       right
said 'memory'    -> memory 1.00, man 0.00, ran 0.00, background 0.00      right
said 'spot'      -> part 0.69, spot 0.31, guard 0.00, past 0.00           WRONG
said 'law'       -> hour 0.95, ran 0.04, law 0.00, older 0.00             WRONG
said 'unable'    -> dreams 0.75, annual 0.11, milk 0.06, pretty 0.03      WRONG
said 'completed' -> bridge 0.58, roads 0.18, wooden 0.13, prince 0.04     WRONG
```

## 6. What went wrong

- **Downloads were slow and broke.** Hugging Face gave about 3 to 4 MB/s and reset many
  connections; I resumed them. Getting the data took about 1.5 hours, longer than training.
- **The torch install stalled** behind the downloads and timed out once; a second try worked.
- **`python -I` hides the script's own folder,** so `train.py` could not import its own files.
  `-I` stays on for the scripts that read downloaded files with no local imports
  (`split.py`, `prepare.py`, `data.py`); `train.py` and `evaluate.py` run without it.
  Downloaded files only ever sit in `audio-decider-data/raw/` and are read as data.
- **Too sure.** Wrong answers still get high confidence (`law` -> `hour` 0.95). The scale grew
  to 49, so confidences are near 0 or 1. Step 3 (temperature scaling) is meant for this.
- **Some errors look like bad clips.** `completed` -> `bridge` and `unable` -> `dreams` share no
  sounds; MSWC clips are cut from sentences by a machine, so some hold the wrong piece. Not checked by ear.
- **The task was easy.** 9 random words rarely sound like the right one. Sound-alike lists
  (step 2) will be much harder; `spot` vs `part` already shows it.

## 7. What I'd change for step 2

1. **Hidden-word score.** Score the 250 hidden Tune words the same way. With only 2,000 training
   words the word encoder may not reach new words; train on far more words (for example 10,000+,
   with fewer clips each). That likely needs the MSWC train tars too, so plan for a long download.
2. **Sound-alike lists**, in training and scoring: build them from the speech sounds
   (for example, small edit distance between sound strings).
3. **`none`** as its own score from the sound vector alone (the owner's decision), trained with
   lists that leave out the right word, plus noise-only and quiet windows.
4. **Speech Commands** train split mixed in (words said alone; spec Training rule 3), and real
   background noise instead of only Gaussian noise.
5. **Several pronunciations.** Use all CMU pronunciations (`wifi` has two), not only the first.
6. **Tune clips per word** are only up to 20; for hidden words, keep all of them for a tighter interval.

## Fixed after step 1: padding bug in the word encoder

The C++ check found that a word's vector changed with the other words in its batch
("wife" alone vs next to "internet": cosine 0.988, not 1). The average over sounds
already skipped padding; the cause was the GRU's backward half, which reads from the
last column, so a short word read the padding first. Fix (`train/model.py`, `WordEncoder`):
the backward half reads each word reversed within its own length, so padding always
comes after the real sounds. Same size (480,896 numbers), still exports to ONNX.
Check: `train/test_model.py` (same vector alone and padded in a batch; spec rules 10, 11, 16).
It failed before the fix and passes after. `cpp/tools/check.py` passes on the fixed encoder
(random weights; largest confidence gap 6.4e-7).

The 98.6% above came from the old encoder. In that score all 2,000 words were encoded in one
batch, so every word had the same padding each time, and the score stands as measured.
The step 1 checkpoint does not load into the fixed encoder. Step 2 trains a new model anyway.

**How the scale goes to C++.** Today `cpp/tools/export_random.py` writes `scale.txt`,
one number: `exp(log_scale)`, capped at 100. C++ multiplies cosines by it before softmax.
Step 3 adds temperature scaling. The plan (default, owner to confirm) is still one number in
`scale.txt`: the learned scale divided by the tuned temperature. That way C++ does not change.

## How to rerun

```
cd audio-decider/train
uv run python -I split.py        # split + hidden words (needs raw/splits and raw/cmudict)
uv run python -I prepare.py      # unpack the clips we need from the MSWC tars
uv run python -I data.py         # build train/tune sets
uv run python -I -m pytest test_split.py
uv run python train.py           # ~1 h
uv run python evaluate.py        # step 1 score, interval, examples
```

Not done or not checked: Test A, B and C were not scored (spec: once, at step 3).
Wrong clips were not listened to. Speech Commands was not downloaded.
