# Step 4: C++ program, one clip in, confidences out (issue #9)

Status: built and checked on a **random-weights** model. Rule 16 passes on 10 clips.
Nothing committed or pushed.

## What is where

| Path | What |
|---|---|
| `cpp/src/main.cpp` | The program: options -> dictionary -> word encoder; clip -> spectrogram -> sound encoder; match -> softmax |
| `cpp/src/spectrogram.h` | The one spectrogram interface. Today: reads a file Python made (open question #1) |
| `cpp/src/miniaudio.c`, `cpp/third_party/miniaudio.h` | WAV reading (miniaudio 0.11.26, one header) |
| `cpp/tools/export_random.py` | Imports `Matcher` from `train/model.py`, writes the two ONNX files with random weights |
| `cpp/tools/check.py` | Runs C++ and Python on the same clips and model: rule 16, plus rules 5, 6, 9, 10, 11 |
| `cpp/models/` (ignored) | `sound_encoder.onnx`, `word_encoder.onnx`, `scale.txt`, `random.pt` |

## Build and run

```sh
cd cpp/tools && uv sync                       # torch, torchaudio, onnx, cmake
uv run export_random.py                       # -> cpp/models/
cd .. && tools/.venv/bin/cmake -S . -B build -DCMAKE_PREFIX_PATH=$PWD/third_party/onnxruntime-osx-arm64-1.32.0
tools/.venv/bin/cmake --build build
cd tools && uv run check.py                   # rule 16 + rule checks, prints PASS or FAIL
```

ONNX Runtime: `brew install` failed here (brew's own sandbox cannot start inside the
agent sandbox). So I used the official release `onnxruntime-osx-arm64-1.32.0.tgz` from
GitHub, unpacked in `cpp/third_party/`, and cmake from PyPI. On your own terminal,
`brew install cmake onnxruntime` works too: drop the `-DCMAKE_PREFIX_PATH`.

One clip by hand:

```sh
cd cpp && build/audio_decider --spec build/check/0_wife.f32 models \
    ../../audio-decider-data/raw/cmudict/cmudict.dict build/check/0_wife.wav Wi-Fi billing phone
# {"wifi": 0.074408, "billing": 0.104149, "phone": 0.821442}     (random weights)
```

The `.f32` file is the spectrogram Python made: 80 x 151 float32. `check.py` writes them.

## Rule 16 result (random weights, same model in both)

| Clip | Options | Top, Python | Top, C++ | Largest diff |
|---|---|---|---|---|
| wife | 4 | phone | phone | 4.5e-07 |
| five | 4 | nine | nine | 4.1e-07 |
| for | 2 | five | five | 7.6e-08 |
| four | 5 | one | one | 3.6e-07 |
| internet | 4 | phone | phone | 4.1e-07 |
| home | 10 | home | home | 5.0e-07 |
| however | 10 | digital | digital | 4.1e-07 |
| had | 10 | association | association | 4.1e-07 |
| him | 10 | him | him | 4.9e-07 |
| international | 10 | aging | aging | 4.9e-07 |

Top matches on 10 of 10. Largest difference 5.0e-07, limit 0.01. Lists include
sound-alikes (wifi/wife, five/fine/nine). The 5e-07 is mostly C++ printing 6 decimals.

Other rules, on the C++ program (all ok):

| Rule | Check | Result |
|---|---|---|
| 6 | broken file, no sound data, clip over 2 s, 1 option, same option twice (`wifi`, `Wi-Fi`), word not in dictionary | each: exit 1, `error: ...`, no output |
| 5 | `Wi-Fi` gives the same result as `wifi` | ok |
| 10 | options reordered, same result | ok |
| 11 | same clip twice, same output | ok |
| 9 | adds up to 1, within 1e-5 (tolerance is issue #9 question 4) | ok |

## Waiting on open question #1 (spectrogram in C++)

- The C++ program reads the WAV and checks it, but takes its spectrogram from a file
  Python made. So rule 16 today checks everything **after** the spectrogram.
- When #1 is decided: write one class behind `Spectrogram` in `cpp/src/spectrogram.h`,
  replace `SpectrogramFromFile` in `main.cpp`, drop the `.f32` argument, re-run `check.py`.
  The spec says this is the most likely place for C++ and Python to differ.
- Placing a clip in the 1.5 s window (Python puts it in the middle, like `train.py center()`)
  also lives on the Python side for now. Clips over 1.5 s wait on issue #9 question 1.

## Waiting on the real model

- **`none` is not there.** Rule 8 says `none` is always added. `train/model.py` has no
  `none` part yet (spec step 2), so the output has the options only. When the model has it,
  C++ needs: where the `none` score comes out (a second output of `sound_encoder.onnx`?).
- **Softening number.** Today `scale.txt` holds `exp(log_scale)` (10.0 for random weights).
  Step 3 adds temperature; #8 decides how it is shipped. C++ reads one number from `scale.txt`.
- Real files drop into `cpp/models/` with the same names: `check.py` then needs a
  `random.pt` equivalent (the trained PyTorch weights) for the Python side.
- Rule 16 on "every test clip" (Test A, B, C or a set) is issue #9 question 3.
  `check.py` uses 10 clips from the prepared chunks.
- More than 20 options is not an error yet (issue #9 question 2).

## Found in the model (for whoever owns train/)

The word encoder's vector for a word changes with the **other** options in the list.
`phones_to_ids` pads every word to the longest one, and the backward GRU reads the padding.
Measured on the random model: `wife` alone vs `wife` next to `internet`: cosine 0.988, not 1.
So a long option nudges every other option's confidence, and `evaluate.py` (all 2,000 words in
one batch) pads differently from a live list. C++ copies Python exactly, so rule 16 still holds.
A fix would be in `train/model.py` (e.g. packed sequences); I did not touch train/.

## Not done / not checked

- Not wired into the draft `tests/spec/test_cpp.py` (it wants an `audio_decider_cpp:score`
  adapter; test commands are open in issue #5).
- Only 16 kHz mono 16-bit WAVs tested. Other WAVs are converted by miniaudio, untested.
- Speed not measured (not a step 4 goal).

_Update (step 5 wiring): the spectrogram file is now the `--spec` flag; without it C++ uses `TemporaryLogMel`. See reports/step5-wired.md._
