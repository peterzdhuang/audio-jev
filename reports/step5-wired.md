# Step 5, wired: live mic -> real ONNX scorer -> bars (random weights)

Status: the live program now runs the real C++ path from `cpp/`:
mic -> 1.5 s buffer -> spectrogram -> `sound_encoder.onnx` -> match -> bars, 10 updates a second.
The model is still the **random-weights** export, so the bars mean nothing yet.
Nothing committed or pushed.

## Results

| Check | Result |
|---|---|
| Updates per second, mic, 30 s | 301 in 30.01 s = 10.03/s |
| Time per update, mic, 6 options | median **3.17 ms**, p95 **3.63 ms**, max 4.77 ms (goal: under 20 ms) |
| Time per update, mic, 20 options | median **3.05 ms**, p95 **3.52 ms**, max 4.42 ms |
| Time per update, WAV clip, 4 options | median 3.05 ms, p95 4.52 ms |
| Stand-in spectrogram vs Python, 10 clips | largest gap **1.5e-04** (values are scaled to spread 1) |
| Rule 16, C++ makes its own spectrogram, 10 clips | top matches 10 of 10, largest confidence gap 5.0e-07 (limit 0.01) |
| Rule 16, Python's spectrogram, same 10 clips | top matches 10 of 10, largest gap 5.0e-07 |
| Rules 5, 6, 9, 10, 11 on the C++ program | all ok (unchanged from step 4) |
| Live, word missing from dictionary | `error: word missing from the sounds dictionary: qzxvbn`, exit 1 |

"Time per update" is copy the buffer + spectrogram + sound encoder + match + draw the bars,
Release build, this Mac. The mic gave real sound (no silence warning).

## The temporary spectrogram (open question #1 is still open)

- `TemporaryLogMel` in `cpp/src/spectrogram.h` / `.cpp`. Named, commented and reported as a
  **stand-in until #1 is decided**. It is not a pick.
- It copies `train/model.py` `Spectrogram` by hand: torchaudio `MelSpectrogram` defaults
  (n_fft 400, hop 160, Hann window, reflect padding at the edges, power 2, 80 HTK mel bands
  0-8000 Hz), then `log(x + 1e-6)`, then mean 0 / spread 1 over the whole picture.
- It sits behind the same `Spectrogram` interface as before. Once #1 is decided, the real
  version replaces this one class.
- If train/ changes its spectrogram, this copy must change too. `cpp/tools/check.py` part B
  measures the gap every run.
- It uses a plain DFT (400 is not a power of 2). It is fast enough here: the whole update is about 3 ms.

## Build and run

```sh
cd cpp/tools && uv sync && uv run export_random.py         # once: random-weights models
cd ../../live
../cpp/tools/.venv/bin/cmake -S . -B build -DCMAKE_PREFIX_PATH=$PWD/../cpp/third_party/onnxruntime-osx-arm64-1.32.0
../cpp/tools/.venv/bin/cmake --build build
./build/live wifi billing phone                       # mic, Ctrl-C to stop
./build/live --seconds 30 wifi billing phone          # mic, stops and prints timing
./build/live --wav clip.wav wifi billing phone        # a WAV clip played at real speed
cd ../cpp/tools && uv run check.py                    # rule 16 (both ways) + rule checks
```

`--models DIR` and `--dict PATH` override the defaults (`cpp/models`,
`audio-decider-data/raw/cmudict/cmudict.dict`). With brew's ONNX Runtime, drop `-DCMAKE_PREFIX_PATH`.

## What changed

| File | Change |
|---|---|
| `cpp/src/model.h`, `model.cpp` | New: the step 4 code moved into a `Model` class. Options are looked up and encoded once; `confidences(spectrogram)` runs each update |
| `cpp/src/spectrogram.h`, `.cpp` | The interface now takes the 1.5 s window. Adds `TemporaryLogMel` |
| `cpp/src/main.cpp` | Uses `Model`. `--spec file.f32` = Python's spectrogram, else `TemporaryLogMel`. `--dump-spectrogram` writes the one it used |
| `cpp/CMakeLists.txt` | `audio_decider_core` library, shared with live/ |
| `cpp/tools/check.py` | Rule 16 part A (Python spectrogram) and part B (C++ stand-in, plus spectrogram gap) |
| `live/scorer.h` | `FakeScorer` removed; `OnnxScorer` wraps `Model` + `TemporaryLogMel` |
| `live/main.cpp` | Builds `OnnxScorer` once, before the mic opens; `--models`, `--dict`; uses cpp's `normalize` |
| `live/CMakeLists.txt` | Links `audio_decider_core` from `../cpp` |

## Still waiting

- **`none`**: `train/model.py` has no none part yet (spec step 2). The live `none` bar is always 0%,
  and the status line says "none not built". Rule 8 and rule 12 wait on this.
- **Open question #1**: the real C++ spectrogram. Then re-run `check.py`.
- **Real model**: swap in the real `sound_encoder.onnx`, `word_encoder.onnx` and `scale.txt`.
  Then rule 14 (your own voice) and rule 15 (300 ms) can be tried.
- **Padding fix in train/** (the training worker owns it): C++ pads like `phones_to_ids`, so it
  must follow the fix. Re-export the models and re-run `check.py` after it lands.
- **Rule 4, WAV through live = clip result**: not checked. Live slides a 1.5 s window, while the
  clip path puts the clip in the middle. Which live result should equal the clip result is open
  (step5.md item 5).
- Clips over 1.5 s in the C++ clip program with the stand-in spectrogram give a clear error
  (issue #9 question 1). `--spec` still takes them.

## Not done / not checked

- Spectrogram matched on 10 speech clips only, not on silence or noise.
- No new unit tests. `check.py` covers the spectrogram gap and rule 16 end to end.
- Draft `tests/spec/` not touched, as asked.
