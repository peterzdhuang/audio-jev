# Audio Jev

Someone says one word into the mic. You give a short list of option words.
Audio Jev gives a live confidence for each option, plus `none` when the word
is not on the list. It matches how the word sounds, not what it means. Option
words can be new words the model never heard in training, as long as they are in
the CMU Pronouncing Dictionary. Python trains the model once; C++ runs it live.

**Live:** [web-production-fb7b09d4.up.railway.app](https://web-production-fb7b09d4.up.railway.app)

![The web page while listening](docs/page.png)

## Try it

You need the model folder and the CMU dictionary in `../audio-decider-data/`
(not in git), and ONNX Runtime unpacked in `cpp/third_party/` (not in git).

**Web page** (browser mic -> C++ server -> live bars):

```sh
cd server
make ORT_DIR=../cpp/third_party/onnxruntime-osx-arm64-1.32.0 build/server
build/server --max-streams 4
```

Open http://127.0.0.1:8765, allow the mic, type options such as `wifi billing phone`.
What to say and what to expect: [reports/web.md](reports/web.md).

**Live terminal** (mic -> bars in the terminal):

```sh
cd live
cmake -S . -B build -DCMAKE_PREFIX_PATH=../cpp/third_party/onnxruntime-osx-arm64-1.32.0
cmake --build build
build/live --models ../../audio-decider-data/step3c/models wifi billing phone
```

**Training** (Python, `uv`): see `train/` and the "How to rerun" part of
[reports/step3-conformer.md](reports/step3-conformer.md).

## How it works

![Audio Jev architecture](docs/architecture.svg)

Source: [docs/architecture.drawio](docs/architecture.drawio) (open in
[app.diagrams.net](https://app.diagrams.net)).

## Results

Conformer trained to match a fine-tuned Whisper-tiny, frozen test set scored once (2026-12-24), 10 options + `none`.
A = known words, B = words never trained on. From [reports/accuracy-round.md](reports/accuracy-round.md), sections 9 and 10.

| Check | Lists | A | B | Spec goal |
|---|---|---|---|---|
| Right word on top | random | 95.3% | 91.7% | 95% A, 85% B (met) |
| | sound-alike | 87.2% | 81.3% | 95% A, 85% B (not met) |
| Says `none` when the word is not listed | random | 99.3% | 99.5% | 90% (met) |
| | sound-alike | 72.9% | 67.9% | 90% (not met) |

| Time per update, one person talking | Middle | Slowest 5% | Spec goal |
|---|---|---|---|
| Live on Railway (5 readings of 10 s, 2026-12-24) | 6.5-8.4 ms | 10.3-17.1 ms | 20 ms is set for the Mac only |
| Mac | 10.6-11.8 ms | 11.6-12.8 ms | under 20 ms (met) |

The test was scored before the word bank was made smaller for the upload; on tune clips that moved no list by more than 0.02 points.
