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

Conformer model, fresh test set scored once, 10 options + `none`.
From [reports/step3-conformer.md](reports/step3-conformer.md).

| Check | Result | Spec goal |
|---|---|---|
| Right word on top, known words (fresh A) | 87.8% | 95% (not met) |
| Right word on top, new words (fresh B) | 90.2% | 85% (met) |
| Time per update, C++ server on CPU | ~11.5 ms (p50) | under 20 ms (met) |
