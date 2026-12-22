# Audio Decider

Someone says one word into the mic. You give a short list of option words.
Audio Decider gives a live confidence for each option, plus `none` when the word
is not on the list. It matches how the word sounds, not what it means. Option
words can be new words the model never heard in training, as long as they are in
the CMU Pronouncing Dictionary. Python trains the model once; C++ runs it live.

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

Diagram: [docs/architecture.drawio](docs/architecture.drawio) (open in
[app.diagrams.net](https://app.diagrams.net)). No PNG export yet; the same
picture as text:

```mermaid
flowchart LR
  mic[Mic / browser] --> a16[16 kHz audio] --> win[1.5 s window] --> mel[Log-mel 80x151] --> senc[Sound encoder<br>Conformer] --> svec[128-d sound vector]
  opt[Option words] --> cmu[CMU dictionary] --> ph[Phonemes] --> wenc[Word encoder<br>GRU] --> wvec[128-d word vectors]
  svec --> cos[Cosine x scale]
  wvec --> cos
  svec --> none[None head]
  cos --> soft[Softmax]
  none --> soft
  soft --> conf[Confidences<br>options + none]
```

```mermaid
flowchart LR
  py[Python training<br>PyTorch] --> onnx[ONNX export] --> ort[C++ ONNX Runtime]
  ort --> live[Live terminal]
  ort --> ws[WebSocket server] --> web[Web page]
```

## Results

Conformer model, fresh test set scored once, 10 options + `none`.
From [reports/step3-conformer.md](reports/step3-conformer.md).

| Check | Result | Spec goal |
|---|---|---|
| Right word on top, known words (fresh A) | 87.8% | 95% (not met) |
| Right word on top, new words (fresh B) | 90.2% | 85% (met) |
| Time per update, C++ server on CPU | ~11.5 ms (p50) | under 20 ms (met) |

## Layout

| Path | What |
|---|---|
| `SPEC.md` | The spec |
| `train/` | Python data prep, model, training, export |
| `splits/` | Fixed speaker split and hidden-word lists |
| `cpp/` | C++ model and spectrogram (ONNX Runtime), one clip in |
| `live/` | Live mic, bars in the terminal |
| `server/` | WebSocket server; also serves the web page |
| `web/` | Web page and mic worklet |
| `tests/spec/` | Draft tests from spec rules |
| `reports/` | Step reports |
| `docs/` | Architecture diagram |

## Status

Done: steps 1-6 of the spec build order (training, `none`, confidence, C++ clip,
live mic, server, web page). Left:

- Right-on-top on known words is below the 95% goal; `none` on sound-alike lists
  is 38-53% (goal 90%). See [reports/step3-conformer.md](reports/step3-conformer.md).
- Time to show and false alarms are not measured yet.
- The spectrogram in C++ is temporary; step 7 (CUDA spectrogram) is not started.
- No one has spoken into the web page yet ([reports/web.md](reports/web.md)).
