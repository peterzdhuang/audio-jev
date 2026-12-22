# Step 6, wired: server with the real cpp/ scorer, speed chart (random weights)

Status: `server/` now scores with the real C++ path (`Model` + `TemporaryLogMel`) instead of
the fake. No grouping (open question #2 not decided): every update is scored alone.
The model is still the **random-weights** export. Nothing committed or pushed.

**Max streams that still hold 10 updates/s on this Mac: about 110.**
At 120, updates fall to 8.8/s per stream and p95 passes 100 ms.

## Speed chart

![Streams vs time per update and updates/s](step6-speed.png)

Raw numbers: `reports/step6-speed.json`. Apple M6, 12 cores, server `--threads 12`. Server and
load client run on the same Mac. Each count ran 10 s with 6 options per stream and a 1 s speech clip looped.

| Streams | Served | Updates/s per stream (client p50 / server) | Time per update p50 / p95 (ms) | Scorer call alone p50 / p95 (ms) |
|---|---|---|---|---|
| 1 | 1 | 9.9 / 10.00 | 4.0 / 4.6 | 3.5 / 4.1 |
| 10 | 10 | 9.9 / 10.00 | 5.8 / 7.5 | 5.7 / 7.3 |
| 25 | 25 | 9.9 / 10.00 | 9.5 / 14.5 | 5.6 / 10.8 |
| 50 | 50 | 9.9 / 10.00 | 17.1 / 28.4 | 6.2 / 12.2 |
| 75 | 75 | 9.9 / 10.00 | 26.5 / 53.8 | 8.2 / 13.9 |
| 100 | 100 | 9.9 / 9.89 | 38.0 / 71.6 | 9.2 / 15.1 |
| **110** | 110 | 9.9 / 10.06 | 50.3 / 87.7 | 10.0 / 15.4 |
| 120 | 120 | 9.2 / 8.78 | 74.9 / **161.9** | 10.1 / 15.8 |

- "Time per update" is the server's `update_ms`: from when the update was due until its result was
  ready. It includes waiting for a free thread.
- "Scorer call alone" is `score_ms`. One call is 3.5 ms when nothing else runs. It grows to about 10 ms
  as the cores fill up.
- The sweep stops at the first count under 9.5 updates/s or over 100 ms p95. I use 9.5, not 10, because
  with 100 ms ticks the client measures about 9.9 even for one stream.
- Why about 110: 110 streams x 10/s x about 10 ms = about 11 core-seconds each second, on 12 cores.
  The CPU is full, and the load client shares it.
- The waiting grows earlier than that (25 streams: p50 9.5 ms vs 5.6 ms in the scorer). All streams start
  together, so their updates fall due at the same moment and queue behind 12 threads.
- A single live user stays under the 20 ms goal (4.0 / 4.6 ms). The 20 ms line on the chart is that
  one-stream goal; the spec sets no goal per stream count ("measure first").

## Thread safety: how

One `OnnxScorer` is shared by all server threads (`server/onnx_scorer.h`):

| Part | Why it is safe |
|---|---|
| `Model` (cpp/src/model.h) | One ONNX session per encoder, shared. ONNX Runtime allows `Run()` from many threads at once on one session. The dictionary and scale are read-only after construction. Tensors and results are local to each call |
| ONNX threads | `Model(..., threads = 1)`: each call uses 1 thread. The server's 12 threads give the parallelism, so calls don't fight over cores. Live and the clip program keep ONNX's default |
| `TemporaryLogMel` | Only reads its tables. Its buffers are local to each call |
| Each stream's options | Option vectors live in that stream's `PreparedOptions`, read-only after `prepare()` |

No locks are needed. `prepare()` also runs from many threads (word encoder, same reason).

## Other checks with the real scorer

| Check | Result |
|---|---|
| `["wifi", "Wi-Fi"]` | `{"error":"the same option twice: wifi"}` (rules 5, 6) |
| `["wifi", "qzxvbn"]` | `{"error":"word missing from the sounds dictionary: qzxvbn"}` (rule 6) |
| Limit 10, 12 streams | 10 served at 9.7 updates/s, 2 got `busy` in 1.5 ms (rule 18 shape, not the real test) |
| `cpp/tools/check.py` after the `Model` change | PASS: rule 16 both ways, rules 5, 6, 9, 10, 11 |

## Build and run

```sh
brew install boost onnxruntime        # your terminal; see the note below
cd server && make                     # ORT_DIR=... BOOST_INCLUDE=... to point elsewhere
ulimit -n 20000
build/server --max-streams 200 &      # --models DIR and --dict PATH are optional
uv run --with matplotlib speed_chart.py --wav ../cpp/build/check/0_wife.wav   # -> build/speed.png + .json
```

Install note: `brew install` cannot run in my sandbox. `brew fetch boost` works, so I unpacked the Boost 1.92
bottle into my scratch folder and built with `make BOOST_INCLUDE=<that>/include
ORT_DIR=../cpp/third_party/onnxruntime-osx-arm64-1.32.0`. The scratch copy goes away with this session.

## What changed

| File | Change |
|---|---|
| `server/onnx_scorer.h` | New: the real `Scorer` (cpp/ `Model` + `TemporaryLogMel`). `none` is always 0 for now |
| `server/server.cpp` | Uses one shared `OnnxScorer`; `--models`, `--dict`; clear error if the model files can't load |
| `server/fake_scorer.h` | **Deleted.** Not needed: the real scorer is fast enough to test the server with |
| `server/Makefile` | Builds `cpp/src/model.cpp` and `spectrogram.cpp` in; links ONNX Runtime (`ORT_DIR`) |
| `server/speed_chart.py` | New: the stream sweep and chart |
| `cpp/src/model.h`, `model.cpp` | `Model(models, dict, threads)` loads once; `encode_options()` per option list; `confidences(spec, vectors)` per update. Dictionary now loaded once into memory |
| `cpp/src/main.cpp`, `live/scorer.h` | Follow the new `Model` calls. No change in behaviour |

## Waiting on

- **#2 grouping:** not added. `group_size` stays 1. Grouping would run the sound encoder on many streams
  in one call, which is where more streams per Mac would come from.
- **#1 spectrogram:** still `TemporaryLogMel`. A faster or slower real one changes these numbers.
- **Real model:** a different sound encoder size changes every number here. Re-run `speed_chart.py`.
- **`none`:** always 0 until the model has its none part (spec step 2).
- **Rule 17** (many streams never change a confidence by more than 0.01): not tested. With no grouping each
  call is the same math as one stream, so it should hold, but that is not checked.

## Not done / not checked

- I did not time the spectrogram apart from the encoder.
- The load client ran on the same Mac, so the real server limit is somewhat higher than 110.
- Only one thread count (12) was tried.
