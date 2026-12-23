# Web page: try Audio Decider in the browser

Browser mic -> C++ server (WebSocket) -> live bars, one per option plus `none`.
Confidences only: no pick, no cutoff. It matches the word said, not its meaning.
Default model: the **Conformer** (`audio-decider-data/step3c/models`). v1 is one flag away.

## Start it

```sh
cd /Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider/server
make ORT_DIR=../cpp/third_party/onnxruntime-osx-arm64-1.32.0 build/server
build/server --max-streams 4
# v1 instead:  build/server --max-streams 4 --models ../../audio-decider-data/step3/models
```

Then open **http://127.0.0.1:8765** in Chrome, Safari or Firefox. Allow the mic. Ctrl-C stops the server.

## What to try

| Say | Options | Should be on top |
|---|---|---|
| "wifi" | wifi billing phone | wifi |
| "wife" | wifi billing phone | none |
| "internet" | wifi billing phone | none (word, not meaning) |
| "four" | one two three four five | four |
| nothing, or a cough | any | none |
| "wifi" ... pause ... "billing" | wifi billing phone | wifi, then billing |
| anything | wifi qzxvbn | red error: `word missing from the sounds dictionary: qzxvbn` |

Changing the option words while listening applies at once. Bars hold a word for 2.5 s.

## How it works

| Part | File | Job |
|---|---|---|
| Page | `web/index.html` | Option chips, Start/Stop with mic level, bars, errors by their cause. Plain HTML + JS |
| Mic to 16 kHz | `web/worklet.js` | AudioWorklet. Asks the browser for 16 kHz; resamples itself if it can't. Sends 16-bit chunks, 100 ms each |
| Server | `server/server.cpp` | Same messages as before: text `{"options": [...]}`, binary 16-bit 16 kHz audio; replies `{"confidences": {...}}` or `{"error": "..."}`. New: `GET /` and `GET /worklet.js` serve the page (only those two files). 127.0.0.1 only |
| Scorer | `cpp/src/model.cpp` | Now the product's math (below) |

## C++ follow-ups from step 3, done

1. Reads `none_score.onnx`; `none` is last in the softmax (rules 8, 9).
2. Every CMU pronunciation of an option is scored; the best one wins (as `train/words.py`).
3. Weights file is `weights.pt`, not `random.pt`. `train/export.py` and `cpp/tools/export_random.py` now write
   that name. The two existing model folders got a `weights.pt -> random.pt` link (nothing deleted).
4. Temperature: already folded into each folder's `scale.txt` and `none_score.onnx` by `train/export.py`
   (Conformer T = 1.385, scale 24.77; v1 T = 1.47, scale 23.70). C++ reads them from the folder, so `--models` swaps both.

The server, the clip program and the terminal `live` program all output `none` now.

## What was checked

| Check | Conformer (default) | v1 |
|---|---|---|
| `cpp/tools/check.py`, rule 16 part A (Python spectrogram), 11 clips | PASS, largest gap 1.6e-6 | PASS, 1.0e-6 |
| `check.py` rule 16 part B (C++ spectrogram) | PASS, 2.1e-6 | PASS, 1.8e-6 |
| `check.py` rules 5, 6, 9, 10, 11 | all ok | all ok |
| `web/play_clips.py`: same 11 clips through the WebSocket, bars vs check.py's Python | top matches 11/11, largest gap **2.2e-6** | 11/11, 1.3e-6 |
| Missing word over the WebSocket | clear error | clear error |
| Page and worklet served; other paths 404 | ok | |

`check.py` now scores Python the product's way (every pronunciation, `none` last), so rule 16 covers `none`.
It also gained a near-silent clip (`none` 99%+ on both models). It needs `rapidfuzz` (added to `cpp/tools`)
because it uses `train/words.py` directly instead of a copy.

Real-speed run through the WebSocket (Conformer; 1 s quiet, clip, 1 s quiet; top bar each 100 ms):

- "wife", options wifi/wife/billing/phone: none 100% ... then wife 88-91%.
- "four", one..five: none 97% ... then four 81-91%.
- "for", four/five: five 83% at first, then four and none near 50/50. (Model, not page: tricky case row 9.)
- "five", five/fine/nine/wifi: flips between five and none.

To check again (server running with the same models):

```sh
cd cpp/tools && uv run check.py ../../../audio-decider-data/step3c/models
uv run --with websockets ../../web/play_clips.py ../../../audio-decider-data/step3c/models
```

## Left / not checked

- **No one has spoken into the page.** I can't use a mic. The owner should try the table above.
  Only checked by `curl`, not opened in a browser; the JS has not run.
- The worklet's own resampler (used only if the browser refuses 16 kHz, e.g. Firefox) has no low-pass filter.
- Mic echo cancelling, noise cutting and auto loudness are turned off, to be close to the training clips. Untested which is better.
- An option literally called `none` clashes with the `none` bar (same JSON key). Spec does not say what to do.
- Rule 4 (WAV through live = clip result) is still open; play_clips.py places the clip like check.py does.
- Spectrogram is still `TemporaryLogMel` (open question #1).
- Not committed: `cpp/third_party/` (ONNX Runtime 148 MB, miniaudio.h), build folders, model folders.
