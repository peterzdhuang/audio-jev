# Step 5 (issue #10): live mic in, terminal bars moving

Status: the live loop runs end to end with a **FAKE scorer**. Rules 14 and 15 are
not passed yet: they need the real model (cpp/, step 4).

## Files (all under `live/`)

| File | Job |
|---|---|
| `live/main.cpp` | mic or WAV -> 1.5 s rolling buffer -> scorer every 100 ms -> bars |
| `live/scorer.h` | `Scorer` interface, plus `FakeScorer` (loudness only, clearly marked) |
| `live/CMakeLists.txt` | build |
| `live/third_party/miniaudio.h` | miniaudio 0.11.26, one header, from github.com/mackron/miniaudio |

## Build and run

```sh
brew install cmake            # or: uvx cmake ... (see note)
cd live
cmake -S . -B build
cmake --build build
./build/live wifi billing phone                          # mic, Ctrl-C to stop
./build/live --seconds 30 wifi billing phone             # mic, stops and prints timing
./build/live --wav clip.wav wifi billing phone           # a WAV clip (<= 2 s) played at real speed
```

Note: `brew install cmake` failed inside the agent's sandbox (brew could not start
its own sandbox). The build was checked with `uvx cmake` (cmake 4.5.1). It should work
with brew cmake in a normal terminal.

## The scorer interface

```cpp
struct Scorer {
    // samples: the last 1.5 s, mono 16 kHz, 24,000 floats.
    // returns options.size() + 1 confidences adding to 1; the last is `none`.
    virtual std::vector<float> score(const std::vector<float>& samples,
                                     const std::vector<std::string>& options) = 0;
};
```

`FakeScorer` knows no words. Quiet gives `none`. Loud gives the options; which one
follows the zero-crossing rate, only so bars differ. The status line says `[FAKE scorer]`.

## What works

| Thing | Result |
|---|---|
| Mic capture, 16 kHz mono (miniaudio converts from the mic's rate) | works; terminal has mic permission (sound came in) |
| 1.5 s rolling buffer (24,000 samples), full window each update | works |
| About 10 updates a second | works, see timing |
| A bar for each option plus `none`, redrawn in place, `>` marks the top | works; bars move with sound |
| WAV clip through the same buffer at real speed, then 1.5 s silence | works |
| Clip over 2 s, empty clip, unreadable file | clear error, exit 1 |
| Fewer than 2 or more than 20 options, same option twice | clear error, exit 2 |
| `Wi-Fi` and `wifi` treated as the same (rule 5) | works |
| Mic gives only zeros for 1.5 s | prints a warning to check mic permission |

## Timing (Apple M6, Release build, fake scorer)

| Run | Updates | Per update: median / p95 / max | Gap between updates: median / p95 / max |
|---|---|---|---|
| Mic, 30 s, 6 options | 301 in 30.01 s | 0.082 / 0.177 / 1.092 ms | 100.00 / 103.90 / 104.70 ms |
| Mic, 5 s, 3 options | 51 in 5.00 s | 0.020 / 0.091 / 0.103 ms | 100.00 / 104.76 / 105.02 ms |
| WAV "wifi" (macOS `say`), 3 options | 26 in 2.50 s | 0.015 / 0.033 / 0.039 ms | 100.00 / 103.03 / 104.14 ms |

Updates hold 10 a second. The loop sleeps to fixed 100 ms ticks, so a late tick
does not push the next ones back. "Per update" is copy buffer + score + draw. With
the fake scorer this is tiny; the spec goal (under 20 ms median and p95) must be
measured again with the real scorer.

## Left for wiring the real scorer

1. In `cpp/`, make a class that implements `Scorer` (spectrogram -> sound encoder -> match).
2. Set up the options once, before the loop: dictionary lookup and word encoder,
   with the clear error for a missing word (rules 6). The `score()` call should then
   only do the sound side.
3. Replace the one `std::make_unique<FakeScorer>()` line in `main.cpp`, and link
   `cpp/` and ONNX Runtime in `live/CMakeLists.txt`.
4. Measure time per update again against "under 20 ms" (median and p95).
5. Rule 4: check the WAV-through-live result equals the clip path from #9. Open
   question first: which of the ~10 live results must equal the clip result?

## Left for rules 14 and 15

- **Rule 14:** needs the real scorer, then a run with your own voice.
- **Rule 15 (proposed):** needs a way to mark "end of the word" in live sound. The spec
  does not say how (issue question 1). One way: play a WAV of a word through `--wav`,
  where the end of the word is known, and log when the right bar first goes on top.
  This would need a time-stamped log line per update; not built yet.
- **Rule 12:** the fake scorer fails it (room noise put `billing` on top for a moment).
  Expected; the real model must handle it.
- The "wifi ... billing" tricky case: needs the real scorer.

## Not done / not checked

- No unit tests: the only logic here is plumbing and a fake; checked by the runs above.
- Not committed, as asked.
- Audio callback uses a short mutex lock (marked `shortcut:` in the code); no glitches seen.
