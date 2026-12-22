# Step 6 skeleton: C++ server for many live streams (issue #11)

Status: **skeleton, FAKE scorer.** Nothing committed or pushed. Files only under `server/`.
Open questions #2 and #3 are **not** decided here.

## Files

| File | What |
|---|---|
| `server/server.cpp` | WebSocket server, 127.0.0.1 only. Limit, "busy", `/stats` |
| `server/scorer.h` | The one scorer interface. Takes a **list** of jobs |
| `server/fake_scorer.h` | **FAKE scorer.** Not a model; its numbers mean nothing |
| `server/load_client.cpp` | Test client: N streams from one WAV, prints timings |
| `server/json_impl.cpp` | Compiles Boost.JSON in, so nothing needs linking |
| `server/Makefile`, `server/.gitignore` | Build; ignores `server/build/` |

## Build and run

```sh
brew install boost          # one time (see "Install note")
cd server && make           # -> build/server, build/load_client
build/server --max-streams 100            # --port 8765, --threads <cores> are optional
build/load_client --wav clip.wav --streams 10 --seconds 10
curl http://127.0.0.1:8765/stats
```

- `--max-streams` has **no default** on purpose. The spec says "measure first" (#11 question 1).
- The WAV for the client must be 16 kHz, mono, 16-bit PCM.
- Many streams need more open files: `ulimit -n 20000` in both shells.

**Install note.** `brew install boost` failed inside my sandbox (brew's own sandbox cannot nest:
`sandbox_apply: Operation not permitted`). I built against the same brew bottle, unpacked into scratch:
`make BOOST_INCLUDE=<unpacked>/include`. On your Mac, plain `brew install boost` then `make` should work.
Installs Boost 1.92 from Homebrew (about 60 MB download).

## Messages (pick, owner to confirm: part of #3)

| Way | Message |
|---|---|
| Client -> server, text | `{"options": ["wifi", "billing", "phone"]}`. Sending again replaces the list |
| Client -> server, binary | 16 kHz mono sound, 16-bit signed little-endian samples, any chunk size |
| Server -> client, about 10/s | `{"confidences": {"wifi": 0.9, "billing": 0.03, "phone": 0.02, "none": 0.05}}` |
| Server -> client, bad input | `{"error": "same option twice: Wi-Fi"}` (rule 6). Stream stays open |
| Server -> client, over limit | `{"error": "busy"}`, then close code 1013 "try again later" (rule 18) |
| `GET /stats` (same port) | Live numbers, below (rule 19) |

Updates start when the options arrive. Until 1.5 s of sound has come in, the rest of the window is zeros.
If the server falls behind, it skips missed updates instead of piling them up.

`/stats` fields: `streams_open`, `max_streams`, `group_size` (always 1 today), `updates_per_s` (last 1 s),
`update_ms_last_10s` and `score_ms_last_10s` (count, p50, p95, max), `errors`, `busy_rejected`.
`update_ms` = from when the update was due until its result is ready (includes waiting for a thread).
`score_ms` = the scorer call alone.

## Library choice: Boost.Beast (pick, owner to confirm: part of #3)

| Option | Why not / why |
|---|---|
| **Boost.Beast** (picked) | Well known, kept up to date, in Homebrew. Async on Asio, so one process holds thousands of streams on a few threads. Does WebSocket **and** HTTP on one port (`/stats`). Has a client too (test client). Boost.JSON comes with it. Header-only here |
| uWebSockets | Very fast, but not in Homebrew; needs vendoring uSockets |
| IXWebSocket | Simple, but one thread per connection; not in Homebrew |
| websocketpp | In Homebrew, but last release 2020 (0.8.2) |
| libwebsockets | C, not C++; more code to write |

Cost: Boost is a big install. Only headers are used.

## Waiting on others

| Waits on | What changes then |
|---|---|
| **#2 grouping** | Today every stream is scored alone (group of one). `Scorer::score()` already takes a list, so a grouping method only needs to collect due streams and call it once. `group_size` in `/stats` then becomes real |
| **#3 server details** | Message format, close code, library, port 8765, thread count, whether bad options close the stream, what counts as an "error" |
| **#11 questions** | The limit number (1), how fast "busy" must be (2), rule 11 vs 17 (3), "streams open" = "people connected"? (4). I used "streams open" |
| **Real scorer (cpp/, step 4)** | Swap `FakeScorer` in `server.cpp` `main()` for it. It must implement `scorer.h`. `score()` is called from several threads at once, so it must be thread-safe (or the server adds a lock). It should own option checks (rules 2, 5, 6); the fake only does light ones |
| **Rule 17 test** | Needs the real scorer and grouping. Not built |
| **Speed chart** | Needs the real scorer. Not built |

## Quick timing run (FAKE scorer)

**The scorer is made up and almost free (~0.02 ms). These numbers measure only the server's own
overhead, not the real system.** Apple M6, 12 cores, server and client on the same Mac,
`--threads 12`, 1 s tone WAV looped, 10 s per run.

| Streams | Served | Updates/s per stream (p50) | Gap between updates p95 / max (ms) | Server `update_ms` p50 / p95 / max | Connect p95 (ms) |
|---|---|---|---|---|---|
| 10 | 10 | 9.9 | 100.5 / 101.8 | 0.23 / 0.67 / 1.8 | 2.5 |
| 100 | 100 | 9.9 | 101.7 / 103.7 | 0.23 / 1.35 / 2.8 | 3.5 |
| 500 | 500 | 9.9 | 100.2 / 101.4 | 0.07 / 0.43 / 1.2 | 20.6 |
| 1000 | 1000 | 9.9 | 100.7 / 103.3 | 0.22 / 1.06 / 3.1 | 22.6 |
| 2000 | 2000 | 9.9 | 100.1 / 105.4 | 0.06 / 0.40 / 1.3 | 93.3 |
| 4000 | 4000 | 9.8 | 100.8 / 129.7 | 0.05 / 0.30 / 1.3 | 198.0 |

**Busy check (rule 18 shape, not the real test):** limit 4000, 4000 streams open, then 200 more.
All 200 got `busy` in p50 5.4 ms, max 7.1 ms. The 4000 kept 9.8 updates/s, gap p95 100.6 ms.
Server `busy_rejected: 200`, `errors: 0`, no crash.

Also checked by hand: no `--max-streams` -> usage, exit 2. `["wifi","Wi-Fi"]` -> `{"error":"same option twice: Wi-Fi"}`.
Unknown HTTP path -> 404. `streams_open` goes back to 0 after each run (a leak here was found and fixed).

## Not done / not checked

- No unit tests: the spec rules this covers (17-19) need the real scorer, and 18/19 are **(proposed)**.
  The load client is the end-to-end check for now.
- Not checked: clients that stop reading (the server keeps only the newest unsent result, so memory stays small),
  very large binary frames (capped at 1 MB), and running on Linux.
- Risk: `/stats` keeps the last 10 s of updates in memory (about 400k entries at 4000 streams). Fine now;
  revisit if the limit gets much bigger.
