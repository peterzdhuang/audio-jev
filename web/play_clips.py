"""Play real clips through the server's WebSocket, the same path the web page uses, and compare the
bars with check.py's Python confidences.

    cd cpp/tools && uv run --with websockets ../../web/play_clips.py [models_dir] [--port 8765]
    ... play_clips.py --url wss://HOST/     (a deployed server instead of 127.0.0.1)

The server must already run with the same models (server/build/server --max-streams 4 --models DIR).

1. Same window: each clip goes in the middle of 1.5 s (as check.py does) and is sent as 100 ms chunks.
   Once the whole window is in, every update scores exactly that window, so the bars must equal
   check.py's confidences (rule 16 limit 0.01).
2. Real speed: 1 s of quiet, the clip, 1 s of quiet, sent in real time. Prints the top bar each
   update, to show the bars moving (what the page shows).
3. A word missing from the dictionary gives the server's clear error (spec rule 6).
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpp" / "tools"))
import check  # noqa: E402

CHUNK = 1600  # 100 ms at 16 kHz


async def latest(ws, seconds):
    """The last message that arrives within `seconds`."""
    last, end = None, time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        try:
            last = json.loads(await asyncio.wait_for(ws.recv(), left))
        except asyncio.TimeoutError:
            break
    return last


def as_int16(window_float):
    return np.round(window_float.numpy() * 32768).astype("<i2")


async def same_window(url, audio, options):
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"options": options}))
        w = as_int16(check.window(audio))
        for i in range(0, len(w), CHUNK):
            await ws.send(w[i:i + CHUNK].tobytes())
        msg = await latest(ws, 1.0)  # several updates after the last chunk; over the internet the full window lands ~0.5 s later
        return msg["confidences"]


async def real_speed(url, audio, options):
    quiet = np.zeros(16000, dtype="<i2")
    stream = np.concatenate([quiet, audio.astype("<i2"), quiet])
    tops = []
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"options": options}))
        start = time.monotonic()
        for n, i in enumerate(range(0, len(stream), CHUNK)):
            await ws.send(stream[i:i + CHUNK].tobytes())
            msg = await latest(ws, max(0.0, start + (n + 1) * 0.1 - time.monotonic()))
            if msg and "confidences" in msg:
                c = msg["confidences"]
                top = max(c, key=c.get)
                tops.append(f"{top} {100 * c[top]:.0f}%")
    return tops


async def missing_word(url):
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"options": ["wifi", "qzxvbn"]}))
        return json.loads(await asyncio.wait_for(ws.recv(), 2))


async def main():
    args = sys.argv[1:]
    port = args[args.index("--port") + 1] if "--port" in args else "8765"
    url = args[args.index("--url") + 1] if "--url" in args else f"ws://127.0.0.1:{port}/"
    args = [a for a in args if a not in ("--port", port, "--url", url)]
    models = Path(args[0]) if args else check.ROOT / "audio-decider-data" / "step3c" / "models"
    m, prons = check.load_model(models), check.load_prons()
    bank = check.DictionaryBank(m, prons) if isinstance(m.none, check.ListNone) else None
    worst, failures = 0.0, []

    print(f"models: {models}\n\n1. Same window: server bars vs check.py's Python confidences")
    print(f"{'clip':<15} {'top Python':<14} {'top server':<14} {'largest diff':>12}")
    clips = check.clip_lists()
    for word, audio, options in clips:
        py = dict(zip(options + ["none"], check.python_confidences(m, prons, audio, options, bank)))
        srv = await same_window(url, audio, options)
        diff = max(abs(srv[k] - py[k]) for k in py)
        worst = max(worst, diff)
        top_py, top_srv = max(py, key=py.get), max(srv, key=srv.get)
        print(f"{word:<15} {top_py:<14} {top_srv:<14} {diff:>12.2e}")
        if top_py != top_srv or diff > check.TOLERANCE or set(srv) != set(py):
            failures.append(word)
    print(f"largest difference: {worst:.2e} (limit {check.TOLERANCE})")

    print("\n2. Real speed: top bar at each update (1 s quiet, clip, 1 s quiet)")
    for word, audio, options in clips[:4]:
        print(f"  {word:<9} {options}\n    " + " | ".join(await real_speed(url, audio, options)))

    err = await missing_word(url)
    print(f"\n3. Missing word: {err}")
    if "qzxvbn" not in err.get("error", ""):
        failures.append("missing-word error")

    print("\n" + ("PASS" if not failures else f"FAIL: {failures}"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
