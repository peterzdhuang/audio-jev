"""Speed chart: run load_client at rising stream counts against a running server,
then draw streams vs time per update (p50, p95) and updates/s per stream.

    build/server --max-streams 5000 &          (ulimit -n 20000 first)
    uv run --with matplotlib speed_chart.py --wav clip.wav [--seconds 10] [--out speed.png]

Stops after the first count where updates fall under 9.5/s per stream or p95 passes 100 ms.
(9.5, not 10: with 100 ms ticks the client measures about 9.8 even for one stream.)
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = [1, 10, 25, 50, 75, 100, 110, 120, 130, 150, 200, 300, 400, 600, 800, 1000]


def run(n, wav, seconds):
    out = subprocess.run([HERE / "build" / "load_client", "--wav", wav, "--streams", str(n),
                          "--seconds", str(seconds), "--options", "wifi,billing,phone,internet,five,four"],
                         capture_output=True, text=True).stdout
    served = int(re.search(r"served (\d+)", out).group(1))
    rate = float(re.search(r"updates/s per stream p50 ([\d.]+)", out).group(1))
    stats = json.loads(out.split("server /stats (0.5 s before end): ")[1])
    upd, score = stats["update_ms_last_10s"], stats["score_ms_last_10s"]
    return {"streams": n, "served": served, "rate_p50": rate,
            "server_rate": stats["updates_per_s"] / max(1, stats["streams_open"]),
            "update_p50": upd["p50"], "update_p95": upd["p95"],
            "score_p50": score["p50"], "score_p95": score["p95"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "build" / "speed.png"))
    a = ap.parse_args()

    rows = []
    print("streams served  updates/s/stream(client p50, server)  update ms p50/p95  score ms p50/p95")
    for n in COUNTS:
        r = run(n, a.wav, a.seconds)
        rows.append(r)
        print(f"{n:>7} {r['served']:>6}  {r['rate_p50']:>6.1f} {r['server_rate']:>6.2f}"
              f"  {r['update_p50']:>8.2f} {r['update_p95']:>8.2f}  {r['score_p50']:>7.2f} {r['score_p95']:>7.2f}",
              flush=True)
        if min(r["rate_p50"], r["server_rate"]) < 9.5 or r["update_p95"] > 100:
            break
    Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = [r["streams"] for r in rows]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    top.plot(s, [r["update_p50"] for r in rows], "o-", color="#2a6fdb", label="p50")
    top.plot(s, [r["update_p95"] for r in rows], "o-", color="#d9822b", label="p95")
    top.axhline(20, color="#888", ls="--", lw=1)
    top.text(s[0], 21, "20 ms goal (one stream)", color="#666", fontsize=9)
    top.set_ylabel("time per update (ms)\ndue -> result ready")
    top.legend(frameon=False)
    bot.plot(s, [r["server_rate"] for r in rows], "o-", color="#2a6fdb")
    bot.axhline(10, color="#888", ls="--", lw=1)
    bot.set_ylabel("updates/s per stream")
    bot.set_xlabel("live streams at once")
    bot.set_ylim(0, 11)
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    fig.suptitle("Server speed, random-weights model, no grouping (this Mac)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
