"""Step 3a: make the confidence true, using the TUNE clips only (spec, "How we score it").

Run:  uv run python calibrate.py      (after evaluate2.py wrote tune_logits.npz)

1. Temperature scaling: one number T divides every score before softmax.
   It never changes which option is on top. T is picked to make the tune
   confidences as honest as possible (lowest cross-entropy, i.e. negative log-likelihood),
   over all tune lists together (default, owner to confirm).
2. Expected calibration error (ECE), per the spec's 4 steps: put answers in 10 groups
   by top confidence (0-10%, ..., 90-100%), compare average confidence with how often
   it was right, average the gaps weighting bigger groups more. Before and after T.
3. A chart per list kind: confidence vs how often right, with how many answers per group.

Writes ../../audio-decider-data/step3/temperature.json and ../reports/step3_tune_calibration.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from evaluate2 import load_raw   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STEP2 = ROOT / "audio-decider-data" / "step2"
STEP3 = ROOT / "audio-decider-data" / "step3"
REPORTS = ROOT / "audio-decider" / "reports"
BINS = 10


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(logits, target, t):
    p = softmax(logits / t)
    return -np.log(p[np.arange(len(target)), target] + 1e-12).mean()


def fit_temperature(logits, target):
    """Try 2,000 values of T from 0.2 to 20 (evenly on a log scale); keep the best."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(20), 2000))
    losses = [nll(logits, target, t) for t in grid]
    return float(grid[int(np.argmin(losses))])


def calibration(logits, target, t):
    """-> (ECE, per group: [lo, hi, answers, mean confidence, share right])."""
    p = softmax(logits / t)
    conf, right = p.max(1), (p.argmax(1) == target)
    groups, ece = [], 0.0
    for b in range(BINS):
        lo, hi = b / BINS, (b + 1) / BINS
        inside = (conf >= lo) & ((conf < hi) if b < BINS - 1 else (conf <= hi))
        if inside.any():
            gap = abs(conf[inside].mean() - right[inside].mean())
            ece += inside.mean() * gap
            groups.append([lo, hi, int(inside.sum()), float(conf[inside].mean()), float(right[inside].mean())])
        else:
            groups.append([lo, hi, 0, None, None])
    return float(ece), groups


def chart(raw, t, path, title):
    names = list(raw)
    cols = 4
    rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        logits, target = raw[name][0], raw[name][1]
        for temp, color, label in [(1.0, "#c44", "before"), (t, "#36c", f"after (T={t:.2f})")]:
            ece, groups = calibration(logits, target, temp)
            xs = [g[3] for g in groups if g[2]]
            ys = [g[4] for g in groups if g[2]]
            ax.plot(xs, ys, "o-", color=color, label=f"{label}, ECE {100 * ece:.1f}")
        _, groups = calibration(logits, target, t)
        for g in groups:                                 # answers per group, after T
            if g[2]:
                ax.text(g[3], 0.02, str(g[2]), fontsize=6, ha="center", rotation=90, color="#36c")
        ax.plot([0, 1], [0, 1], ":", color="gray")
        ax.set(title=name, xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="share right")
        ax.legend(fontsize=7, loc="upper left")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    """uv run python calibrate.py [tune_logits.npz] [out dir] [chart.png]"""
    import sys
    logits_in = Path(sys.argv[1]) if len(sys.argv) > 1 else STEP2 / "tune_logits.npz"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else STEP3
    chart_out = Path(sys.argv[3]) if len(sys.argv) > 3 else REPORTS / "step3_tune_calibration.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(logits_in)
    logits = np.concatenate([v[0] for v in raw.values()])
    target = np.concatenate([v[1] for v in raw.values()])
    t = fit_temperature(logits, target)
    out = {"temperature": t, "fitted_on": {k: len(v[1]) for k, v in raw.items()}, "tune": {}}
    for name, (lg, tg, _, _) in raw.items():
        before, _ = calibration(lg, tg, 1.0)
        after, groups = calibration(lg, tg, t)
        out["tune"][name] = {"ece_before": round(before, 4), "ece_after": round(after, 4), "groups_after": groups}
        print(f"{name:28s} ECE before {100 * before:5.1f}  after {100 * after:5.1f}")
    print(f"temperature {t:.3f}")
    (out_dir / "temperature.json").write_text(json.dumps(out, indent=1))
    chart(raw, t, chart_out, "Tune: confidence vs share right")


if __name__ == "__main__":
    main()
