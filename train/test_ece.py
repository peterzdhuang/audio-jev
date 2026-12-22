"""Step 3c: 95% intervals for the calibration gap (ECE) on the saved one-time test scores.

Run:  uv run python test_ece.py     (after test_once.py; reads step3/test_logits.npz, scores nothing new)

ECE is re-computed on each bootstrap draw (speakers and words re-drawn, as in evaluate.bootstrap).
"All lists" pools a test set's lists (default, owner to confirm). Also draws the test calibration chart.
"""

import json

import numpy as np

from calibrate import BINS, chart, softmax
from evaluate import N_BOOT
from evaluate2 import load_raw
from test_once import STEP3
from train2 import ROOT

REPORTS = ROOT / "audio-decider" / "reports"


def weighted_ece(conf, right, weight):
    group = np.minimum((conf * BINS).astype(int), BINS - 1)
    total = weight.sum()
    ece = 0.0
    for b in range(BINS):
        w = weight * (group == b)
        if w.sum() > 0:
            ece += w.sum() / total * abs((w * conf).sum() / w.sum() - (w * right).sum() / w.sum())
    return ece


def ece_ci(logits, target, speakers, words, seed=0):
    p = softmax(logits)                                  # T is already folded into the model
    conf, right = p.max(1), (p.argmax(1) == target).astype(float)
    rng = np.random.default_rng(seed)
    _, s_idx = np.unique(speakers, return_inverse=True)
    _, w_idx = np.unique(words, return_inverse=True)
    ns, nw = s_idx.max() + 1, w_idx.max() + 1
    draws = []
    for _ in range(N_BOOT):
        weight = (rng.multinomial(ns, np.full(ns, 1 / ns))[s_idx]
                  * rng.multinomial(nw, np.full(nw, 1 / nw))[w_idx]).astype(float)
        draws.append(weighted_ece(conf, right, weight))
    return weighted_ece(conf, right, np.ones(len(conf))), np.percentile(draws, [2.5, 97.5])


def main():
    raw = load_raw(STEP3 / "test_logits.npz")
    sets = {name: [name] for name in raw}
    for prefix in ("test_a", "test_b", "test_c"):
        sets[f"{prefix}_all_lists"] = [n for n in raw if n.startswith(prefix + "_")]
    out = {}
    for name, parts in sets.items():
        lg, tg, spk, wd = (np.concatenate([raw[p][i] for p in parts]) for i in range(4))
        ece, (lo, hi) = ece_ci(lg, tg, spk, wd)
        out[name] = {"ece": round(ece, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(tg)}
        print(f"{name:24s} ECE {100 * ece:5.1f}  [{100 * lo:.1f}, {100 * hi:.1f}]  n={len(tg)}")
    (STEP3 / "test_ece.json").write_text(json.dumps(out, indent=1))
    chart(raw, 1.0, REPORTS / "step3_test_calibration.png", "Test (scored once): confidence vs share right")


if __name__ == "__main__":
    main()
