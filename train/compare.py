"""Conformer round: v1 vs the Conformer on the same lists, side by side.

Run:  uv run python compare.py <v1 logits.npz> <conformer logits.npz> <T v1> <T conformer> <out.json>
      (tune: evaluate2.py outputs and each model's own temperature; fresh: fresh_once.py outputs, T = 1
      because T is already folded in)

Per list: share right for each model with its 95% interval, the gap (Conformer - v1) with a PAIRED
95% interval (both models scored on the same re-drawn speakers and words), and the confidence gap (ECE)
after each model's own T. Both files must hold the same clips and the same lists.

Also "matched `none`": step 2b showed a model can buy `none` wins by losing word wins. So a fixed number
b is added to the Conformer's `none` score until its known/fresh_a random list scores what v1's does,
and every list is shown again. A real gain shows up there too.
"""

import json
import sys

import numpy as np

from calibrate import calibration
from evaluate import BOOT_SEED, N_BOOT
from evaluate2 import NONE, load_raw


def weights(speakers, words, rng):
    _, s_idx = np.unique(speakers, return_inverse=True)
    _, w_idx = np.unique(words, return_inverse=True)
    ns, nw = s_idx.max() + 1, w_idx.max() + 1
    return (rng.multinomial(ns, np.full(ns, 1 / ns))[s_idx]
            * rng.multinomial(nw, np.full(nw, 1 / nw))[w_idx]).astype(float)


def paired(right_a, right_b, speakers, words):
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(N_BOOT):
        w = weights(speakers, words, rng)
        draws.append([(w * right_a).sum() / w.sum(), (w * right_b).sum() / w.sum(),
                      (w * (right_b - right_a)).sum() / w.sum()])
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return [[round(lo[i], 4), round(hi[i], 4)] for i in range(3)]


def right_of(logits, target, none_shift=0.0):
    z = logits.copy()
    z[:, NONE] += none_shift
    return (z.argmax(1) == target).astype(float)


def main():
    a, b = load_raw(sys.argv[1]), load_raw(sys.argv[2])
    ta, tb = float(sys.argv[3]), float(sys.argv[4])
    assert a.keys() == b.keys()
    out = {"lists": {}, "matched_none": {}}
    for name in a:
        la, tg, spk, wd = a[name]
        lb = b[name][0]
        assert (tg == b[name][1]).all() and (spk == b[name][2]).all() and (wd == b[name][3]).all(), name
        ra, rb = right_of(la, tg), right_of(lb, tg)
        ci_a, ci_b, ci_gap = paired(ra, rb, spk, wd)
        out["lists"][name] = {
            "n": len(tg), "v1": round(ra.mean(), 4), "v1_ci95": ci_a,
            "conformer": round(rb.mean(), 4), "conformer_ci95": ci_b,
            "gap": round(rb.mean() - ra.mean(), 4), "gap_ci95": ci_gap,
            "ece_v1": round(calibration(la, tg, ta)[0], 4), "ece_conformer": round(calibration(lb, tg, tb)[0], 4)}
        r = out["lists"][name]
        print(f"{name:30s} v1 {r['v1']:.4f}  conf {r['conformer']:.4f}  gap {100 * r['gap']:+5.1f} "
              f"[{100 * ci_gap[0]:+.1f}, {100 * ci_gap[1]:+.1f}]  ECE {100 * r['ece_v1']:.1f} -> "
              f"{100 * r['ece_conformer']:.1f}")

    # Matched `none`: scores are compared before T (shifting `none` does not depend on T for argmax).
    anchor = "known_random" if "known_random" in a else "fresh_a_random"
    goal = right_of(a[anchor][0], a[anchor][1]).mean()
    grid = np.linspace(-6, 6, 241)
    got = [right_of(b[anchor][0], b[anchor][1], s).mean() for s in grid]
    shift = float(grid[int(np.argmin(np.abs(np.array(got) - goal)))])
    out["matched_none"] = {"anchor": anchor, "shift": shift}
    print(f"\nmatched none: shift {shift:+.2f} on the Conformer's none score, so {anchor} matches v1")
    for name in a:
        rb = right_of(b[name][0], b[name][1], shift).mean()
        out["matched_none"][name] = {"v1": out["lists"][name]["v1"], "conformer": round(rb, 4)}
        print(f"{name:30s} v1 {out['lists'][name]['v1']:.4f}  conformer(shifted) {rb:.4f}")
    with open(sys.argv[5], "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
