"""Conformer round: 95% intervals for the confidence gap (ECE) on the saved one-time fresh scores.

Run:  uv run python fresh_ece.py     (after fresh_once.py; scores nothing new)
"""

import json

import numpy as np

from evaluate2 import load_raw
from fresh import OUT
from test_ece import ece_ci


def main():
    out = {}
    for model in ["v1", "conformer"]:
        raw = load_raw(OUT / f"fresh_logits_{model}.npz")
        sets = {name: [name] for name in raw}
        for prefix in ("fresh_a", "fresh_b"):
            sets[f"{prefix}_all_lists"] = [n for n in raw if n.startswith(prefix + "_")]
        for name, parts in sets.items():
            lg, tg, spk, wd = (np.concatenate([raw[p][i] for p in parts]) for i in range(4))
            ece, (lo, hi) = ece_ci(lg, tg, spk, wd)
            out[f"{model}/{name}"] = {"ece": round(ece, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(tg)}
            print(f"{model:10s} {name:22s} ECE {100 * ece:5.1f}  [{100 * lo:.1f}, {100 * hi:.1f}]  n={len(tg)}")
    (OUT / "fresh_ece.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
