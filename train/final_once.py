"""Accuracy round: score the FINAL test set (final.py) ONCE, for the best new model and the current Conformer.

Run:  uv run python final_once.py <new checkpoint> <new temperature.json>      (only on the owner's go)

Like fresh_once.py: each model has its own tune temperature folded in, the lists and seeds are the usual ones
(evaluate2.run_all), the hashes are checked first, and a second run is refused.
"""

import json
import sys

from calibrate import calibration
from evaluate2 import run_all, save_raw
from export import folded_model
from final import OUT, check_frozen
from train2 import DEVICE, ROOT

STEP3C = ROOT / "audio-decider-data" / "step3c"


def main():
    models = {"conformer": (STEP3C / "checkpoints" / "last.pt", STEP3C / "temperature.json"),
              "new": (sys.argv[1], sys.argv[2])}
    out = OUT / "final_results.json"
    if out.exists():
        raise SystemExit(f"stop: the final test set was already scored once, see {out}")
    check_frozen()
    folded = {name: folded_model(*m).to(DEVICE) for name, m in models.items()}   # a bad path fails before the claim
    out.write_text("{}")                     # claim the one run before scoring, so a crash cannot rerun it
    results = {}
    for name, model in folded.items():
        res, raw = run_all(model, stage="final")
        for k, (logits, target, _, _) in raw.items():
            res[k]["ece"] = round(calibration(logits, target, 1.0)[0], 4)
            print(f"{name:10s} {k:22s} right {res[k]['right']:.4f} {res[k]['ci95']}  ECE {100 * res[k]['ece']:.1f}")
        results[name] = res
        save_raw(raw, OUT / f"final_logits_{name}.npz")
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
