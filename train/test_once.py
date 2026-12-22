"""Step 3b: score Test A, Test B, Test C (and held-out noise) ONCE (spec: "scored once").

Run:  uv run python test_once.py

Uses the step 2 model with the tune temperature folded in (export.folded_model), so the
confidences are the calibrated ones. Refuses to run a second time: the result file
../../audio-decider-data/step3/test_results.json is the one and only score.
"""

import json
from pathlib import Path

from calibrate import calibration
from evaluate2 import run_all, save_raw
from export import folded_model
from train2 import DEVICE

ROOT = Path(__file__).resolve().parents[2]
STEP3 = ROOT / "audio-decider-data" / "step3"


def main():
    out = STEP3 / "test_results.json"
    if out.exists():
        raise SystemExit(f"stop: the tests were already scored once, see {out}")
    model = folded_model().to(DEVICE)
    results, raw = run_all(model, stage="test")
    for name, (logits, target, _, _) in raw.items():
        ece, groups = calibration(logits, target, 1.0)     # T is already inside the model
        results[name]["ece"] = round(ece, 4)
        results[name]["groups"] = groups
    out.write_text(json.dumps(results, indent=1))
    save_raw(raw, STEP3 / "test_logits.npz")
    for name, r in results.items():
        print(f"{name:24s} right {r['right']:.4f} {r['ci95']}  ECE {100 * r['ece']:.1f}  n={r['n']}")


if __name__ == "__main__":
    main()
