"""Conformer round: score the FRESH test set (fresh.py) ONCE, for v1 and the Conformer side by side.

Run:  uv run python fresh_once.py      (only if the Conformer beat v1 on tune)

Each model uses its own tune temperature, folded in (export.folded_model). Lists, seeds and scoring are
those of Test A/B (evaluate2.run_all). Refuses to run a second time: the result file is the one score.
Checks first that the fresh files still have the hashes saved when they were frozen.
"""

import json
from pathlib import Path

from calibrate import calibration
from evaluate2 import run_all, save_raw
from export import STEP2, STEP3, folded_model
from fresh import OUT, check_frozen
from train2 import DEVICE, ROOT

STEP3C = ROOT / "audio-decider-data" / "step3c"
MODELS = {
    "v1": (STEP2 / "checkpoints" / "last.pt", STEP3 / "temperature.json"),
    "conformer": (STEP3C / "checkpoints" / "last.pt", STEP3C / "temperature.json"),
}


def main():
    out = OUT / "fresh_results.json"
    if out.exists():
        raise SystemExit(f"stop: the fresh test set was already scored once, see {out}")
    check_frozen()
    out.write_text("{}")                     # claim the one run before scoring, so a crash cannot rerun it
    results = {}
    for name, (ckpt, temp) in MODELS.items():
        res, raw = run_all(folded_model(ckpt, temp).to(DEVICE), stage="fresh")
        for k, (logits, target, _, _) in raw.items():
            res[k]["ece"] = round(calibration(logits, target, 1.0)[0], 4)
        results[name] = res
        save_raw(raw, OUT / f"fresh_logits_{name}.npz")
        for k, r in res.items():
            print(f"{name:10s} {k:22s} right {r['right']:.4f} {r['ci95']}  ECE {100 * r['ece']:.1f}  n={r['n']}")
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
