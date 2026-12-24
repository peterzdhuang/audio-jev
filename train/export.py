"""Step 3c: save the trained model as ONNX files for the C++ program (spec, Training rule 6).

Run:  uv run python export.py [out_dir]   (default: ../../audio-decider-data/step3/models)

The temperature T from calibrate.py is folded INTO the model, so C++ needs no new number:
  - scale.txt = learned scale / T (C++ already multiplies cosines by scale.txt);
  - the `none` part's last layer is divided by T, so its score is divided by T too.
Then softmax over [options, none] gives the calibrated confidences directly.

Writes (same names and shapes as cpp/tools/export_random.py, plus none_score.onnx):
  sound_encoder.onnx   spectrogram [N, 1, 80, 151] -> sound vectors [N, 128]
  word_encoder.onnx    sound ids   [W, L] int64     -> word vectors  [W, 128]
  none_score.onnx      sound vectors [N, 128]       -> none score    [N, 1]
  scale.txt            one number
  With the list-aware `none` (model.ListNone), none_score.onnx also takes the options' cosines [N, K] and the best
  unlisted word's cosine [N], and the word bank it needs is written too:
  bank_sounds.txt      every pronunciation in the sounds dictionary, one per line
  bank.i8              its word vector, same order: one little-endian float (the row's scale), then 128 int8 numbers;
                       number x scale = the vector. A quarter of the size of floats, for a small deploy upload
  weights.pt           the folded PyTorch weights, for cpp/tools/check.py.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from model import N_MELS, WINDOW_SAMPLES, Bank, ListNone, Matcher
from words import load_prons

ROOT = Path(__file__).resolve().parents[2]
STEP2 = ROOT / "audio-decider-data" / "step2"
STEP3 = ROOT / "audio-decider-data" / "step3"


def folded_model(ckpt=STEP2 / "checkpoints" / "last.pt", temperature=STEP3 / "temperature.json") -> Matcher:
    m = Matcher.from_weights(torch.load(ckpt, map_location="cpu")["model"]).eval()
    t = json.loads(Path(temperature).read_text())["temperature"]
    with torch.no_grad():
        new_scale = m.scale().item() / t
        assert new_scale < 100, "scale is capped at 100; folding would change results"
        m.log_scale.fill_(math.log(new_scale))
        last = (m.none.net if isinstance(m.none, ListNone) else m.none)[-1]
        last.weight /= t
        last.bias /= t
    return m


@torch.no_grad()
def turn(m, vectors):
    """Turn the 128-number space so the word bank's biggest directions come first. A turn changes no cosine and no
    score; it only lets C++ rule out most bank words from their first numbers (cpp/src/model.cpp best_unlisted)."""
    q = torch.linalg.eigh((vectors.T @ vectors).double()).eigenvectors.flip(1).float()      # biggest first
    for layer in (m.sound.out, m.word.out):
        layer.weight.copy_(q.T @ layer.weight)
        layer.bias.copy_(q.T @ layer.bias)
    first = m.none.net[0].weight
    first[:, :len(q)] = first[:, :len(q)] @ q


def write_bank(vectors, path):
    """[N, 128] floats -> bank.i8 (see the top of this file). Each row's biggest number becomes 127."""
    v = np.asarray(vectors, dtype="<f4")
    rows = np.empty(len(v), dtype=[("scale", "<f4"), ("numbers", "i1", v.shape[1])])
    rows["scale"] = np.abs(v).max(1) / 127
    rows["numbers"] = np.rint(v / rows["scale"][:, None])
    rows.tofile(path)


def main():
    """uv run python export.py [out_dir] [checkpoint temperature.json]"""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else STEP3 / "models"
    out.mkdir(parents=True, exist_ok=True)
    m = folded_model(*sys.argv[2:4])
    if isinstance(m.none, ListNone):
        turn(m, Bank(m, [], load_prons()).vectors)
    torch.save(m.state_dict(), out / "weights.pt")
    spec = m.spec(torch.zeros(1, WINDOW_SAMPLES))
    assert spec.shape[2] == N_MELS
    torch.onnx.export(m.sound, (spec,), out / "sound_encoder.onnx",
                      input_names=["spectrogram"], output_names=["sound_vector"],
                      dynamic_axes={"spectrogram": {0: "n"}, "sound_vector": {0: "n"}}, dynamo=False)
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    torch.onnx.export(m.word, (ids,), out / "word_encoder.onnx",
                      input_names=["sound_ids"], output_names=["word_vector"],
                      dynamic_axes={"sound_ids": {0: "w", 1: "l"}, "word_vector": {0: "w"}}, dynamo=False)
    none_in, names = (torch.zeros(2, 128),), ["sound_vector"]
    if isinstance(m.none, ListNone):
        none_in, names = (*none_in, torch.zeros(2, 3), torch.zeros(2)), [*names, "option_cosines", "best_unlisted"]
        bank = Bank(m, [], load_prons())
        (out / "bank_sounds.txt").write_text("".join(" ".join(p) + "\n" for p in bank.prons))
        write_bank(bank.vectors, out / "bank.i8")
    axes = {n: {0: "n"} for n in [*names, "none_score"]}
    if len(names) > 1:
        axes["option_cosines"][1] = "k"
    torch.onnx.export(m.none, none_in, out / "none_score.onnx", input_names=names, output_names=["none_score"],
                      dynamic_axes=axes, dynamo=False)
    (out / "scale.txt").write_text(f"{m.scale().item()!r}\n")
    print(f"wrote {out}: scale {m.scale().item():.4f}")


if __name__ == "__main__":
    main()
