"""Step 3c: save the trained model as ONNX files for the C++ program (spec, Training rule 6).

Run:  uv run python export.py [out_dir]   (default: ../../audio-decider-data/step3/models)

The temperature T from calibrate.py is folded INTO the model, so C++ needs no new number:
  - scale.txt = learned scale / T (C++ already multiplies cosines by scale.txt);
  - the `none` part's last layer is divided by T, so its score is divided by T too.
Then softmax over [options, none] gives the calibrated confidences directly.

Writes (same names and shapes as cpp/tools/export_random.py, plus none_score.onnx):
  sound_encoder.onnx   spectrogram [N, 1, 80, 151] -> sound vectors [N, 128]
  word_encoder.onnx    sound ids   [W, L] int64     -> word vectors  [W, 128]
  none_score.onnx      sound vectors [N, 128]       -> none score    [N, 1]   (new: C++ does not read it yet)
  scale.txt            one number
  random.pt            the folded PyTorch weights. The name is what cpp/tools/check.py reads;
                       these are the TRAINED weights, not random ones.
"""

import json
import math
import sys
from pathlib import Path

import torch

from model import N_MELS, WINDOW_SAMPLES, Matcher

ROOT = Path(__file__).resolve().parents[2]
STEP2 = ROOT / "audio-decider-data" / "step2"
STEP3 = ROOT / "audio-decider-data" / "step3"


def folded_model(ckpt=STEP2 / "checkpoints" / "last.pt", temperature=STEP3 / "temperature.json") -> Matcher:
    saved = torch.load(ckpt, map_location="cpu")
    m = Matcher(saved.get("arch", "cnn")).eval()
    m.load_state_dict(saved["model"])
    t = json.loads(Path(temperature).read_text())["temperature"]
    with torch.no_grad():
        new_scale = m.scale().item() / t
        assert new_scale < 100, "scale is capped at 100; folding would change results"
        m.log_scale.fill_(math.log(new_scale))
        m.none[-1].weight /= t
        m.none[-1].bias /= t
    return m


def main():
    """uv run python export.py [out_dir] [checkpoint temperature.json]"""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else STEP3 / "models"
    out.mkdir(parents=True, exist_ok=True)
    m = folded_model(*sys.argv[2:4])
    torch.save(m.state_dict(), out / "random.pt")
    spec = m.spec(torch.zeros(1, WINDOW_SAMPLES))
    assert spec.shape[2] == N_MELS
    torch.onnx.export(m.sound, (spec,), out / "sound_encoder.onnx",
                      input_names=["spectrogram"], output_names=["sound_vector"],
                      dynamic_axes={"spectrogram": {0: "n"}, "sound_vector": {0: "n"}}, dynamo=False)
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    torch.onnx.export(m.word, (ids,), out / "word_encoder.onnx",
                      input_names=["sound_ids"], output_names=["word_vector"],
                      dynamic_axes={"sound_ids": {0: "w", 1: "l"}, "word_vector": {0: "w"}}, dynamo=False)
    torch.onnx.export(m.none, (torch.zeros(2, 128),), out / "none_score.onnx",
                      input_names=["sound_vector"], output_names=["none_score"],
                      dynamic_axes={"sound_vector": {0: "n"}, "none_score": {0: "n"}}, dynamo=False)
    (out / "scale.txt").write_text(f"{m.scale().item()!r}\n")
    print(f"wrote {out}: scale {m.scale().item():.4f}")


if __name__ == "__main__":
    main()
