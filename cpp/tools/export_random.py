"""Export the two encoders with RANDOM weights, so the C++ program can be built
before the real model is trained. The real files drop in later with the same
names and shapes.

    uv run export_random.py [out_dir]       (default: ../models)

Writes:
  sound_encoder.onnx   spectrogram [N, 1, 80, 151] float -> sound vectors [N, 128]
  word_encoder.onnx    sound ids   [W, L] int64          -> word vectors  [W, 128]
  none_score.onnx      sound vectors [N, 128]            -> none score    [N, 1]
  scale.txt            the number cosines are multiplied by before softmax
  weights.pt           the PyTorch weights, so Python can score the same model
"""

import sys
from pathlib import Path

import torch

TRAIN = Path(__file__).resolve().parents[2] / "train"
if not (TRAIN / "model.py").exists():
    sys.exit(f"stop: {TRAIN / 'model.py'} not found; the model classes come from train/")
sys.path.insert(0, str(TRAIN))
from model import N_MELS, WINDOW_SAMPLES, Matcher  # noqa: E402

SEED = 0


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "models"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    m = Matcher().eval()
    torch.save(m.state_dict(), out / "weights.pt")

    spec = m.spec(torch.zeros(1, WINDOW_SAMPLES))          # [1, 1, 80, 151]
    assert spec.shape[2] == N_MELS
    torch.onnx.export(m.sound, (spec,), out / "sound_encoder.onnx",
                      input_names=["spectrogram"], output_names=["sound_vector"],
                      dynamic_axes={"spectrogram": {0: "n"}, "sound_vector": {0: "n"}},
                      dynamo=False)
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    torch.onnx.export(m.word, (ids,), out / "word_encoder.onnx",
                      input_names=["sound_ids"], output_names=["word_vector"],
                      dynamic_axes={"sound_ids": {0: "w", 1: "l"}, "word_vector": {0: "w"}},
                      dynamo=False)
    torch.onnx.export(m.none, (torch.zeros(2, 128),), out / "none_score.onnx",
                      input_names=["sound_vector"], output_names=["none_score"],
                      dynamic_axes={"sound_vector": {0: "n"}, "none_score": {0: "n"}},
                      dynamo=False)
    scale = m.log_scale.exp().clamp(max=100).item()
    (out / "scale.txt").write_text(f"{scale!r}\n")
    print(f"wrote {out}: sound_encoder.onnx, word_encoder.onnx, none_score.onnx, scale.txt ({scale}), weights.pt")


if __name__ == "__main__":
    main()
