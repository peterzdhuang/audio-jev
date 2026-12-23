"""Whisper round (owner, 2026-12-23): the starting point for fine-tuning the Whisper-tiny encoder as our sound encoder.

Run:  uv run python whisper.py <checkpoint for the word encoder and `none`> <out.pt>      (then train2.py --whisper out.pt)

Weights: huggingface.co/openai/whisper-tiny.en, model.safetensors, Apache 2.0 (sha256 checked). Only the encoder is used.
Two layers are new, and get a head start by least squares on training clips instead of starting random:
  adapt  our spectrogram -> Whisper's own, per moment
  out    Whisper's average over time -> our word vector of the right word
"""

import hashlib
import json
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

import sets2
import train2
from model import N_MELS, Matcher, WhisperSoundEncoder, phones_to_ids
from train import to_float
from words import load_prons

WEIGHTS = train2.ROOT / "audio-decider-data" / "whisper" / "whisper-tiny.en-model.safetensors"
SHA256 = "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad"
N_CLIPS = 20_000


def encoder_weights():
    """The encoder's tensors from the safetensors file: a length, a JSON table, then raw numbers."""
    data = WEIGHTS.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256, "whisper weights are not the published file"
    n = struct.unpack("<Q", data[:8])[0]
    out, prefix = {}, "model.encoder."
    for name, t in json.loads(data[8:8 + n]).items():
        if name.startswith(prefix):
            assert t["dtype"] == "F32"
            a, b = t["data_offsets"]
            x = np.frombuffer(data[8 + n + a:8 + n + b], dtype="<f4").reshape(t["shape"])
            out[name.removeprefix(prefix)] = torch.from_numpy(x.copy())
    out["embed_positions"] = out.pop("embed_positions.weight")[:WhisperSoundEncoder.MOMENTS]
    return out


class WhisperMel(torch.nn.Module):
    """Whisper's own spectrogram: Slaney mel bands, log10, at most 8 below the loudest, then (x + 4) / 4."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=N_MELS,
                                                        norm="slaney", mel_scale="slaney")

    def forward(self, wav):
        x = self.mel(wav).clamp(min=1e-10).log10()
        return (x.maximum(x.amax((1, 2), keepdim=True) - 8) + 4) / 4                   # [B, 80, 151]


def least_squares(layer, x, y):
    """Set a linear layer to the best fit from rows x to rows y (tiny ridge, for safety)."""
    x = torch.cat([x, torch.ones(len(x), 1)], 1).double()
    w = torch.linalg.solve(x.T @ x + 1e-4 * len(x) * torch.eye(x.shape[1]), x.T @ y.double()).float()
    layer.weight.copy_(w[:-1].T)
    layer.bias.copy_(w[-1])


@torch.no_grad()
def main():
    start, out = sys.argv[1:3]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = train2.DEVICE
    old = torch.load(start, map_location="cpu")["model"]
    m = Matcher("whisper")
    enc = {"sound." + k: v for k, v in encoder_weights().items()}
    kept = {k: v for k, v in old.items() if not k.startswith("sound.")}
    missing, unexpected = m.load_state_dict({**enc, **kept}, strict=False)
    assert not unexpected and {k.rsplit(".", 1)[0] for k in missing} == {"sound.adapt", "sound.out"}, (missing, unexpected)
    m.to(dev).eval()

    audio, rows, words, _ = sets2.load("train")
    noise = torch.from_numpy(np.load(sets2.OUT / "noise_train.npy")).float().to(dev) / 32768
    pick = np.sort(rng.choice(len(rows), N_CLIPS, replace=False))
    wav = torch.cat([train2.place(to_float(torch.from_numpy(audio[rows[pick[i:i + 500]]]).to(dev)), noise)
                     for i in range(0, N_CLIPS, 500)])
    theirs = WhisperMel().to(dev)
    ours, target = m.spec(wav[:2000]).squeeze(1), theirs(wav[:2000])
    x, y = (t.transpose(1, 2).reshape(-1, N_MELS).cpu() for t in (ours, target))
    least_squares(m.sound.adapt, x, y)
    left = (m.sound.adapt(ours.transpose(1, 2)).transpose(1, 2) - target).pow(2).mean() / target.var()
    print(f"adapt: {100 * left.item():.1f}% of Whisper's spectrogram not explained")

    pooled = []
    m.sound.layer_norm.register_forward_hook(lambda _, __, h: pooled.append(h.mean(1).cpu()))
    for i in range(0, N_CLIPS, 500):
        m.sound(m.spec(wav[i:i + 500]))
    prons = load_prons()
    vecs = m.word(phones_to_ids([prons[words[k]][0] for k in pick]).to(dev)).cpu()
    pooled = torch.cat(pooled)
    held = N_CLIPS // 10
    least_squares(m.sound.out, pooled[held:], vecs[held:])
    s = F.normalize(m.sound.out(pooled[:held].to(dev)), dim=-1).cpu()
    others = vecs[torch.randint(0, N_CLIPS, (held, 9))]
    right = ((s * vecs[:held]).sum(1, keepdim=True) > torch.einsum("bd,bkd->bk", s, others)).all(1).float().mean()
    print(f"out: before fine-tuning, right word beats 9 random words on {100 * right:.1f}% of {held} left-out clips")
    torch.save({"model": m.state_dict()}, out)


if __name__ == "__main__":
    main()
