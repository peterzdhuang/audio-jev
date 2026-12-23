"""The model: spectrogram, sound encoder, word encoder, match.

Picture (spec, "Architecture"):

    1.5 s sound -> spectrogram -> SoundEncoder -> 128 numbers (length 1) --+
                                                                          +-> cosine x scale -> softmax
    word -> speech sounds -> WordEncoder ------> 128 numbers (length 1) --+

Both encoders end with a vector of length 1 ("normalized"), so the dot
product of a sound vector and a word vector is their cosine similarity:
1 = same direction (a match), 0 = unrelated.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 24000      # 1.5 s
N_MELS = 80                 # pitch bands
WIN = 400                   # 25 ms
HOP = 160                   # 10 ms
EMBED = 128                 # size of the sound and word vectors

# The 39 speech sounds of the CMU dictionary (stress digits removed).
PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG "
          "OW OY P R S SH T TH UH UW V W Y Z ZH").split()
PAD = 0                                         # index 0 means "no sound here"
PHONE_ID = {p: i + 1 for i, p in enumerate(PHONES)}


class Spectrogram(nn.Module):
    """Sound -> log-mel spectrogram. Plain math, nothing is learned.

    In:  [batch, 24000] floats in -1..1
    Out: [batch, 1, 80, 151]   (1 channel, 80 bands, 151 moments 10 ms apart)
    """

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=WIN, win_length=WIN, hop_length=HOP, n_mels=N_MELS)

    def forward(self, wav):
        x = torch.log(self.mel(wav) + 1e-6)         # loudness on a log scale, like ears
        # Make each clip mean 0, spread 1, so a loud and a quiet speaker look alike.
        x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-5)
        return x.unsqueeze(1)


def conv_block(c_in, c_out, stride):
    """3x3 convolution -> batch norm -> ReLU. stride 2 halves height and width."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SoundEncoder(nn.Module):
    """Spectrogram -> 128 numbers of length 1. A small image-style CNN, about 1.2 M numbers.

    Each stage halves the picture (80x151 -> 40x76 -> 20x38 -> 10x19 -> 5x10) and
    looks for bigger patterns: bits of sounds first, then whole syllables.
    """

    def __init__(self):
        super().__init__()
        chans = [1, 32, 64, 128, 256]
        layers = []
        for c_in, c_out in zip(chans[:-1], chans[1:]):
            layers += [conv_block(c_in, c_out, stride=2), conv_block(c_out, c_out, stride=1)]
        self.cnn = nn.Sequential(*layers)
        self.out = nn.Linear(chans[-1], EMBED)

    def forward(self, spec):
        x = self.cnn(spec)                  # [batch, 256, 5, 10]
        x = x.mean(dim=(2, 3))              # average over bands and time -> [batch, 256]
        return F.normalize(self.out(x), dim=-1)


class ConformerBlock(nn.Module):
    """One Conformer block (Gulati et al. 2020): half feed-forward, self-attention,
    convolution, half feed-forward, each added back to its input."""

    def __init__(self, d, heads, ff_mult, kernel, dropout):
        super().__init__()

        def ff():
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * ff_mult), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(d * ff_mult, d), nn.Dropout(dropout))
        self.ff1, self.ff2 = ff(), ff()
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv_norm = nn.LayerNorm(d)
        self.conv = nn.Sequential(
            nn.Conv1d(d, 2 * d, 1), nn.GLU(dim=1),
            nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d), nn.BatchNorm1d(d), nn.SiLU(),
            nn.Conv1d(d, d, 1), nn.Dropout(dropout))
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x):                               # [B, T, d]
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        x = x + self.attn_drop(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.conv(self.conv_norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class ConformerSoundEncoder(nn.Module):
    """Spectrogram -> 128 numbers of length 1, like SoundEncoder, but a small Conformer
    (CNN plus attention; spec, Parts: "try a Conformer only if accuracy falls short").

    Two stride-2 convolutions shrink the picture 4x (80x151 -> 20x38); each of the 38
    moments (40 ms apart) becomes one vector of D numbers, plus a fixed position code.
    Conformer blocks let every moment look at every other one (attention) and at its
    neighbours (convolution). Then average over time, as SoundEncoder does.
    """

    D, HEADS, FF_MULT, KERNEL, BLOCKS, SUB_CH, DROPOUT = 144, 4, 4, 15, 4, 64, 0.1

    def __init__(self):
        super().__init__()
        c = self.SUB_CH
        self.sub = nn.Sequential(nn.Conv2d(1, c, 3, stride=2, padding=1), nn.SiLU(),
                                 nn.Conv2d(c, c, 3, stride=2, padding=1), nn.SiLU())
        self.proj = nn.Linear(c * (N_MELS // 4), self.D)
        t = torch.arange(64).unsqueeze(1)               # up to 64 moments (2.5 s)
        f = torch.exp(torch.arange(0, self.D, 2) * (-math.log(10000.0) / self.D))
        pe = torch.zeros(64, self.D)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(t * f), torch.cos(t * f)
        self.register_buffer("pos", pe, persistent=False)
        self.blocks = nn.Sequential(*[ConformerBlock(self.D, self.HEADS, self.FF_MULT, self.KERNEL, self.DROPOUT)
                                      for _ in range(self.BLOCKS)])
        self.out = nn.Linear(self.D, EMBED)

    def forward(self, spec):
        x = self.sub(spec)                              # [B, 64, 20, 38]
        x = x.flatten(1, 2).transpose(1, 2)             # [B, 38, 64*20]
        x = self.proj(x) + self.pos[: x.shape[1]]       # [B, 38, D]
        x = self.blocks(x).mean(dim=1)                  # average over time
        return F.normalize(self.out(x), dim=-1)


class WhisperLayer(nn.Module):
    """One Whisper encoder layer: self-attention, then feed-forward, each added back to its input.
    Names follow the published weights, so they load without renaming."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.self_attn = nn.ModuleDict({k: nn.Linear(d, d, bias=k != "k_proj")
                                        for k in ["k_proj", "v_proj", "q_proj", "out_proj"]})
        self.self_attn_layer_norm, self.final_layer_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):                               # [B, T, d]
        h, (b, t, d) = self.self_attn_layer_norm(x), x.shape
        q, k, v = (self.self_attn[n](h).view(b, t, self.heads, d // self.heads).transpose(1, 2)
                   for n in ["q_proj", "k_proj", "v_proj"])
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.self_attn["out_proj"](h)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class WhisperSoundEncoder(nn.Module):
    """Spectrogram -> 128 numbers of length 1, like SoundEncoder: the encoder of openai/whisper-tiny.en
    (Apache 2.0), fine-tuned by train2.py --whisper. It hears 1.5 s (76 moments), not Whisper's 30 s.

    Whisper was trained on a slightly different spectrogram. `adapt` maps ours to its own, moment by moment
    (first fitted by whisper.py, then fine-tuned), so the C++ spectrogram does not change."""

    D, HEADS, LAYERS, MOMENTS = 384, 6, 4, 76

    def __init__(self):
        super().__init__()
        d = self.D
        self.adapt = nn.Linear(N_MELS, N_MELS)
        self.conv1 = nn.Conv1d(N_MELS, d, 3, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.embed_positions = nn.Parameter(torch.zeros(self.MOMENTS, d))
        self.layers = nn.ModuleList([WhisperLayer(d, self.HEADS) for _ in range(self.LAYERS)])
        self.layer_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, EMBED)

    def forward(self, spec):
        x = self.adapt(spec.squeeze(1).transpose(1, 2)).transpose(1, 2)     # [B, 80, 151]
        x = F.gelu(self.conv2(F.gelu(self.conv1(x)))).transpose(1, 2)       # [B, 76, D]
        x = x + self.embed_positions
        for layer in self.layers:
            x = layer(x)
        return F.normalize(self.out(self.layer_norm(x).mean(dim=1)), dim=-1)


class WordEncoder(nn.Module):
    """Speech sounds (as numbers) -> 128 numbers of length 1.

    Each sound gets a learned vector of 64 numbers; a 2-layer GRU (a small
    network that reads a sequence in order) reads them both ways, and we
    average its outputs over the real sounds.
    In: [words, max_len] sound ids, 0 = padding. Padding must only be at the END
    of a row (phones_to_ids does that).

    Why not nn.GRU(bidirectional=True)? Its backward half starts reading at the
    last column, so a short word in a batch first reads the padding, and its
    vector then depends on the longest word in the batch. Here the backward half
    reads each word reversed within its OWN length, so the padding always comes
    after the real sounds and cannot change them. A GRU only looks backward in
    time, so outputs at real sounds never see the padding that follows.
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(PHONES) + 1, 64, padding_idx=PAD)
        # Two layers; each has a forward GRU and a backward GRU of 128 numbers.
        self.fwd = nn.ModuleList([nn.GRU(64, 128, batch_first=True), nn.GRU(256, 128, batch_first=True)])
        self.bwd = nn.ModuleList([nn.GRU(64, 128, batch_first=True), nn.GRU(256, 128, batch_first=True)])
        self.out = nn.Linear(256, EMBED)

    @staticmethod
    def reverse_index(ids):
        """Positions that reverse each row within its real length and leave pads in place.
        A row of length 3 padded to 5 gives [2, 1, 0, 3, 4]."""
        length = (ids != PAD).sum(1, keepdim=True)                       # [W, 1]
        t = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)   # [1, L]
        return torch.where(t < length, length - 1 - t, t)                # [W, L]

    def forward(self, ids):
        mask = (ids != PAD).unsqueeze(-1).float()       # 1 where there is a sound
        rev = self.reverse_index(ids).unsqueeze(-1)     # [W, L, 1]
        x = self.embed(ids)                             # [W, L, 64]
        for fwd, bwd in zip(self.fwd, self.bwd):
            f, _ = fwd(x)                                               # left to right
            b, _ = bwd(x.gather(1, rev.expand(-1, -1, x.shape[2])))     # right to left
            b = b.gather(1, rev.expand(-1, -1, b.shape[2]))             # back in order
            x = torch.cat([f, b], dim=2) * mask                         # [W, L, 256]
        h = x.sum(1) / mask.sum(1)                      # average over real sounds
        return F.normalize(self.out(h), dim=-1)


class ListNone(nn.Module):
    """The `none` score, seeing the option list too (accuracy round; trained by fit_none.py).
    In: sound vectors [B, 128], option cosines [B, K], best cosine of an unlisted word [B] (Bank). Out: [B, 1].
    Besides the sound it uses three numbers: the best option, its margin over the second best, and how much
    better the best unlisted word fits. The order of the options never matters (rule 10)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMBED + 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, sound_vecs, cosines, bank_best):
        top2 = cosines.topk(2, dim=1).values
        top, second = top2[:, :1], top2[:, 1:]
        # The factors bring every input to about the same size.
        return self.net(torch.cat([sound_vecs * math.sqrt(EMBED), 5 * top, 5 * (top - second),
                                   5 * (bank_best[:, None] - top)], 1))


class Bank:
    """Word vectors of every pronunciation in the sounds dictionary, to ask: does a word that is NOT listed
    fit the sound better than the listed ones? `words` are the words option indices point to."""

    @torch.no_grad()
    def __init__(self, model, words, all_prons):
        self.prons = prons = sorted({p for ps in all_prons.values() for p in ps})
        index = {p: i for i, p in enumerate(prons)}
        dev = next(model.parameters()).device
        ids = phones_to_ids(prons)
        self.vectors = torch.cat([model.word(ids[i:i + 4096].to(dev)) for i in range(0, len(ids), 4096)])
        own = [[index[p] for p in all_prons[w]] for w in words]
        k = max(map(len, own), default=0)
        self.own = torch.tensor([o + [len(prons)] * (k - len(o)) for o in own], dtype=torch.long, device=dev)   # pad = a dummy column

    def best_unlisted(self, sound_vecs, options):
        """[B, 128], option word indices [B, K] -> [B] best cosine over pronunciations no option has."""
        c = F.pad(sound_vecs @ self.vectors.T, (0, 1), value=-1.0)
        return c.scatter(1, self.own[options].flatten(1), -1.0).amax(1)


class Matcher(nn.Module):
    """The whole model. scores = cosine(sound, word) x scale; softmax gives confidences."""

    def __init__(self, arch: str = "cnn"):
        super().__init__()
        self.spec = Spectrogram()
        self.sound = {"cnn": SoundEncoder, "conformer": ConformerSoundEncoder, "whisper": WhisperSoundEncoder}[arch]()
        self.word = WordEncoder()
        # Cosines are in -1..1; softmax needs a wider range, so we learn a multiplier.
        # We store its log so it stays positive. Starts at 10.
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        # The `none` score (spec, Parts): its own small part, looking at the sound alone.
        # It joins the option scores in the same softmax, so all confidences add up to 1.
        self.none = nn.Sequential(nn.Linear(EMBED, 64), nn.ReLU(), nn.Linear(64, 1))

    def scale(self):
        return self.log_scale.exp().clamp(max=100)

    def scores(self, wav, word_ids):
        """wav [B, 24000], word_ids [W, L] -> scores [B, W], one per pronunciation row.
        No `none` here (kept as is for cpp/tools/check.py)."""
        s = self.sound(self.spec(wav))
        w = self.word(word_ids)
        return s @ w.T * self.scale()

    @classmethod
    def from_weights(cls, weights):
        """The right shape of model for saved weights: which sound encoder, old `none` part or ListNone."""
        m = cls("whisper" if "sound.adapt.weight" in weights else
                "conformer" if any(k.startswith("sound.blocks.") for k in weights) else "cnn")
        if "none.net.0.weight" in weights:
            m.none = ListNone()
        m.load_state_dict(weights)
        return m

    def option_scores(self, sound_vecs, word_scores, options, bank_best=None):
        """The full output before softmax: option scores, then `none` last.
        sound_vecs [B, 128], word_scores [B, V] cosine per word (best pronunciation),
        options [B, K] word indices, bank_best [B] from Bank.best_unlisted (only ListNone uses it) -> [B, K + 1]."""
        cosines = word_scores.gather(1, options)
        none = self.none(sound_vecs, cosines, bank_best) if isinstance(self.none, ListNone) else self.none(sound_vecs)
        return torch.cat([cosines * self.scale(), none], 1)


def phones_to_ids(sounds: list[list[str]]) -> torch.Tensor:
    """[['F','OW','N'], ...] -> padded tensor of ids, one row per word."""
    longest = max(len(s) for s in sounds)
    out = torch.full((len(sounds), longest), PAD, dtype=torch.long)
    for i, s in enumerate(sounds):
        out[i, : len(s)] = torch.tensor([PHONE_ID[p] for p in s])
    return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
