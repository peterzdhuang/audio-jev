"""A word's vector must not depend on the other words in its batch.

Spec rules 10 (order of options never changes the result) and 11 (same sound,
same output), and rule 16 (C++ matches Python): the C++ side encodes options in
batches padded to the longest word, so padding must change nothing.

Run:  uv run python -m pytest test_model.py
"""

import torch

from model import WordEncoder, phones_to_ids


def test_word_vector_same_alone_and_padded_in_a_batch():
    torch.manual_seed(0)
    enc = WordEncoder().eval()
    wife = ["W", "AY", "F"]
    internet = ["IH", "N", "T", "ER", "N", "EH", "T"]     # longer, so "wife" gets padded
    with torch.no_grad():
        alone = enc(phones_to_ids([wife]))[0]
        batched = enc(phones_to_ids([internet, wife]))[1]
    assert torch.allclose(alone, batched, atol=1e-6), f"cosine {float(alone @ batched)}"
