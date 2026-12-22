"""Spec "C++ version" rules. DRAFT: awaiting owner review, not locked.
Only rule 16 is here; rules 17-19 need the server (see reports/setup.md).
"""

import pytest

from conftest import CLIPS, top

OPTIONS = ["wifi", "billing", "phone"]


# Rule 16 (proposed): C++ top option matches Python on every test clip;
# confidences differ by at most 0.01.
def test_rule_16_proposed_cpp_matches_python(score, cpp_score, silence, noise):
    clips = [silence, noise, *sorted(CLIPS.glob("*.wav"))]
    for audio in clips:
        py, cpp = score(audio, OPTIONS), cpp_score(audio, OPTIONS)
        assert cpp.keys() == py.keys(), audio
        assert top(cpp) == top(py), audio
        for key in py:
            assert cpp[key] == pytest.approx(py[key], abs=0.01), (audio, key)
