"""Spec "Tricky cases" table, one test per row (row numbers count from 1).
DRAFT: awaiting owner review, not locked.

"Right result" is read as: that option has the highest confidence.
Recorded clips are named after what the person says; see conftest.py.
Row 7 ("wifi ... billing", with a pause) needs the live interface: see reports/setup.md.
"""

import pytest

from conftest import top

ROWS = [
    # (row, clip the person says, options, right result)
    (1, "wifi", ["wifi", "billing", "phone"], "wifi"),
    (2, "wifi", ["internet", "billing", "phone"], "none"),
    (3, "wife", ["wifi", "billing", "phone"], "none"),
    (4, "banana", ["wifi", "billing", "phone"], "none"),
    (5, "four", ["one", "two", "three", "four", "five"], "four"),
    (8, "tv_talk", ["wifi", "billing", "phone"], "none"),
    (9, "for", ["four", "five"], "four"),  # "They sound the same"
]


@pytest.mark.parametrize("row,said,options,right", ROWS, ids=[f"row{r[0]}" for r in ROWS])
def test_tricky_case(score, clip, row, said, options, right):
    assert top(score(clip(said), options)) == right


# Row 6: a cough, or nothing, with any options -> none.
OPTION_LISTS = [["wifi", "billing", "phone"], ["one", "two", "three", "four", "five"]]


@pytest.mark.parametrize("options", OPTION_LISTS)
@pytest.mark.parametrize("name", ["cough", "nothing"])
def test_tricky_case_row6_cough_or_nothing(score, clip, silence, name, options):
    audio = clip("cough") if name == "cough" else silence
    assert top(score(audio, options)) == "none"
