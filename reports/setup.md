# Setup report: issue #5 (AGENTS.md + draft spec tests)

Status: **DRAFT tests, awaiting owner review. Not locked.** Nothing committed or pushed.

## Files made

| File | What |
|---|---|
| `AGENTS.md` | Short guide for agents: what, spec, layout, build order, test rules, stop-and-say, don't push, don't decide #5 questions 1-4 |
| `tests/spec/conftest.py` | Loads `score()` and the C++ wrapper; makes silence/noise WAVs; finds recorded clips |
| `tests/spec/test_rules.py` | Spec "Rules" tests for `score(audio, options)` |
| `tests/spec/test_tricky_cases.py` | Spec "Tricky cases" table, one test per row |
| `tests/spec/test_cpp.py` | Rule 16 (C++ vs Python) |
| `reports/setup.md` | This file |

Run: `uvx pytest tests/spec` (pytest is not a declared dependency yet; issue #5 question 2).
Today all 28 fail: `score()` does not exist. With a throwaway fake `score()`, 15 passed and
the 13 failures were all "recorded clip missing" — so the test code itself runs.

## Interface the tests assume (please confirm)

- `score(audio, options) -> dict[str, float]`, keys = options + `none`.
- `audio` is a WAV file path (rule 4 says WAV clips are for testing).
- Bad input raises an exception with a non-empty message (rule 6 says "clear error"; no type is named).
- Location set by env `AUDIO_DECIDER_SCORE=module:func` (placeholder `audio_decider:score`);
  C++ by `AUDIO_DECIDER_CPP_SCORE` (placeholder `audio_decider_cpp:score`), a wrapper around the binary.
- Recorded clips in `AUDIO_DECIDER_CLIPS` (default `tests/spec/clips/<name>.wav`; issue #5 question 4).
  Needed: `wifi`, `wife`, `banana`, `four`, `for`, `cough`, `tv_talk`. A missing clip fails, never skips.

## Test -> rule

| Test | Rule / row | Proposed? |
|---|---|---|
| `test_rule_01_any_vocab_word_is_an_option` | Rule 1 | no |
| `test_rule_02_proposed_two_to_twenty_options` | Rule 2 | **yes** |
| `test_rule_04_wav_up_to_two_seconds` | Rule 4, rule 6 (clip too long) | no |
| `test_rule_05_capitals_and_dashes` | Rule 5, rule 6 (same option twice) | no |
| `test_rule_06_bad_input_is_a_clear_error` (6 cases) | Rule 6 | no |
| `test_rules_07_08_09_every_option_plus_none_summing_to_one` | Rules 7, 8, 9 | no |
| `test_rule_10_order_does_not_matter` | Rule 10 | no |
| `test_rule_11_same_sound_same_output` | Rule 11 | no |
| `test_rule_12_silence_and_noise_give_none` | Rule 12 | no |
| `test_rule_16_proposed_cpp_matches_python` | Rule 16 | **yes** |
| `test_tricky_case[row1..5, row8, row9]` | Tricky rows 1-5, 8, 9 | no |
| `test_tricky_case_row6_cough_or_nothing` | Tricky row 6 | no |

## Rules not turned into a test, and why

| Rule | Why not |
|---|---|
| 3 (proposed) live, 10/s, last 1.5 s | Needs a live/streaming interface. None is named yet (`live/` is in progress). |
| 4, second half: clip = same sound live | Same: needs the live interface. |
| 13 confidence is true | Measured on Test A/B/C by the "How we score it" report, not a pass/fail test on fixed clips. Goals are proposed and must be set before looking at A/B/C. |
| 14 live bars | A visual terminal view; needs the live program. Spec says it passes "on your own voice" (step 5). |
| 15 (proposed) 300 ms | Needs live timing; step 5, own voice. |
| 17 many streams | Needs the server and a way to feed many streams. |
| 18 (proposed) busy error | Needs the server and a load tool. |
| 19 (proposed) own numbers | Needs the server; names of the numbers are not fixed. |
| Tricky row 7 "wifi ... billing" | Needs live: "wifi on top, then billing on top" is over time. |

## Choices I made that the owner should check

1. "Right result" in the tricky table = that option has the highest confidence.
2. Number tolerances, not in the spec: sum to 1 within 1e-5; rules 5 and 10 equal within 1e-6.
   Rule 11 is exact equality.
3. Rule 12 "background noise" = seeded white noise. Real noise clips would be stronger.
4. Rule 1 uses 50 random words (seed 1) from `splits/known_words.tsv`, in lists of 10.
5. Rule 6 "missing from the dictionary" uses the made-up string `qzxqvbnk`.
6. Tricky row 6 "any" options = two lists (wifi/billing/phone and one..five).

## Spec questions found

- Rule 1 says about 16,000 training words; `splits/summary.txt` has 33,092 known words.
- Rule 2 says 2 to 20 options, but rule 6 lists only "too few" as an error. Are 21 options an error?
  Is a two-word option (`wi fi`) an error? Not tested until answered.
- Issue #5 says "only edit src/"; `AGENTS.md` leaves that open (question 1).

Not checked: the tests against a real model (none exists). Risk: the assumed interface may not match what `train/` and `cpp/` build.
