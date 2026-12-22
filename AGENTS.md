# AGENTS.md

## What this is

Audio Decider: someone says one word into the mic. Given a short list of
option words, it gives a confidence for each option plus `none`, live.
Python trains the model once; C++ runs it live and as a server.

## The spec

`SPEC.md` at the repo root is the source of truth. Do not edit it.
Expected answers come from the spec or from the owner, never from the code.

## Layout

| Path | What |
|---|---|
| `SPEC.md` | The spec |
| `splits/` | Saved speaker split and hidden-word lists. Fixed once; do not regenerate |
| `train/` | Python data prep, model, training (step 1-3) |
| `tests/spec/` | Tests from spec rules and tricky cases (DRAFTS, awaiting owner review) |
| `reports/` | Reports for the owner |

Which folders agents may edit is open (issue #5, question 1).

## Build order

Follow the spec's "Build order" table, one step at a time:
1. data split + first PyTorch model; 2. hidden words, `none`, sound-alikes;
3. true confidence; 4. C++ one clip in (ONNX Runtime); 5. live mic + bars;
6. C++ server; 7. CUDA spectrogram.

## Commands

- Training tests: `cd train && uv run python -I -m pytest test_split.py`
- Spec tests: not fixed yet. Build and test commands are open (issue #5, question 2).

## Test rules (from the owner)

- Few tests, only essential ones. Each test checks a spec rule or an owner answer,
  and names the rule number or tricky-case row it checks.
- Prefer end-to-end tests of the real thing over many small ones.
- A test written from your own code just repeats its bugs. Do not do that.
- Never delete, skip or weaken a test to make it pass.
  If a test looks wrong, stop and say why.
- Tests marked proposed check **(proposed)** spec rules; they stay unapproved
  until the owner agrees the rule.

## When stuck

If a task looks impossible or the spec is unclear, stop and say so.
Do not guess. Do not weaken a test.

## Do not

- Push to any remote. Ask the owner first.
- Decide the open questions in issue #5 (questions 1-4: folder layout,
  build/test commands, how tests are locked, where test audio lives),
  or the spec's own "Open questions" and "You decide". The owner decides.
- Add tools or dependencies the project does not need now.
