# Audio Decider: spec

"Audio Decider" is a working name. Draft 5, 2026-12-21. Nothing is built yet.

Lines marked **(proposed)** are suggestions. They become rules when you agree.

## Goals

Someone says **one word** into the mic. You give a short list of words. It shows how sure it is about each one, live.

1. A confidence for every option, plus `none`.
2. Live: the confidences update as the person talks.
3. Any word it was trained on (about 16,000) works as an option, with no new training. It uses speech sounds, not spelling. Words it never heard are a bonus: measured, not promised.
4. It tells apart words that sound alike, like "wifi" and "wife".
5. It works on words said alone, not just words cut from sentences.
6. The confidence is true: 90% means right about 90% of the time.
7. Fast, and many people at once.

It matches the **word that was said**, not what the person meant. "wifi" does not match `internet`.

## Example

Input: live sound of someone saying "wifi", and the options `wifi`, `billing`, `phone`.

Output (made-up numbers):

```json
{
  "wifi": 0.96, "billing": 0.01, "phone": 0.01, "none": 0.02
}
```

It only gives confidences. What to do with them is up to whoever uses it.

**What you see live (made-up numbers)**

```
quiet     wifi ░░░░░░░░░░  2%   billing ░░░░░░░░░░  1%   phone ░░░░░░░░░░  1%   none █████████░ 96%
"wi..."   wifi █████░░░░░ 50%   billing ░░░░░░░░░░  5%   phone █░░░░░░░░░ 15%   none ███░░░░░░░ 30%
"wifi"    wifi █████████░ 96%   billing ░░░░░░░░░░  1%   phone ░░░░░░░░░░  1%   none ░░░░░░░░░░  2%
```

## Rules

Each rule must have a test.

**Input**

1. Any word from the training vocabulary (about 16,000 words) can be an option, with no new training. Words outside it are measured on Test B, not promised.
2. It takes 2 to 20 options. Each option is one word. **(proposed)**
3. It listens to live sound from the mic. About 10 times a second, it updates the confidences for the last 1.5 seconds. **(proposed)**
4. It also takes WAV clips up to 2 seconds, for testing. A clip gives the same confidences as the same sound played live.
5. Capitals and dashes don't matter: `Wi-Fi` and `wifi` are the same option.
6. Bad input gets a clear error, never a guess: no sound data, a broken file, a clip too long, too few options, the same option twice, or a word missing from the sounds dictionary.

**Output**

7. It gives a confidence for **every** option, not only the top one.
8. `none` is always added. It means "I heard something else, or nothing".
9. All the confidences add up to 1. The options compete, so two words can't both get 90%.
10. Changing the order of the options never changes the result.
11. The same sound always gives the same output.
12. Silence and background noise give `none`.
13. The confidence is true: when it says 90%, it is right about 90% of the time. See "How we score it".

**Live**

14. A live view shows a bar for each option, moving as the person talks.
15. From the end of the word, the right option's bar is on top within 300 ms. **(proposed)**

**C++ version**

16. Its top option matches Python on every test clip. Confidences differ by at most 0.01. **(proposed)**
17. Handling many live streams together never changes a confidence by more than that.
18. When too many streams connect, it turns new ones away fast with a clear "busy" error. It never slows everyone down or crashes. **(proposed)**
19. It reports its own numbers: streams open, group size, time per update, and errors. **(proposed)**

## Tricky cases

| Person says | Options | Right result |
|---|---|---|
| "wifi" | wifi, billing, phone | wifi |
| "wifi" | internet, billing, phone | none |
| "wife" | wifi, billing, phone | none |
| "banana" | wifi, billing, phone | none |
| "four" | one, two, three, four, five | four |
| a cough, or nothing | any | none |
| "wifi ... billing", with a pause | wifi, billing, phone | wifi on top, then billing on top |
| TV talking in the back | wifi, billing, phone | none |
| "for" | four, five | four. They sound the same |

## Architecture

Two halves. Python trains the model once. C++ runs it live.

```
TRAINING (Python, once)
  word clips + their words -> PyTorch trains both encoders -> fix confidence -> sound_encoder.onnx
                                                                             -> word_encoder.onnx
LIVE (C++, every time)
  options -> sounds dictionary -> word encoder  -> option vectors (saved) --+
                                                                            +-> match -> confidences -> bars
  mic -> last 1.5 s -> spectrogram -> sound encoder -> sound vector -------+
```

### Parts

| Part | In | Out | Notes |
|---|---|---|---|
| Sounds dictionary | A typed word, like `phone` | Speech sounds, like `F OW N` | The free [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict), about 135,000 words, BSD-style licence. A lookup, not a model. Has wifi, spotify and obsidian |
| Word encoder | Speech sounds | 128 numbers | Small network, trained from zero |
| Spectrogram | 1.5 s of 16 kHz sound (24,000 numbers) | 80 pitch bands × about 150 moments | Plain math, no training |
| Sound encoder | Spectrogram | 128 numbers | Small CNN, about 1 million numbers, trained from zero. Try a Conformer (CNN plus attention) only if accuracy falls short |
| Match | Sound vector and option vectors | One score per option | How close each pair is |
| `none` score | Sound vector | One score | Its own small trained part, looking at the sound alone. Not a fake option. **Owner decision, 2026-12-23:** it may also see the options (how well they fit, and whether a word that is not listed fits better) |
| Confidences | All scores | Shares of 100% | Softened by one number, so they are true |

The 128 and 80 sizes are starting picks. Training may change them.

### Training

For each clip, build a practice list:

| In the list | Why |
|---|---|
| The right word | So it learns the match |
| Random words | So it learns what doesn't match |
| Words that sound alike | So it learns "wifi" is not "wife" |
| Sometimes, no right word | So it learns `none` |
| Sometimes, only noise or quiet | So it learns `none` for nothing said |

1. The model gives confidences for the list. The loss pushes the right one up.
2. The word moves around inside the 1.5 s, with noise added. This is for live use.
3. Mix in clips of words said alone, not just words cut from sentences.
4. Hidden words never go in. They are only for testing new words.
5. After training, pick the softening number on the tune clips.
6. Save both encoders as ONNX files.

### Live loop (one person)

1. **When the options are set:** C++ looks up each word in the dictionary and runs the word encoder (its own ONNX file). It saves the vectors. A word missing from the dictionary gives a clear error.
2. **All the time:** the mic fills a buffer that keeps the last 1.5 s. The mic and WAV files are read with [miniaudio](https://miniaud.io), one header file.
3. **10 times a second:** spectrogram, then sound encoder, then match. It redoes the full 1.5 s each time. Remembering earlier work is a later speed step, only if needed.
4. **Show:** a bar for each option, in the terminal. A small web page can come after the server works.

### Server (many people)

```
person 1 --+
person 2 --+-> C++ server -> group the updates that are due -> run the sound encoder once -> send each person their confidences
person 3 --+
```

| Job | How |
|---|---|
| Take in sound | Each person streams small chunks of sound over a WebSocket, and gets confidences back on it |
| Keep each person's sound | One 1.5 s buffer per person |
| Group | Open question, see below |
| Run | One sound encoder run for the whole group |
| Too busy | Over the limit, new people get a "busy" error right away |
| Numbers | People connected, group size, time per update, errors |

### CUDA

Only the spectrogram moves to the GPU. Everything else stays the same.

### Open questions

1. Who makes the spectrogram in C++: written by hand, put inside the ONNX file, or a library. It must match Python within rule 16.
2. How the server groups updates: fixed wait and size, or run whenever the model is free.
3. Other server details, decided after training.
4. Later, maybe: a tool that guesses the sounds of words missing from the dictionary.

## Data

| Data | Size | Know this |
|---|---|---|
| [Multilingual Spoken Words](https://huggingface.co/datasets/MLCommons/ml_spoken_words), English | About 6.6 million one-second clips, about 38,000 words, CC BY 4.0 | Main training data. 74 GB in full, so start with a part. Words were cut out of sentences by a machine, so some clips are messy |
| [Speech Commands](https://huggingface.co/datasets/google/speech_commands) v0.02 | 105,829 clips, 35 words, CC BY 4.0 | Words said alone, like real use. Has "yes", "no" and numbers |
| Our own clips | A few people | Real test. Ask each person first |

Clips in the big set (all parts): wifi 149, internet 1,304, phone 1,845, billing 26. It lists none for "no", so that comes from Speech Commands.

**How we split the big set (proposed)**

The same people appear in its ready-made train and test parts, so we make our own split by speaker.

| Part | People | Words |
|---|---|---|
| Train | Group 1 | Known words |
| Tune | Group 2 | Known words, plus 250 hidden words |
| Test A | Group 3 | Known words |
| Test B | Group 3 | **500 other hidden words, plus wifi and billing** |

- No person is in two groups. Hidden words never appear in training.
- Fix the split once and save it. Never train or tune on Test A or B.
- Test C is the Speech Commands test set: words said alone.
- To test `none`, leave the right word out of the list.
- Test two kinds of lists: random words, and words that sound alike.

## How we score it

Use lists of 10 options, where guessing gets 10%. Report each test set on its own, with a 95% confidence interval. Compute the interval by re-drawing people and words, since clips from one person are alike.

| Number | Meaning | Goal (proposed) |
|---|---|---|
| Right on top | The right option has the highest confidence | 95% on A, 85% on B |
| Confidence is true | Average gap between the confidence it gives and how often it is right | Under 3 points on A, 5 on B |
| Right on `none` | Says `none` when the word isn't listed | 90% |
| Time per update | Middle and slowest 5% | Under 20 ms on the Mac |
| Time to show | End of word until the right bar is on top | Under 300 ms |
| False alarms | A listed word goes over 90% when nobody said it | Under 1 per 10 minutes of talk and TV |
| Live streams at once | Before the slowest 5% of updates pass 50 ms | Measure first, then set a goal |

**How we check that confidence is true**

1. Put the answers in 10 groups by top confidence: 0 to 10%, 10 to 20%, and so on.
2. In each group, compare the average confidence with how often it was right.
3. Average the gaps, counting bigger groups more. This is called expected calibration error.
4. Draw it as a chart, and show how many answers are in each group.

Example (made up): 1,000 answers at about 90%, and 900 were right. The gap is 0.

If the model is too sure, fix it on the **tune** clips with one number that softens every confidence (temperature scaling). It never changes which option is on top.

Check lists that include the right word and lists that don't. Check sound-alike lists on their own too, since that is where it may be too sure.

These goals are guesses until the first real run. Change them **before** looking at Test A, B or C, not after.

## Build order

| Step | Build | Done when |
|---|---|---|
| 1 | Data split, and a first model in PyTorch on a small part of the data | Over 80% right on known tune words |
| 2 | Hidden words, `none`, and words that sound alike | Over 60% right on hidden tune words |
| 3 | True confidence | Set on tune clips, then scored once on A, B and C |
| 4 | C++ program: one clip in, confidences out (ONNX Runtime) | Rule 16 passes |
| 5 | Live: mic in, bars moving | Rules 14 and 15 pass on your own voice |
| 6 | C++ server for many live streams, with a limit and live numbers | Rules 17 to 19 pass, with a speed chart |
| 7 | CUDA spectrogram, on a rented GPU | Same output as the CPU version, with before and after times |

Steps 1 to 6 can run on the Mac. Rent a GPU if training is too slow. If time runs out, stop after any step and you still have something to show.

## Not in version 1

- Sentences, or options with more than one word
- Guessing what someone meant
- Phone calls
- Other languages
- Races against other models

## You decide

1. Are the goals right for you?
2. Should "internet" also count as `wifi`? For now, no. You'd add both words to the list.
