# Web page polish

## What changed (`web/index.html` only; `worklet.js`, server and messages unchanged)

| Part | Before | Now |
|---|---|---|
| Options | text box + "Use these options" button | word chips (type + Enter, space or comma; × or Backspace removes), 3 one-click example sets. Changes apply while listening (sent 0.6 s after the last change; server allows 2 a second) |
| Mic | small Start/Stop | one big "Start mic" / "Stop" button, state dot (off / listening / error), live mic level bar |
| Bars | all blue | top row bold and green, others pale; `none` grey, shown as "none of these"; percentages right-aligned; empty rows shown before start |
| Help | paragraph | "Say one word. It matches the sound, not the meaning." + a 3-line "Try" list |
| Errors | one red line | under the options: missing word (that chip turns red), fewer than 2 words. Under the mic: mic blocked, server full (`busy`), connection lost |
| Footer | none | "Code on GitHub" -> https://github.com/peterzdhuang/audio-jev (repo is private for now) |
| Phone | not set | viewport tag; button full width; fits 375 px (no sideways scroll) |

Look: system fonts, one green accent, no shadows, gradients, emoji or framework. 2.5 s bar hold kept as is.

## Checks (local server, Conformer models)

| Check | Result |
|---|---|
| `GET /` | 200 |
| Headless Chrome, fake mic playing real clips (silence, "four", silence, "wife"), options one..five | `four` on top at 89%, "Last word: four"; no JS errors |
| Type `qzxvbn` while listening | that chip red, error under options; removing it clears the error, still listening |
| Stop | "Mic off", button back to "Start mic" |
| Phone width 375 px | fits, scrollWidth 375 |
| `web/play_clips.py` | **PASS** |

Not checked: the `busy` and mic-blocked messages (no second server or blocked-mic test); Safari/Firefox; a real person speaking.

## Video

Not made here. The owner will record it (macOS: Cmd+Shift+5, pick the browser window, record, say a few words).

## Deploy

Not redeployed by me: auto mode blocked `deploy/stage.sh` + `railway up`. To do it:

```sh
cd /Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider
deploy/stage.sh ~/audio-jev-deploy
cd ~/audio-jev-deploy && railway up --service web --ci
```
