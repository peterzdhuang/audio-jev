# Audio Jev is live on Railway

**Link: https://web-production-fb7b09d4.up.railway.app**

Railway project `audio-jev`, service `web`, environment `production`, deployed 2026-12-22 (Edmonton time).
Dashboard: https://railway.com/project/1dffdc5f-ed21-427d-8c1a-49fdfa27f268

## What was checked (2026-12-22, from the Mac, over the internet)

| Check | Result |
|---|---|
| `GET /` | 200, 5410 bytes, 0.64 s |
| `GET /worklet.js` | 200, 1424 bytes, 0.62 s |
| `GET /stats` | 200, `max_streams` 8, `busy_rejected` 0 |
| `web/play_clips.py --url wss://web-production-fb7b09d4.up.railway.app/` | **PASS**: tops match check.py 11/11, largest gap **2.44e-6** (limit 0.01; local was 2.15e-6) |
| Same run, real speed (4 clips) | bars move as locally: `wife` 86-91%, `four` 82-91% after the word |
| Same run, missing word | clear error: `word missing from the sounds dictionary: qzxvbn` |
| Server time per update on Railway (`/stats`, 87 updates) | p50 **16.4 ms**, p95 24.3 ms, max 37.5 ms (Mac: ~11 ms) |
| Server start log | `listening on 0.0.0.0:8080 max_streams=8 threads=2 scorer=onnx` |

`/stats` shows `errors: 2`: those are the two missing-word tests, on purpose.

Railway's numbers (`railway metrics --service web`, last hour): memory **135 MB** (limit 1.00 GB),
CPU max **0.09 vCPU** during the test (limit 20 vCPU), 0% at rest. `railway usage`: $0.00 so far, no usage limit set.

Two things changed to get here (both committed):

- `deploy/Dockerfile`: the first Railway build failed. `-isystem /usr/include` breaks g++'s
  `#include_next <stdlib.h>`. Boost is now linked into `/opt/boost` and passed from there.
  The Mac build and the local default `127.0.0.1:8765` are unchanged.
- `web/play_clips.py`: new `--url` option (default stays `ws://127.0.0.1:<port>/`). The same-window wait went
  from 0.35 s to 1 s, because over the internet the full-window bars arrive ~0.5 s after the last chunk.
  The check itself (gap ≤ 0.01, same top) did not change.

Not checked: the page in a real browser with a real mic (nobody has opened it yet).
A HEAD request to `/` gets 404; browsers use GET, so this does not matter.

## Update after a code change

```sh
cd /Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider
deploy/stage.sh ~/audio-jev-deploy
cd ~/audio-jev-deploy && railway up --service web --ci
```

`stage.sh` wipes the folder but Railway's link is kept outside it, so `railway up` still finds the project.
If it asks, run `railway link` and pick `audio-jev`.
Change the user cap: `railway variable set MAX_STREAMS=4 --service web` (redeploys).

## Stop

```sh
cd ~/audio-jev-deploy
railway down --service web --yes          # site offline; project stays
railway delete --project audio-jev --yes  # deletes everything; permanent
```

Then cancel or downgrade Hobby in the Railway dashboard (account → billing). `railway down` alone still leaves the $5/month fee.

## Owner to do

1. Open the link on a phone or laptop, allow the mic, try the table in `reports/web.md`.
2. Check the plan in the Railway dashboard. The CLI does not show it. Railway did not ask for a card or plan change.
3. Set a usage limit if wanted: `railway usage limit` (none set now).
4. Anyone with the link can use it (no sign-in); `MAX_STREAMS=8` caps cost.
