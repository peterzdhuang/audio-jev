# Hosting: Audio Decider as an always-on HTTPS website

Prices read 2026-12-22 from the vendors' own pages (vendor claims, not tested on an account).
Nothing was signed up for, deployed, pushed or paid.

## Pick: Railway, Hobby plan

| Why | Fact (source) |
|---|---|
| Always on | Hobby and up "run always-on"; only Free sleeps after 5-10 min ([pricing](https://railway.com/pricing)) |
| WebSocket friendly | "Websocket connections are exempt from these duration and inactivity limits, and can stay open indefinitely" ([limits](https://docs.railway.com/networking/public-networking/specs-and-limits)) |
| HTTPS included | "Railway provides automatic SSL certificates", free `*.up.railway.app` domain ([public networking](https://docs.railway.com/reference/public-networking), [domain](https://docs.railway.com/cli/domain)) |
| Cheap for light use | $5/month, includes $5 of usage; billed on what you use: $20/vCPU/month, $10/GB RAM/month ([plans](https://docs.railway.com/pricing/plans)) |
| Simple | Builds our Dockerfile from a folder with `railway up` ([cli](https://docs.railway.com/guides/cli), [dockerfiles](https://docs.railway.com/guides/dockerfiles)) |

Our load: one person = one stream = about 11 ms CPU per 100 ms update = about 0.11 vCPU while they talk.
Railway charges only that, so a quiet site costs little.

Runner-up: a **Hetzner CX23 VPS + Caddy** (2 vCPU, 4 GB, EUR 5.99/month) if many people use it at once.
More CPU per dollar, but the owner then runs a server, a domain name and updates.

## Hosts compared (2026-12-22)

| Host | Cheapest plan that fits | Always on? | WebSocket | HTTPS | Free tier | Card at sign-up | Arch |
|---|---|---|---|---|---|---|---|
| **Railway** | Hobby $5/mo incl. $5 usage, then $20/vCPU-mo, $10/GB-mo [1] | Hobby yes; Free sleeps [1] | yes, no time or idle limit [2] | auto, free domain [3] | Free $5 credit/mo, 0.5 GB, 1 vCPU, sleeps [1] | Free: no. Hobby: yes [4] | not stated |
| Fly.io | shared-cpu-1x 512 MB $3.69/mo (iad/ewr) [5] | yes, auto-stop default "off" [6] | not stated in docs read | port 443 TLS handler [7] | $1 credit no card; $5/mo with card [8] | docs conflict [8][9] | not stated |
| Google Cloud Run | 1 vCPU 512 MiB, min 1 instance: **about $45-50/mo (estimate)** [10] | only with min-instances (paid) | yes, but each one ends at 60 min max [11] | not stated in pages read | 240k vCPU-s, 450k GiB-s/mo [10] | billing account (card not stated) | not stated |
| Render | Starter $7/mo, 0.5 CPU, 512 MB [12] | paid yes; Free sleeps after 15 min [13] | yes, "no maximum duration" [14] | auto TLS [12] | yes, sleeps, ~1 min wake [13] | not stated for Free [13] | not stated |
| Hetzner CX23 + Caddy | EUR 5.99/mo, 2 vCPU, 4 GB, 20 TB EU (1 TB US) [15] | yes (it's a server) | yes via Caddy [16] | Caddy auto Let's Encrypt [17] | no | not stated | x86 (CAX11 arm64 EUR 6.49) |
| DigitalOcean + Caddy | $4/mo, 1 vCPU, 512 MiB, 500 GiB [18] | yes | yes via Caddy [16] | Caddy auto [17] | no | not stated | x86 |

Why not the others:

- **Fly.io**: a shared vCPU gets "a quota of 5ms" per 80 ms, i.e. 6.25% of a core, plus bursts [19].
  One talking person needs about 11%, so a shared-cpu-1x runs out of burst with one steady user. More CPU costs much more.
- **Cloud Run**: always-on is about 10x the price, and every WebSocket is cut at 60 min at most [11].
- **Render**: works, but a fixed $7 for 0.5 CPU; Railway's pay-for-use is cheaper when quiet.
- **VPS**: cheapest CPU, but needs a domain, a firewall, OS updates. Fine later if load grows.

Sources:
[1] https://railway.com/pricing ·
[2] https://docs.railway.com/networking/public-networking/specs-and-limits ·
[3] https://docs.railway.com/reference/public-networking ·
[4] https://docs.railway.com/pricing/plans ·
[5] https://docs.fly.io/about/pricing ·
[6] https://docs.fly.io/reference/configuration ·
[7] https://docs.fly.io/networking/services ·
[8] https://docs.fly.io/about/free-plan ·
[9] https://docs.fly.io/about/billing ·
[10] https://cloud.google.com/run/pricing (estimate: 730 h × ($0.000018/vCPU-s + 0.5 × $0.000002/GiB-s), Tier 1, instance billing) ·
[11] https://docs.cloud.google.com/run/docs/triggering/websockets ·
[12] https://render.com/pricing ·
[13] https://render.com/docs/free ·
[14] https://render.com/docs/websocket ·
[15] https://www.hetzner.com/cloud/ (EUR, excl. VAT, "incl. IPv4"; page showed some plans "not available") ·
[16] https://caddyserver.com/docs/caddyfile/directives/reverse_proxy ·
[17] https://caddyserver.com/docs/automatic-https ·
[18] https://www.digitalocean.com/pricing/droplets ·
[19] https://docs.fly.io/machines/cpu-performance

## What was added to the project

| File | What |
|---|---|
| `deploy/Dockerfile` | Debian trixie. Builds `server/` with g++ and Debian's Boost 1.83; ONNX Runtime **1.32.0** Linux release (x64 or aarch64, picked by `uname -m`), sha256 checked. Runs as a non-root user: `server --host 0.0.0.0 --port $PORT --max-streams $MAX_STREAMS` (defaults 8080, 8) |
| `deploy/.dockerignore` | Keeps build output, caches and `*.pt` out |
| `deploy/stage.sh` | Makes the build folder: sources, page, the 4 Conformer files the server reads, CMU dictionary. Needed because the models live outside this git repo |
| `server/server.cpp` | `--host` flag (default still `127.0.0.1`, port still 8765). Public guards (below) |
| `web/index.html` | Uses `wss://` when the page is `https://` (the old `ws://` would be blocked by browsers) |

Public guards (per connection):

| Guard | Limit | On break |
|---|---|---|
| Message size | 64 KiB (was 1 MiB); the page sends 3.2 KB | closed, code 1009 |
| Audio rate | 2x real time, 3 s burst | `{"error":"audio faster than real time; slow down"}`, closed 1008 |
| Option changes | 2 a second, 5 burst (each runs the word encoder) | `{"error":"too many option changes; slow down"}`, closed 1008 |
| Option count | 2 to 20 (already there) | `{"error":"need 2 to 20 options"}` |
| People at once | `MAX_STREAMS` (already there) | `{"error":"busy"}`, closed 1013 |
| Idle socket | Beast's server default ends a silent connection (already there) | closed |

Image contents (sizes measured on the files; the image itself was not built):
models 10 MB (sound encoder 8.8 MB, word encoder 1.9 MB, none score 34 KB, scale), CMU dictionary 3.5 MB,
ONNX Runtime library 35 MB, server ~4 MB, Debian slim base. Staged build folder: 14 MB.

## What was checked

No Docker, Podman or Colima on this Mac, so **the image was not built or run**. Checked instead:

| Check | Result |
|---|---|
| ONNX Runtime x64 tarball: sha256 vs GitHub's release digest | match (`bb169b7e…b503`); aarch64 digest from the same release |
| Tarball layout the Dockerfile expects (`include/onnxruntime_cxx_api.h`, `lib/libonnxruntime.so`) | present |
| Debian trixie versions: Boost 1.83, g++ 14, glibc 2.41 | from packages.debian.org |
| Server compiles against **Boost 1.83** headers (Debian's) | yes, no errors or warnings (Mac clang, not g++ 14) |
| `stage.sh` folder built with the same Makefile, run as the image's CMD (`--host 0.0.0.0`, `PORT`, `MAX_STREAMS` env) | listens on `*:8798`; `/` 200, `/worklet.js` 200 |
| `web/play_clips.py` through that staged server vs check.py | PASS, 11/11 tops, largest gap 2.15e-6 |
| Same, normal Mac build after the guards | PASS, 2.15e-6 |
| Guards: 70 KB message / 4 s audio at once / 8 option sets at once / 21 options / 2nd user with max 1 | 1009 / error + 1008 / error + 1008 / error / busy + 1013 |
| 8 users at once, 10 options, real speed (Mac M-series) | score p50 10.9 ms, p95 15.2 ms; update p95 19.9 ms |

To build and test the image yourself (needs Docker Desktop or similar):

```sh
cd /Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider
deploy/stage.sh ~/audio-decider-image
docker build -t audio-decider ~/audio-decider-image
docker images audio-decider                                   # size
docker run --rm -p 8765:8080 -e MAX_STREAMS=4 audio-decider
# other terminal:
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8765/   # 200
cd cpp/tools && uv run --with websockets ../../web/play_clips.py ../../../audio-decider-data/step3c/models --port 8765   # PASS
```

## Deploy: what the owner does, then what to run

Owner, once (needs a person):

1. Sign up at https://railway.com (GitHub or email).
2. Pick the **Hobby** plan and add a card (Free sleeps, so it is not always on).

Then run:

```sh
brew install railway
railway login                                   # opens the browser
cd /Users/peterhuang/.kiro/crew/workspace-member-mate/audio-decider
deploy/stage.sh ~/audio-decider-deploy          # fresh build folder (not inside git)
cd ~/audio-decider-deploy
railway init --name audio-decider
railway add --service web --variables "PORT=8080" --variables "MAX_STREAMS=8"
railway up --service web --ci                   # builds the Dockerfile, shows the log
railway domain --service web --port 8080        # prints https://<name>.up.railway.app
```

Open the printed `https://…up.railway.app` link, allow the mic, try the table in `reports/web.md`.
`https://…/stats` shows streams open, busy rejects and timings.

Railway does not document injecting `PORT`, so it is set by hand above. The `--port` flag on a
generated domain is listed but only shown with a custom domain; if it errors, run `railway domain --service web`
and set the target port to 8080 under the service's Networking settings.

Update after a code change: run `deploy/stage.sh ~/audio-decider-deploy` again, then `railway up --service web --ci` from that folder.
Change the user cap: `railway variable set MAX_STREAMS=4 --service web` (redeploys).

## Monthly cost (estimates)

From Railway's rates ($20/vCPU-month, $10/GB-month), our 0.11 vCPU per talking person:

| Use | Estimate |
|---|---|
| Quiet site, nobody talking (RAM only; RAM not measured, guess 0.15-0.3 GB) | ~$1.5-3 usage → **$5** (inside the $5 Hobby fee) |
| One person talking 1 hour | ~$0.003 CPU |
| One person talking non-stop all month | +~$2.2 |
| 8 people (the cap) non-stop all month | ~$18 CPU + RAM → **~$20-25** |

Egress: $0.05/GB [4]; each user gets ~10 small JSON messages a second, so tiny.
Check real numbers in Railway's usage page after a day.

## Stop / delete to stop billing

```sh
cd ~/audio-decider-deploy
railway down --service web --yes      # takes the site offline (removes latest deployment; service stays)
railway delete --project audio-decider --yes   # deletes everything; permanent
```

Then cancel or downgrade Hobby in the Railway dashboard (account billing) so the $5/month stops.
`railway down` alone may still leave the $5 plan fee.

## Risks

- **Not built**: the Dockerfile has not run. Most likely snags: a g++ 14 warning-as-error (there are none set), or Railway's build platform. The Mac build with the same Makefile, Boost 1.83 and staged layout works.
- **Anyone can use it.** No sign-in. `MAX_STREAMS` caps CPU cost; guards cap floods. One person can still open several tabs and take several slots.
- **Mic only works on HTTPS** — Railway gives that. The page has never been opened in a real browser (from `reports/web.md`).
- **Cost on Railway grows with use**; set a usage limit in Railway's billing settings if offered (not checked).
- `/stats` is public (numbers only, no audio or words).
- Thread count = host cores seen by the container; harmless but unmeasured on Railway.
- RAM use not measured (process tools blocked here).
- Prices and plan rules are vendor claims as of 2026-12-22 and change.
