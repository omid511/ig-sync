# saved-sync

[![PyPI](https://img.shields.io/pypi/v/saved-sync.svg)](https://pypi.org/project/saved-sync/)
[![CI](https://github.com/omid511/ig-sync/actions/workflows/ci.yml/badge.svg)](https://github.com/omid511/ig-sync/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/saved-sync.svg)](https://pypi.org/project/saved-sync/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Turn saved Instagram Reels and YouTube playlists into one local, searchable knowledge graph and reviewable agent skills — with resumable downloads, strict model-budget guards, multi-provider API & harness failover, and human-in-the-loop admission gates.

> **Companion project:** [skill-drawer](https://github.com/omid511/skill-drawer) (`uv tool install skill-drawer`) adds progressive-disclosure skill routing, preflight hooks, and semantic neighborhood review on top of the same local state.

[![A synthetic finding reviewed and marked for a skill draft](docs/demo.webp)](https://github.com/omid511/ig-sync/releases/download/v0.1.0/demo.mp4)

[Watch the demo (MP4)](https://github.com/omid511/ig-sync/releases/download/v0.1.0/demo.mp4) · The walkthrough uses an isolated synthetic finding, not a live Instagram or YouTube session.

```mermaid
flowchart LR
    A[Saved Reels / YouTube] --> B[Chrome CDP / Incremental Scan]
    B --> C[Resumable Media & Whisper ASR / Captions]
    C --> D[Batched Multimodal Extraction]
    D --> E[GitHub & Cached Link Verification Gate]
    E --> F[Human Review & Shortlist]
    F --> G[Local Knowledge Graph & Agent Skills]
```

### Key Engineering Properties
- **Local-first & resumable:** Checkpointed per-item downloads, HTTP 429 cooldown persistence, incremental `--new-only` Chrome scans, and crash-safe state.
- **Token-efficient by default:** Batches up to 3 short Instagram Reels per extraction call with 1080px frames, verifies explicit GitHub URLs directly via the GitHub API, caches verified links across completed reports for 90 days, and reuses official `source_quote` excerpts to skip redundant `curate-projects` web searches.
- **Metered & budget-bounded:** Persistent per-run launch, token, and estimated-dollar caps (`--usage-run`) that fail closed on quota errors, plus automatic `agy` multi-profile failover across T3 Code subscriptions (`AGY_HOMES`).
- **Evidence-gated admissions:** Separate tool-free usefulness gate corroborates official project docs before anything enters the graph or skill drafts.
- **Verified offline:** 85 stdlib unit tests covering Chrome CDP scanning, batched extraction, `agy`/OpenAI/Google/OpenRouter/OpenAI-compatible/Brave transports, quota & model-bucket failover, link caching, budget latching, recovery, and review workflows.

## Quickstart & Install

Requires Linux, Python 3.11+, [uv](https://docs.astral.sh/uv/), and Google Chrome (for collection scans). For Instagram video capture, also install `yt-dlp` and `ffmpeg` (`ffprobe` comes with `ffmpeg`):

```sh
# System tools for Instagram capture (pick your distro):
sudo apt install ffmpeg yt-dlp         # Debian / Ubuntu
sudo dnf install ffmpeg yt-dlp         # Fedora

# 1. Install from PyPI (Instagram + YouTube — installs `saved-sync`, `ig-reels`, `yt-cortex`):
uv tool install 'saved-sync[instagram]'

#    YouTube-only (captions only, no yt-dlp/ffmpeg/Whisper needed):
uv tool install saved-sync

#    Or from a local checkout (editable for development):
uv tool install -e '.[instagram]'

# 2. Verify binaries, Python extras, Chrome, and model backends
saved-sync doctor
```

`saved-sync --help` works from any directory. State stays local under `~/.local/state/ig-sync` (override with `--state DIR`).

### Step-by-step setup (no agent harness required)

1. **Set a model API key** (OpenAI, Google Gemini, OpenRouter, or any OpenAI-compatible server — see table below). Add `BRAVE_SEARCH_API_KEY` too if you want web search to resolve non-GitHub links (extraction and explicit `github.com/owner/repo` links work without Brave):
   ```sh
   export GEMINI_API_KEY="..."           # or OPENAI_API_KEY / OPENROUTER_API_KEY
   export BRAVE_SEARCH_API_KEY="..."     # optional: needed for non-GitHub link lookup without omp/agy
   ```
2. **Start a dedicated Chrome profile for collection scans** (Chrome 136+ requires a non-default `--user-data-dir` for `--remote-debugging-port`):
   ```sh
   google-chrome --user-data-dir="$HOME/.local/share/ig-sync/chrome" \
     --remote-debugging-address=127.0.0.1 --remote-debugging-port=9222
   ```
   Don't copy credentials or expose DevTools beyond `127.0.0.1`.
3. **Sign into Instagram once** in that Chrome window and open the Saved collection you want to sync (for example, create a dedicated collection like `work-insights` so personal saves don't mix in, and open `https://www.instagram.com/YOUR_USERNAME/saved/COLLECTION_SLUG/123456789/`).
4. **Verify Chrome + run your first sync** in another terminal (keep Chrome open during `scan`/`sync`, then close it when done):
   ```sh
   saved-sync doctor --cdp-port 9222
   saved-sync sync --cdp-port 9222 --limit 4 --usage-run first-batch
   saved-sync status
   saved-sync graph find 'popover spacing'
   ```

After your first scan, `saved-sync` remembers that collection as your active collection, so later runs only need `saved-sync sync --cdp-port 9222 --new-only`.

**Using OMP Browser Relay instead of standalone CDP:** if the OMP Browser Relay extension is installed in your Chrome `Default` profile, launching `google-chrome --profile-directory=Default` connects the relay automatically and lets you omit `--cdp-port 9222` (`saved-sync scan --new-only` / `saved-sync sync --new-only`).

### Agent skill (`agy` / `omp` / Claude / Codex)

To let coding agents run `saved-sync` end-to-end (resolving the active collection from `saved-sync status`, launching and closing Chrome automatically for scans, and curating results without asking repetitive setup questions), install [skills/saved-sync/SKILL.md](skills/saved-sync/SKILL.md) into your agent's global skills folder:

```sh
# Antigravity (`agy` / T3 Code):
mkdir -p ~/.gemini/config/skills/saved-sync
cp skills/saved-sync/SKILL.md ~/.gemini/config/skills/saved-sync/SKILL.md

# Or shared agent skills directory (Claude / Codex / OMP):
mkdir -p ~/.agents/skills/saved-sync
cp skills/saved-sync/SKILL.md ~/.agents/skills/saved-sync/SKILL.md
```

Only scans and opt-in YouTube visual checks need Chrome. Scans open a temporary tab, pause between scrolls, close the temporary tab on exit, and never navigate your original tab. Resolve login, cookie-consent, or verification prompts in Chrome and retry. Instagram downloads and YouTube caption fetches don't use browser cookies. Use this only for content you're authorized to access and retain under the source platform's terms.

### Choose the model backend

The default backend is `--model-backend auto`: it walks a quota-aware failover chain (`omp` → `agy` across all T3 profiles + default home → configured direct API keys in order: `openai` → `google` → `openrouter` → custom `api`, overrideable via `CORTEX_FALLBACK_ORDER`). When a backend hits hard quota exhaustion (`429 insufficient_quota` / `402` / `RESOURCE_EXHAUSTED` / `usage_limit_reached`), `auto` marks it exhausted for the run and immediately fails over to the next healthy provider; transient rate-limit bursts retry briefly using `Retry-After`.

**No agent harness required — direct API backends:**

| Backend | API Key Env | Default Endpoint & Model | Overrides |
| --- | --- | --- | --- |
| `--model-backend openai` | `OPENAI_API_KEY` | OpenAI Responses (`gpt-5.4-mini`), or Chat Completions if `OPENAI_BASE_URL` is set | `OPENAI_BASE_URL`, `OPENAI_MODEL` |
| `--model-backend google` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai` (`gemini-2.5-flash`) | `GEMINI_BASE_URL`, `GEMINI_MODEL` |
| `--model-backend openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` (`google/gemini-2.5-flash`) | `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL` |
| `--model-backend api` | `CORTEX_API_KEY` / `OPENAI_API_KEY` (optional for localhost) | Any OpenAI-compatible `/chat/completions` server (Ollama, vLLM, LiteLLM, Groq, etc.) | `CORTEX_API_BASE_URL` / `OPENAI_BASE_URL`, `CORTEX_API_MODEL` |

Set `BRAVE_SEARCH_API_KEY` if you also want public web search (`project_inspection` / link resolution) via direct API backends; first-party `source_quote` evidence skips web search automatically. Run `saved-sync doctor` to inspect your active failover chain.

**Multi-profile `agy` & T3 Code subscriptions:** `agy` automatically discovers T3 Code Antigravity `usage-home` profiles under `~/.t3/userdata/providers/antigravity/*/usage-home` (before falling back to your default `agy login` home), sanitizes parent T3/Antigravity environment variables so standalone `agy login` still works when `saved-sync` is invoked from inside a T3 Code session, and extracts `search_web` verification evidence from `agy` transcripts. Whenever a profile hits quota or needs sign-in, `agy` fails over to the next profile; if the primary Gemini quota pool (`gemini-4-neon`) is exhausted across all profiles, it automatically fails over to the secondary Claude pool (`claude-sonnet-5-5-low`, overrideable via `AGY_FALLBACK_MODEL`). You can override the profile list explicitly with `AGY_HOMES=/path/one:/path/two`, or disable T3 profile discovery with `AGY_USE_T3_PROFILES=0`.

```sh
saved-sync sync --cdp-port 9222 --model-backend openai --limit 4 --usage-run first-batch
saved-sync curate-projects POST_ID --model-backend google
saved-sync curate-projects POST_ID --model-backend openrouter
```

The standalone backend uses [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and [Brave Search](https://api-dashboard.search.brave.com/documentation/services/web-search/index.html.md). It reserves up to roughly $0.21 for the next OpenAI request before refining the estimate with actual usage; use the default $1 cap to start. Brave fees are separate. All downloads, reports and graph data stay local by default. Local Whisper extracts English speech; enabled model providers receive sampled frames and extracted text, while public search gets project clues, not your Saved collection URL. Report and media paths are private by default; don't include them in bug reports.

### Run the pipeline

```sh
saved-sync status              # Show active collection, backlog, graph stats, and reclaimable disk
saved-sync doctor              # Verify binaries, Whisper extra, Chrome, and model backends
saved-sync scan --new-only     # Fast incremental scan: stop once already-scanned items are reached
saved-sync scan                # Full collection scan and print the URLs just observed
saved-sync download            # Save public Instagram media, without extraction
saved-sync capture             # Save native YouTube captions, without extraction
saved-sync process             # Extract from local Instagram media or YouTube captions
saved-sync sync --new-only     # Incremental scan, acquire evidence, and process the next batch
saved-sync sync --plan         # Preview the next batch without writing artifacts
saved-sync show POST_ID
saved-sync review POST_ID
saved-sync graph find 'popover spacing'
```

The last scan sets the default collection for offline stages. Pass `--collection URL` to select another scanned collection. Repeated scans deduplicate video IDs and keep earlier discoveries even when the latest scan is partial. `--scan N` caps discovery independently of `--limit N` for work. Scans scroll incrementally (with bottom-nudge pagination so Instagram grids don't stall), stop in ~4 seconds once genuinely at the bottom with no loading spinner, and `--new-only` stops immediately (`scan_end: "known"`) once six consecutive already-scanned items from that collection appear. Otherwise `scan_end` is `limit`, `idle` (no new posts for 15 seconds while loading), or `timeout` (`--scan-seconds` defaults to 120). `scan` lists observed IDs without reports in `unprocessed`.
An empty temporary view gets one fresh-tab retry within the scan budget. Login and verification prompts are not retried automatically.

To keep token usage low, short Instagram Reels (<= 3,500 chars of caption+transcript and <= 3 frames) are automatically extracted in batches of up to 3 per model call with 1080px frames (falling back to single-Reel extraction on any validation failure or roundup recovery). Verified project links are reused across all completed reports for 90 days when name and purpose match, explicit `github.com/owner/repo` URLs are verified directly via the GitHub API without a model, and verified first-party `source_quote` excerpts are reused by `curate-projects` to skip redundant web-search inspection passes.

`download POST_ID ...` selects specific items from scanned inventory. `process POST_ID ...` selects specific videos. `process POST_ID --refresh-project NAME` rechecks one link; `process --retry-unresolved POST_ID ...` keeps verified links and retries the others without rerunning extraction.

The downloader retries a timeout, connection failure, or server error once after a short pause. An empty public-media response can use the canonical Reel permalink once, then defers for 24 hours; this does not establish that the Reel was deleted. `download POST_ID --retry-deferred` explicitly retries an item before then. HTTP 429 pauses all public downloads for an hour, even across runs. Rejected requests and errors stay visible without logging signed media URLs.
Unfinished Instagram video data is kept per Reel. Run `saved-sync download` or `saved-sync sync` again to continue it if the server supports resuming that media format. `process` only sees fully published downloads.

An interrupted or failed project lookup can resume with `saved-sync process --links-only POST_ID ...`, reusing the extraction checkpoint. Exact GitHub handles with first-party purpose evidence can be verified without a model. An `unresolved` link means lookup finished but did not verify it. Failed stages and completed reports are separate in JSON.

### Inspect one video without ingesting it

```sh
saved-sync inspect 'https://youtu.be/VIDEO_ID'
saved-sync inspect 'https://www.instagram.com/reel/REEL_ID/' --focus 'Which tool is demonstrated, and what settings are shown?'
```

`inspect` reuses saved evidence or captures it from a direct link, without scanning a collection. It returns cited notes in `inspection.notes`, either a summary or just evidence relevant to `--focus`. `not_found` means no supported answer was found in the inspected evidence. YouTube uses timestamped English captions, not the video stream; public Instagram videos use local English transcription and sampled frames. Raw evidence and usage are retained, but `inspect` does not look up projects, create a pipeline report, update the graph, or draft skills.

### YouTube

```sh
saved-sync sync --collection 'https://www.youtube.com/playlist?list=WL' --limit 3
saved-sync scan --source youtube           # Use the open playlist when the URL is omitted
saved-sync capture 'https://youtu.be/VIDEO_ID'
saved-sync process yt:VIDEO_ID
```

`list=WL` is Watch Later; `list=LL` is Liked Videos. Sign in through Chrome for private playlists. Scanning a private playlist gives the command access to its visible queue, not to private caption tracks. A direct watch/Shorts URL can be processed without the browser or a playlist scan. `yt:VIDEO_ID` keeps YouTube and Instagram identifiers distinct in the shared graph.

YouTube extraction uses native English captions, preferring creator-uploaded tracks over automatic tracks. It does not translate captions, download video files, or run speech recognition. The original captions are retained; extraction groups nearby captions under timestamps and checkpoints each processed section. The default first pass uses reasoning off (`--effort` overrides it). Up to two concrete unresolved questions per video can use a stronger focused pass. Use `process --visual yt:VIDEO_ID` (or `sync --visual`) to allow Chrome to open a temporary watch tab and capture an individual frame near a requested timestamp. Chrome streams enough video to capture the frame; no video file is saved. Without the flag, or when playback can't supply the frame, the report shows the open gap. Missing English captions are deferred for 24 hours; a service-wide caption block pauses fetches for an hour. Neither is counted as a completed report.

### Bound model usage

`process`, `sync`, `inspect`, `curate-projects`, and `draft` default to 16 model launches, 150,000 reported tokens, and $1 in estimated model cost per run. Pass the same `--usage-run NAME`, model backend and limits across commands to share that budget, rather than starting a fresh allowance for each batch:

```sh
saved-sync process --links-only POST_ID ... --usage-run repair
saved-sync shortlist POST_ID ...
saved-sync review POST_ID
```

The `usage` output and private `usage/NAME.json` ledger record launches, reported requests, input/output/cache tokens and estimated cost, not prompts or billed dollars. The launch cap is exact; token and estimated-dollar limits can be crossed by an in-flight call. Quota errors, failed launches, or unavailable metering latch a stop on that run. Inspect `usage.stopped` before advancing a batch; do not generate a fresh run ID to retry a quota failure.

## Clean local media

Downloads, evidence, and extracted reports are retained by default. Nothing is cleaned automatically.

```sh
saved-sync clean               # Preview downloaded files eligible for removal
saved-sync clean --apply       # Remove downloads for completed videos
saved-sync clean --raw --apply # Also remove full raw captions and sampled frames
```

Cleanup preserves unfinished checkpoints, extracted findings and their cited excerpts, links, admissions, and skills. After raw cleanup, the deleted frames and full transcript are no longer available for inspection.

## Admit only reusable findings

Capture and enrichment save candidates. They don't admit them to the graph or skills.
Only identifiable tools actually recommended or demonstrated are sent to project lookup. A platform mentioned in a market estimate is context, not a project to look up. Dated, source-reported pricing and useful capabilities whose exact tool is unclear stay as graph-only knowledge candidates. Any later search for an alternative should distinguish a tool that fits the need from the one shown in the Reel.

When a roundup promises a count of existing resources, the report compares it with distinct cited identities. Aliases that resolve to the same official project count once. A shortfall gets one focused recovery pass and stays `partial` if names are still missing. A numbered list of tips or project ideas is not a tool roundup.

```sh
saved-sync review POST_ID
saved-sync review POST_ID --keep k1 --why 'Explains when this browser behavior occurs'
saved-sync review POST_ID --keep t1 --for-skill --why 'Changes the spacing rule and gives a check for both icon positions'
saved-sync curate-projects POST_ID ... --usage-run project-review
```

For projects, the Reel is a discovery lead, not a usefulness test. `curate-projects` inspects up to four verified projects using their official sources, then sends the corroborated excerpts (not the Reel's pitch) to a separate tool-free gate. Keep means there is a concrete future use for the graph, not that we should adopt the tool. Missing evidence stays `pending`; `remaining` counts candidates not yet attempted this call. Repeated projects can reuse a previous inspection and decision. `--reassess` makes a new usefulness decision with existing evidence. An explicitly approved project still needs `review --keep pN --for-skill --why ...` to be used in a skill draft. Keep a technique only if it changes a repeatable action with a concrete check; useful standalone knowledge stays graph-only.

The gate scores useful references from 1 to 5. Up to 3 base slots on a Reel accept any kept project in priority order, and dense roundups automatically admit additional high-priority projects (`priority >= 3`) up to 16 total findings per Reel (graph cap: 1,024 nodes). Existing non-project and skill admissions are preserved. `capacity_limited` means a project passed the gate but did not fit (or fell below overflow priority). `duplicate` means the same project already holds a slot on that Reel. Explicit `saved-sync graph find --brief` lookups also fall back to single-keyword or distinctive label hits when no multi-term match exists (unless exclusions filtered them out).

### Decide what happens next

`review POST_ID` gives findings `pN`, `tN`, or `kN` and extraction gaps `gN`. Keep reference material with `--keep`, mark draft inputs with `--keep --for-skill`, or leave a finding only in its report with `--leave FINDING_ID --why REASON`. Leaving a previously kept finding withdraws its graph and future draft eligibility; it does not change approved skills.

Use `saved-sync shortlist POST_ID ...` for compact, pending candidates across a batch. Open `review POST_ID` for quoted evidence before admitting a shortlisted finding. Neither command calls a model.

```sh
saved-sync review POST_ID --evaluate p1 --why 'Reduce irrelevant skills shown to agents' \
  --baseline 'All skill descriptions are visible' \
  --check 'Verify one parent is visible and a relevant child can still be loaded'
saved-sync review --queue evaluation
saved-sync review POST_ID --evaluate p1 --outcome defer --why 'Current setup is adequate' \
  --until 'Skill descriptions crowd out task context'

saved-sync review POST_ID --needs-human g1 --why 'The missing material could change the recommendation' \
  --ask 'Share the author-only attachment if you already have it'
saved-sync review --queue human
saved-sync review POST_ID --resolve-human g1 --why 'Attachment unavailable; proceed with the public material'
```

An agent can record routine curation and run a bounded evaluation. Its `adopt`, `decline`, or `defer` outcome records a decision; it does not install tools, edit agent configuration, approve skills, or grant permission. An evaluation does not require graph admission. Deferred evaluations stay in the report until explicitly reopened with a new evaluation. Use `--needs-human` only for material decisions blocked on a specific input or approval a human must supply. Download and search retries belong to the pipeline; extraction alone does not open a human request.

## Review and use a skill

```sh
saved-sync draft css-pill-spacing --agent frontend \
  --use-when 'implementing optical spacing for a pill button with an icon' POST_ID
saved-sync skin list frontend
# Review both generated files, then use the sha256 from the draft result:
saved-sync skin approve frontend css-pill-spacing --sha256 SHA256
saved-sync skin show frontend css-pill-spacing
saved-sync skin remove frontend css-pill-spacing
```

Add `--existing-skill-dir DIR` to check native `DIR/*/SKILL.md` metadata. Use one trigger per draft, not one draft per Reel. A skin is a named allowlist, not a checkout, model, or native agent config. Pass the agent its own skin name; it can list concise descriptions and load one approved skill when relevant. An agent can still access files the host already lets it read; skins control discovery, not filesystem permissions. The same approved bytes can be shared across skins. Each skin holds at most eight skills. Nothing is auto-installed or activated.

## Skill Drawer

[Skill Drawer](https://github.com/omid511/skill-drawer) is a separate project. Use `skill-drawer` instead of `saved-sync skill`. Install it alongside this package to resolve reviewed knowledge and turn approved reports into guides. The existing state directory is unchanged.

When asked about saved tools or techniques not covered by preflight, run one focused `saved-sync graph find --brief -- '<terms>'` lookup. Include explicit exclusions such as `; exclude React libraries`. Search rejects matches whose saved descriptions contradict those exclusions. The brief JSON response includes matches and their sources without graph neighbors; ordinary `graph find` keeps the full response.

## Graph and state

Default state: `$XDG_STATE_HOME/ig-sync` or `~/.local/state/ig-sync`. Pass `--state DIR` before the command to use an isolated workspace, including an existing `.ig-sync` state. Historical root-level summaries are not new-format reports.

- `review --keep` updates the reviewed SQLite index (`reviewed.sqlite3`). The old automatic index (`knowledge.sqlite3`) stays on disk and isn't read or promoted automatically. Existing captures and reports remain reviewable. Old drafts (`skill-drafts/`) cannot be approved through the new gate; generate reviewed drafts from admitted findings. Already-approved registry entries stay readable.
- A unique verified name with matching purpose can reuse a recent link. With weaker evidence the graph supplies a lead for fresh first-party search, not a verified result.
- The active index caps nodes at 1,024, source links per node at 4, and admissions per video at 16 (3 base ranked project slots plus high-priority `>= 3` overflow for dense roundups). `saved-sync graph prune --keep 100` previews a trim; add `--apply` to remove the least-supported, oldest entries from the index. This does not delete captures, reports, admissions, or skills.
- For agents: parse JSON stdout, use only IDs returned by the scan, and persist the usage run name across stages. Exit `1` means one or more attempted items failed or a model usage stop; exit `2` means command or setup failure. Deferred entries may be present even when no work was attempted. `show`, `graph find`, and `skin list` can read committed results during a batch.

Design references: [Agent Skills specification](https://agentskills.io/specification), [Peacock’s compact query interface](https://github.com/kartikeyagg/peacock), and [Peacock’s writing-for-agents guide](https://github.com/daroltuttle/devcom-peacock-skills/blob/main/skills/productivity/writing-for-agents/SKILL.md).
