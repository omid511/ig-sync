# Saved Media to Reviewable Knowledge

[![CI](https://github.com/omid511/ig-sync/actions/workflows/ci.yml/badge.svg)](https://github.com/omid511/ig-sync/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Turn Instagram Saved Reels (and YouTube playlists via `yt-cortex`) into a local, searchable knowledge graph and reviewable agent skills — with resumable downloads, strict model-budget guards, and human-in-the-loop admission gates.

[![A synthetic finding reviewed and marked for a skill draft](docs/demo.webp)](https://github.com/omid511/ig-sync/releases/download/v0.1.0/demo.mp4)

[Watch the demo (MP4)](https://github.com/omid511/ig-sync/releases/download/v0.1.0/demo.mp4) · The walkthrough uses an isolated synthetic finding, not a live Instagram or YouTube session.

```mermaid
flowchart LR
    A[Saved Reels / YouTube] --> B[Chrome CDP Scan]
    B --> C[Resumable Media & Whisper ASR]
    C --> D[Multimodal Evidence Extraction]
    D --> E[Official Source Verification Gate]
    E --> F[Human Review & Shortlist]
    F --> G[Local Knowledge Graph & Agent Skills]
```

### Key Engineering Properties
- **Local-first & resumable:** Checkpointed per-item downloads, HTTP 429 cooldown persistence, and crash-safe state.
- **Metered & budget-bounded:** Persistent per-run launch, token, and estimated-dollar caps (`--usage-run`) that fail closed on quota errors.
- **Evidence-gated admissions:** Separate tool-free usefulness gate corroborates official project docs before anything enters the graph or skill drafts.
- **Verified offline:** 35 stdlib unit tests covering Chrome CDP scanning, OpenAI/Brave transport bounds, budget latching, recovery, and review workflows.

## Install `ig-sync`

Requires Linux, Python 3.11+, [uv](https://docs.astral.sh/uv/), Google Chrome, `yt-dlp`, and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`). Use an up-to-date `yt-dlp`; Instagram changes its public media endpoints.

```sh
uv tool install 'yt-cortex[instagram] @ git+https://github.com/omid511/ig-sync.git'
```

From a checkout, use `uv tool install '.[instagram]'` instead. `ig-sync --help` works from any directory.

### Connect Instagram

Open the Saved view for **the account signed into Chrome**, or copy any named collection URL from that account. For example, `https://www.instagram.com/YOUR_USERNAME/saved/all-posts/` or `https://www.instagram.com/YOUR_USERNAME/saved/COLLECTION_SLUG/123456789/`. When several Saved views are open, pass the desired URL to `--collection`.

- **OMP:** Open the collection in Chrome with the OMP Browser Relay connected, then run `ig-sync scan`.
- **Without OMP:** Start Chrome with a dedicated local profile. Sign in through the browser, open the collection, then use `ig-sync scan --cdp-port 9222`. Don't copy credentials or expose DevTools to the network. Close this Chrome instance when finished.

```sh
google-chrome --user-data-dir="$HOME/.local/share/ig-sync/chrome" \
  --remote-debugging-address=127.0.0.1 --remote-debugging-port=9222
```

Only `scan` and `sync` need Chrome. Scans open a temporary tab, pause between scrolls, and never navigate your original tab. If Instagram prompts for login or verification, resolve it in Chrome and retry. Downloading uses public media only; it doesn't use browser cookies. Use this only for collections and content you're authorized to access and retain under Instagram's terms.

### Choose the model backend

The default uses OMP with a signed-in Codex account: Luna for evidence extraction and Terra low for public lookup and the separate project gate. For a standalone flow, set `OPENAI_API_KEY` and `BRAVE_SEARCH_API_KEY` outside the project (don't paste them into agent prompts or commit them), then pass `--model-backend openai` to `process`, `sync`, `curate-projects`, and `draft` as needed.

```sh
ig-sync sync --cdp-port 9222 --model-backend openai --limit 4 --usage-run first-batch
```

The standalone backend uses [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and [Brave Search](https://api-dashboard.search.brave.com/documentation/services/web-search/index.html.md). It reserves up to roughly $0.21 for the next OpenAI request before refining the estimate with actual usage; use the default $1 cap to start. Brave fees are separate. All downloads, reports and graph data stay local by default. Local Whisper extracts English speech; enabled model providers receive sampled frames and extracted text, while public search gets project clues, not your Saved collection URL. Report and media paths are private by default; don't include them in bug reports.

### Run the pipeline

```sh
ig-sync scan          # Save the queue and print the URLs just observed
ig-sync download      # Save up to 10 pending videos; no frames, transcripts, or model calls
ig-sync process       # Process up to 10 local videos or existing captures; no downloads
ig-sync sync          # Run all three for the next batch of at most 10
ig-sync sync --plan   # Preview the next batch without writing artifacts
ig-sync show POST_ID                   # Read one completed report
ig-sync review POST_ID                # Candidates and reasons, not admissions
ig-sync graph find 'popover spacing'  # Compact graph results with Reel provenance
```

The last scanned collection is the default queue for `download` and `process`. Pass `--collection URL` to select another collection already scanned. Repeated scans deduplicate Reel IDs and keep earlier discoveries even if the latest scan is partial. `--scan N` caps the number scanned independently of `--limit N` for work. `scan_end` is `limit`, `idle` (no new posts for 15 seconds), or `timeout` (`--scan-seconds` defaults to 120). An idle grid does not prove completeness. `scan` lists the observed IDs without reports in `unprocessed`.
An empty temporary view gets one fresh-tab retry within the scan budget. Login and verification prompts are not retried automatically.

`download POST_ID ...` selects specific items from scanned inventory. `process POST_ID ...` selects specific local captures or downloads. `process POST_ID --refresh-project NAME` rechecks one link; `process --retry-unresolved POST_ID ...` rechecks unresolved links in completed reports, keeping already verified links and without rerunning extraction.

The downloader retries a timeout, connection failure, or server error once after a short pause. An empty public-media response can use the canonical Reel permalink once, then defers for 24 hours; this does not establish that the Reel was deleted. `download POST_ID --retry-deferred` explicitly retries an item before then. HTTP 429 pauses all public downloads for an hour, even across runs. Rejected requests and errors stay visible without logging signed media URLs.
Unfinished video data is kept per Reel across runs. Run `ig-sync download` or `ig-sync sync` again to continue it when the server supports resume for the same media format. If the server ignores byte ranges or the format changes, the transfer may restart. `process` only sees fully published downloads.

An interrupted or failed project lookup can resume with `ig-sync process --links-only POST_ID ...`. This uses saved extraction even after an extractor update and skips posts with no extraction checkpoint. Exact GitHub handles with first-party purpose evidence can be verified without a model; remaining candidates are grouped four at a time across Reels. An `unresolved` link means lookup finished but did not verify it. Failed stages and completed reports are separate in the JSON output.

### Bound model usage

`process`, `sync`, `curate-projects`, and `draft` default to 16 model launches, 150,000 reported tokens, and $1 in estimated model cost per run. Pass the same `--usage-run NAME`, model backend and limits across commands to share that budget, rather than starting a fresh allowance for each batch:

```sh
ig-sync process --links-only POST_ID ... --usage-run repair
ig-sync shortlist POST_ID ...
ig-sync review POST_ID
```

The `usage` output and private `usage/NAME.json` ledger record launches, reported requests, input/output/cache tokens and estimated cost, not prompts or billed dollars. The launch cap is exact; token and estimated-dollar limits can be crossed by an in-flight call. Quota errors, failed launches, or unavailable metering latch a stop on that run. Inspect `usage.stopped` before advancing a batch; do not generate a fresh run ID to retry a quota failure.

## Clean local media

Downloads, evidence, and extracted reports are retained by default. Nothing is cleaned automatically.

```sh
ig-sync clean               # Preview downloaded files eligible for removal
ig-sync clean --apply       # Remove downloads for completed Reels
ig-sync clean --raw --apply # Also remove sampled frames and full raw text for completed Reels
```

Cleanup preserves unfinished checkpoints, extracted findings and their cited excerpts, links, admissions, and skills. After raw cleanup, the deleted frames and full transcript are no longer available for inspection.

## Admit only reusable findings

Capture and enrichment save candidates. They don't admit them to the graph or skills.
Only identifiable tools actually recommended or demonstrated are sent to project lookup. A platform mentioned in a market estimate is context, not a project to look up. Dated, source-reported pricing and useful capabilities whose exact tool is unclear stay as graph-only knowledge candidates. Any later search for an alternative should distinguish a tool that fits the need from the one shown in the Reel.

When a roundup promises a count of existing resources, the report compares it with distinct cited identities. Aliases that resolve to the same official project count once. A shortfall gets one focused recovery pass and stays `partial` if names are still missing. A numbered list of tips or project ideas is not a tool roundup.

```sh
ig-sync review POST_ID
ig-sync review POST_ID --keep k1 --why 'Explains when this browser behavior occurs'
ig-sync review POST_ID --keep t1 --for-skill --why 'Changes the spacing rule and gives a check for both icon positions'
ig-sync curate-projects POST_ID ... --usage-run project-review
```

For projects, the Reel is a discovery lead, not a usefulness test. `curate-projects` inspects up to four verified projects using their official sources, then sends the corroborated excerpts (not the Reel's pitch) to a separate tool-free gate. Keep means there is a concrete future use for the graph, not that we should adopt the tool. Missing evidence stays `pending`; `remaining` counts candidates not yet attempted this call. Repeated projects can reuse a previous inspection and decision. `--reassess` makes a new usefulness decision with existing evidence. An explicitly approved project still needs `review --keep pN --for-skill --why ...` to be used in a skill draft. Keep a technique only if it changes a repeatable action with a concrete check; useful standalone knowledge stays graph-only.

The gate scores useful references from 1 to 5. The highest-ranked distinct projects fill available Reel admission slots; existing non-project and skill admissions are preserved. `capacity_limited` means the project passed but did not fit. `duplicate` means the same project already holds a slot on that Reel.

### Decide what happens next

`review POST_ID` gives findings `pN`, `tN`, or `kN` and extraction gaps `gN`. Keep reference material with `--keep`, mark draft inputs with `--keep --for-skill`, or leave a finding only in its report with `--leave FINDING_ID --why REASON`. Leaving a previously kept finding withdraws its graph and future draft eligibility; it does not change approved skills.

Use `ig-sync shortlist POST_ID ...` for compact, pending candidates across a batch. Open `review POST_ID` for quoted evidence before admitting a shortlisted finding. Neither command calls a model.

```sh
ig-sync review POST_ID --evaluate p1 --why 'Reduce irrelevant skills shown to agents' \
  --baseline 'All skill descriptions are visible' \
  --check 'Verify one parent is visible and a relevant child can still be loaded'
ig-sync review --queue evaluation
ig-sync review POST_ID --evaluate p1 --outcome defer --why 'Current setup is adequate' \
  --until 'Skill descriptions crowd out task context'

ig-sync review POST_ID --needs-human g1 --why 'The missing material could change the recommendation' \
  --ask 'Share the author-only attachment if you already have it'
ig-sync review --queue human
ig-sync review POST_ID --resolve-human g1 --why 'Attachment unavailable; proceed with the public material'
```

An agent can record routine curation and run a bounded evaluation. Its `adopt`, `decline`, or `defer` outcome records a decision; it does not install tools, edit agent configuration, approve skills, or grant permission. An evaluation does not require graph admission. Deferred evaluations stay in the report until explicitly reopened with a new evaluation. Use `--needs-human` only for material decisions blocked on a specific input or approval a human must supply. Download and search retries belong to the pipeline; extraction alone does not open a human request.

## Review and use a skill

```sh
ig-sync draft css-pill-spacing --agent frontend \
  --use-when 'implementing optical spacing for a pill button with an icon' POST_ID
ig-sync skin list frontend
# Review both generated files, then use the sha256 from the draft result:
ig-sync skin approve frontend css-pill-spacing --sha256 SHA256
ig-sync skin show frontend css-pill-spacing
ig-sync skin remove frontend css-pill-spacing
```

Add `--existing-skill-dir DIR` to check native `DIR/*/SKILL.md` metadata. Use one trigger per draft, not one draft per Reel. A skin is a named allowlist, not a checkout, model, or native agent config. Pass the agent its own skin name; it can list concise descriptions and load one approved skill when relevant. An agent can still access files the host already lets it read; skins control discovery, not filesystem permissions. The same approved bytes can be shared across skins. Each skin holds at most eight skills. Nothing is auto-installed or activated.

## Graph and state

Default state: `$XDG_STATE_HOME/ig-sync` or `~/.local/state/ig-sync`. Pass `--state DIR` before the command to use an isolated workspace, including an existing `.ig-sync` state. Historical root-level summaries are not new-format reports.

- `review --keep` updates the reviewed SQLite index (`reviewed.sqlite3`). The old automatic index (`knowledge.sqlite3`) stays on disk and isn't read or promoted automatically. Existing captures and reports remain reviewable. Old drafts (`skill-drafts/`) cannot be approved through the new gate; generate reviewed drafts from admitted findings. Already-approved registry entries stay readable.
- A unique verified name with matching purpose can reuse a recent link. With weaker evidence the graph supplies a lead for fresh first-party search, not a verified result.
- The active index caps nodes at 384, source links per node at four, and admissions per Reel at three. `ig-sync graph prune --keep 100` previews a trim; add `--apply` to remove the least-supported, oldest entries from the index. This does not delete captures, reports, admissions, or skills.
- For agents: parse JSON stdout, use only IDs returned by the scan, and persist the usage run name across stages. Exit `1` means one or more attempted items failed or a model usage stop; exit `2` means command or setup failure. Deferred entries may be present even when no work was attempted. `show`, `graph find`, and `skin list` can read committed results during a batch.

Design references: [Agent Skills specification](https://agentskills.io/specification), [Peacock’s compact query interface](https://github.com/kartikeyagg/peacock), and [Peacock’s writing-for-agents guide](https://github.com/daroltuttle/devcom-peacock-skills/blob/main/skills/productivity/writing-for-agents/SKILL.md).
