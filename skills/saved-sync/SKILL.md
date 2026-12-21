---
name: saved-sync
description: >-
  Run saved-sync to pull, scan, download, process, curate, and review saved
  Instagram Reels or YouTube playlists. Use whenever the user asks to run
  saved-sync or pull/sync/curate their saved Instagram reels or YouTube
  playlists.
---

# saved-sync Workflow

Execute the pipeline end-to-end without asking unnecessary setup or confirmation questions.

## Core Rules

1. **Resolve collections from `saved-sync status` first.**
   - Run `saved-sync status` to inspect `active_collection` and known `collections`.
   - If the user refers to a collection casually (e.g., "work stuff", "work reels", "watch later") and it clearly matches `active_collection` or a scanned collection in `saved-sync status`, use that URL directly without asking for confirmation.
   - Only ask for a URL or tab if the requested collection does not exist in `saved-sync status` and no matching tab is open.

2. **Do not confuse Chrome scanning with model backends.**
   - `chrome.omp_relays` / `--cdp-port 9222` is strictly for **scanning** logged-in Instagram Saved or private YouTube playlist pages (`scan`, `sync`, and `--visual`). Offline stages (`download`, `capture`, `process`, `curate-projects`, `shortlist`, `review`, `graph`) do not need Chrome.
   - `--model-backend auto` (the default) already fails over `omp -> agy -> configured direct API keys`, and `agy` automatically fails over across profiles and Gemini/Claude model quota buckets. Never tell the user `agy` isn't supported as a fallback.

3. **Launch Chrome yourself when a scan needs it.**
   - Check `saved-sync doctor`.
   - If `chrome.omp_relays` is `0` and Chrome is not already running:
     - **OMP Browser Relay installed** (`~/.omp/browser-relay/installs.json` exists): launch Chrome in the background yourself:
       ```bash
       google-chrome --profile-directory=Default --no-first-run --no-default-browser-check >/dev/null 2>&1
       ```
       Wait 2–3 seconds and verify `saved-sync doctor` reports `omp_relays >= 1`.
     - **Standalone CDP profile** (`~/.local/share/ig-sync/chrome` exists, no OMP relay): launch Chrome in the background with a dedicated `--user-data-dir` (required by Chrome 136+ for remote debugging):
       ```bash
       google-chrome --user-data-dir="$HOME/.local/share/ig-sync/chrome" \
         --remote-debugging-address=127.0.0.1 --remote-debugging-port=9222 \
         --no-first-run --no-default-browser-check >/dev/null 2>&1
       ```
       Wait 2–3 seconds, verify `saved-sync doctor --cdp-port 9222`, and pass `--cdp-port 9222` to `scan`.
   - Close only the Chrome process you launched as soon as `scan` finishes.
   - Only ask the user to intervene if Instagram presents a login/CAPTCHA/verification prompt or Chrome fails to expose a relay/CDP endpoint after launch.

## Standard Pull Procedure

1. **Incremental scan:**
   ```bash
   saved-sync scan --collection '<COLLECTION_URL>' --new-only
   ```
   (Add `--cdp-port 9222` if using standalone Chrome CDP.) Stop the Chrome process you started immediately after `scan` returns.
2. **Download new items:**
   ```bash
   saved-sync download <NEW_POST_IDS...>
   ```
   (For YouTube playlists, use `saved-sync capture`.) Items returning `public_media_inaccessible` defer automatically for 24h; report them and continue with downloaded items.
3. **Process & extract:**
   ```bash
   saved-sync process --usage-run <RUN_NAME> <DOWNLOADED_POST_IDS...>
   ```
   If extraction succeeded but links failed or stayed unresolved, resume without re-extracting via `saved-sync process --links-only --usage-run <RUN_NAME>-links <POST_IDS...>` or `--retry-unresolved`.
4. **Curate projects & review findings:**
   ```bash
   saved-sync curate-projects --usage-run <RUN_NAME>-review <PROCESSED_POST_IDS...>
   saved-sync shortlist <PROCESSED_POST_IDS...>
   ```
   For reels with non-project findings (`tN`, `kN`), inspect `saved-sync review <POST_ID>` and admit genuinely reusable items (`--keep`) or leave promo/low-signal items (`--leave`).
5. **Report concisely:** newly scanned reels, downloaded vs deferred counts, admitted projects/techniques/knowledge, any unresolved/failed items, and updated counts from `saved-sync status`.
