"""Read Instagram Saved and YouTube playlists through OMP Chrome relay or local CDP."""

from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit


_INSTAGRAM = "https://www.instagram.com"
_YOUTUBE = "https://www.youtube.com"
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_SAVED_PATH = re.compile(r"/[A-Za-z0-9_.]+/saved(?:/[A-Za-z0-9_-]+(?:/[0-9]+)?)?/?")
_POST_PATH = re.compile(r"/(?:[A-Za-z0-9_.]+/)?(p|reel|reels|tv)/([A-Za-z0-9_-]+)/?")
_AUTH_PATH = re.compile(r"/(?:accounts/(?:login|suspended|onetap)|challenge|checkpoint)(?:/|$)")


def _saved_url(url: str) -> str | None:
    if not isinstance(url, str) or not re.fullmatch(
        r"https://(?:www\.)?instagram\.com/[^\s?#]+(?:\?igsh(?:id)?=[A-Za-z0-9_=-]+)?", url
    ):
        return None
    path = urlsplit(url).path
    if not _SAVED_PATH.fullmatch(path) or path.split("/")[1] in {".", ".."}:
        return None
    return _INSTAGRAM + path.rstrip("/") + "/"


def playlist_url(value: str) -> str | None:
    """Return a canonical desktop YouTube playlist URL without share parameters."""
    if not isinstance(value, str) or not re.fullmatch(
        r"https://(?:www\.)?youtube\.com/playlist\?[^#\s\\]+(?:#[^\s\\]*)?", value
    ) or re.search(r"[\x00-\x1f\x7f]", value):
        return None
    lists = parse_qs(urlsplit(value).query, keep_blank_values=True).get("list", [])
    if len(lists) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", lists[0]):
        return None
    return f"{_YOUTUBE}/playlist?list={lists[0]}"


def _loopback_json(port: int, path: str):
    connection = HTTPConnection("127.0.0.1", port, timeout=1.5)
    try:
        connection.request("GET", path)
        with connection.getresponse() as response:
            if response.status == 200:
                return json.loads(response.read(1_048_576))
    except (OSError, HTTPException, ValueError):
        pass  # Never include debugger URLs or discovery payloads in errors.
    finally:
        connection.close()
    return None


def _requested_collection(explicit: str | None, *, youtube: bool = False) -> str | None:
    if explicit is None:
        return None
    normalize = playlist_url if youtube else _saved_url
    if (canonical := normalize(explicit)) is None:
        view = "YouTube playlist" if youtube else "Instagram Saved view"
        raise RuntimeError(f"--collection must be a canonical HTTPS {view} URL.")
    return canonical


def _saved_pages(targets: list, requested: str | None, *, youtube: bool = False):
    normalize = playlist_url if youtube else _saved_url
    for target in targets:
        if not isinstance(target, dict) or target.get("type") != "page":
            continue
        saved = normalize(target.get("url"))
        target_id = target.get("id")
        if saved and (requested is None or saved == requested) and isinstance(target_id, str) and target_id:
            yield saved, target_id


def _cdp_endpoint(port: int) -> tuple[str, list]:
    if type(port) is not int or not 1 <= port <= 65535:
        raise RuntimeError("--cdp-port must be an integer from 1 to 65535.")
    version = _loopback_json(port, "/json/version")
    # Chromium publishes the browser socket (not a page socket) in /json/version.
    prefix = f"ws://127.0.0.1:{port}/devtools/browser/"
    ws_url = version.get("webSocketDebuggerUrl") if isinstance(version, dict) else None
    product = version.get("Browser") if isinstance(version, dict) else None
    if (not isinstance(product, str) or not re.fullmatch(r"(?:Chrome|Chromium)/[0-9]+(?:\.[0-9]+)*", product)
            or not isinstance(ws_url, str) or not ws_url.startswith(prefix)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", ws_url[len(prefix):])):
        raise RuntimeError("No trusted Chrome CDP endpoint at the specified local port. Check Chrome's remote debugging settings.")
    targets = _loopback_json(port, "/json/list")
    if not isinstance(targets, list):
        raise RuntimeError("Could not list tabs at the specified local Chrome CDP port.")
    return ws_url, targets


def _cdp_and_collection(port: int, explicit: str | None, *, youtube: bool = False) -> tuple[str, str, None]:
    requested = _requested_collection(explicit, youtube=youtube)
    ws_url, targets = _cdp_endpoint(port)
    matches = list(_saved_pages(targets, requested, youtube=youtube))
    if len(matches) == 1:
        return ws_url, matches[0][0], None
    if requested and not matches:
        return ws_url, requested, None
    raise _ambiguous_collection(youtube, intended=True)


def _relay_endpoints():
    # https://github.com/can1357/oh-my-pi/tree/v19.2.0/packages/coding-agent/src/tools/browser/relay
    try:
        ports = sorted({
            int(match[1])
            for marker in (Path.home() / ".omp/browser-relay/endpoints").iterdir()
            if (match := re.fullmatch(r"[1-9][0-9]*-([1-9][0-9]{0,4})", marker.name))
            and int(match[1]) <= 65535
        })
    except OSError:
        ports = []

    for port in ports:
        version = _loopback_json(port, "/json/version")
        ws_url = f"ws://127.0.0.1:{port}/cdp"
        if not isinstance(version, dict) or not version.get("ompRelayVersion"):
            continue
        if version.get("webSocketDebuggerUrl") != ws_url or not _is_chrome(version.get("User-Agent")):
            continue
        targets = _loopback_json(port, "/json/list")
        if not isinstance(targets, list):
            continue
        yield ws_url, targets


def _relay_and_collection(explicit: str | None, *, youtube: bool = False) -> tuple[str, str, str | None]:
    requested = _requested_collection(explicit, youtube=youtube)
    relays = []
    matches = []
    for ws_url, targets in _relay_endpoints():
        relays.append(ws_url)
        matches.extend((ws_url, view, target_id)
                       for view, target_id in _saved_pages(targets, requested, youtube=youtube))

    if not relays:
        raise RuntimeError("No official OMP Chrome relay found. Open Chrome with the OMP Browser Relay extension connected.")
    if len(matches) == 1:
        return matches[0]
    if requested and not matches and len(relays) == 1:
        return relays[0], requested, None
    if requested:
        view = "playlist" if youtube else "Saved"
        raise RuntimeError(f"Cannot choose one Chrome {view} tab or relay for --collection. Leave only the intended {view} view open.")
    raise _ambiguous_collection(youtube)


def _ambiguous_collection(youtube: bool, *, intended: bool = False) -> RuntimeError:
    view = "YouTube playlist" if youtube else "Instagram Saved view"
    qualifier = " intended" if intended else ""
    return RuntimeError(f"Open exactly one{qualifier} {view} in Chrome, or pass its canonical URL with --collection.")


def _is_chrome(user_agent, *, chromium: bool = False) -> bool:
    return isinstance(user_agent, str) and (
        "Chrome/" in user_agent or chromium and "Chromium/" in user_agent
    ) and not re.search(
        r"\b(?:Edg\w*|OPR|Vivaldi|SamsungBrowser)/", user_agent
    ) and (chromium or "Chromium/" not in user_agent)


def _preview(value) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
        if url.scheme == "https" and url.netloc == url.hostname and url.hostname and url.hostname.endswith(
            (".cdninstagram.com", ".fbcdn.net")
        ):
            return value
    except ValueError:
        pass
    return None


# The route guard runs before reading the DOM, including after a redirect.
_GRID = r"""(expectedPath => {
    const { origin, pathname } = location;
    const path = pathname.replace(/\/$/, '');
    if (origin !== 'https://www.instagram.com' || path !== expectedPath)
        return { origin, path };
    const root = document.querySelector('main, [role="main"]') || document;
    const rows = [];
    for (const a of root.querySelectorAll('a[href]')) {
        if (!a.getClientRects().length || getComputedStyle(a).visibility !== 'visible') continue;
        const url = new URL(a.href);
        const post = /^\/(?:[A-Za-z0-9_.]+\/)?(p|reel|reels|tv)\/[A-Za-z0-9_-]+\/?$/.exec(url.pathname);
        if (url.origin !== origin || !post) continue;
        const img = a.querySelector('img');
        const labels = Array.from(a.querySelectorAll('svg, svg title'), node =>
            [node.getAttribute('aria-label'), node.getAttribute('title'), node.localName === 'title' && node.textContent]
                .filter(Boolean).join(' ')).join(' ');
        const kind = post[1] !== 'p' || a.querySelector('video') || /reel|video|clip/i.test(labels) ? 'video'
            : /carousel|multiple/i.test(labels) ? 'carousel' : 'image';
        rows.push({ path: url.pathname, kind, thumbnail: kind === 'video' ? null : img?.currentSrc || img?.src,
                    caption: img?.alt?.trim() || null });
    }
    const el = document.scrollingElement || document.documentElement;
    const scrollHeight = el ? el.scrollHeight : 0;
    const atBottom = el ? (el.scrollTop + el.clientHeight >= scrollHeight - 24) : false;
    const loading = !!root.querySelector('[role="progressbar"], [aria-label*="Loading" i], svg[aria-label*="Loading" i]');
    return { origin, path, rows, login: !!document.querySelector('input[type="password"]'),
             atBottom, scrollHeight, loading };
})"""


_PLAYLIST_ROUTE = r"""
    const url = new URL(location.href);
    const { origin, pathname: path } = url;
    const lists = url.searchParams.getAll('list');
    const onPlaylist = origin === 'https://www.youtube.com' && path === '/playlist'
        && lists.length === 1 && lists[0] === expectedList;
"""
_PLAYLIST = """(expectedList => {""" + _PLAYLIST_ROUTE + r"""
    if (!onPlaylist)
        return { origin, path, login: /^(accounts|consent)\.google\.com$/.test(url.hostname)
            || url.hostname === 'consent.youtube.com' || path.startsWith('/sorry/') };
    const rows = [];
    for (const a of document.querySelectorAll(
        'ytd-playlist-video-list-renderer #contents > ytd-playlist-video-renderer a#video-title[href]'
    )) {
        if (!URL.canParse(a.href)) continue;
        const video = new URL(a.href);
        const ids = video.searchParams.getAll('v');
        if (video.origin !== origin || video.pathname !== '/watch' || ids.length !== 1) continue;
        rows.push({ id: ids[0], caption: a.textContent.trim() || a.title.trim() || null });
    }
    const el = document.scrollingElement || document.documentElement;
    const scrollHeight = el ? el.scrollHeight : 0;
    const atBottom = el ? (el.scrollTop + el.clientHeight >= scrollHeight - 24) : false;
    const loading = !!document.querySelector('ytd-continuation-item-renderer tp-yt-paper-spinner[active], ytd-continuation-item-renderer #spinner[active]');
    return { origin, path, onPlaylist, rows, atBottom, scrollHeight, loading };
})"""


class _EmptyGrid(RuntimeError):
    """A temporary collection view did not populate."""


def _collect(call, session: str, saved: str, limit: int | None, *,
             videos_only: bool, scan_seconds: int, stop_ids: set[str] | frozenset[str] | None = None) -> tuple[list[dict], str]:
    path = urlsplit(saved).path.rstrip("/")
    expression = f"{_GRID}({json.dumps(path)})"
    scroll = (
        "path => {"
        " if (location.origin !== 'https://www.instagram.com' || location.pathname.replace(/\\/$/, '') !== path) return;"
        " const el = document.scrollingElement || document.documentElement;"
        " const maxY = Math.max(0, el.scrollHeight - el.clientHeight);"
        " if (el.scrollTop < maxY - 24) {"
        "  const step = Math.max(400, Math.round(el.clientHeight * 0.85));"
        "  window.scrollTo(0, Math.min(maxY, el.scrollTop + step));"
        " } else {"
        "  const nudge = Math.max(0, maxY - Math.round(el.clientHeight * 0.35));"
        "  if (nudge < maxY) window.scrollTo(0, nudge);"
        "  const root = document.querySelector('main, [role=\"main\"]') || document;"
        "  const links = root.querySelectorAll('a[href]');"
        "  const last = links[links.length - 1];"
        "  if (last && typeof last.scrollIntoView === 'function') last.scrollIntoView({ block: 'end' });"
        "  window.scrollTo(0, el.scrollHeight);"
        " }"
        "}"
    )
    scroll = f"({scroll})({json.dumps(path)})"
    def candidates(grid):
        if ((grid["origin"] == _INSTAGRAM and _AUTH_PATH.match(grid["path"]))
                or grid.get("login") and not grid.get("rows")):
            raise RuntimeError("Instagram needs login or verification. Complete it in Chrome and retry.")
        if (grid["origin"], grid["path"]) != (_INSTAGRAM, path):
            if (grid["origin"], grid["path"]) == ("null", "blank"):
                return None
            raise RuntimeError("Instagram redirected away from the requested Saved view. Open the intended view in Chrome and retry.")
        return grid["rows"]

    def normalize(row):
        match = _POST_PATH.fullmatch(row["path"])
        if not match:
            return None, None
        kind = "video" if match[1] != "p" else row["kind"]
        if videos_only and kind != "video":
            return match[2], None
        return match[2], {
            "id": match[2], "url": _INSTAGRAM + row["path"].rstrip("/") + "/",
            "kind": kind, "thumbnail": None if kind == "video" else _preview(row.get("thumbnail")),
            "caption": row["caption"],
        }

    return _scan(call, session, limit, scan_seconds, expression, scroll, candidates, normalize,
                 "Could not read the Instagram Saved grid. Reload the Saved view in Chrome.",
                 "No Saved posts were visible. Open a non-empty Saved collection in Chrome and retry.",
                 stop_ids=stop_ids)


def _collect_playlist(call, session, playlist, limit, *, scan_seconds, stop_ids: set[str] | frozenset[str] | None = None):
    expected = json.dumps(playlist.split("=", 1)[1])
    expression = f"{_PLAYLIST}({expected})"
    scroll = ("(expectedList => {" + _PLAYLIST_ROUTE +
              "if (onPlaylist) {"
              " const el = document.scrollingElement || document.documentElement;"
              " const maxY = Math.max(0, el.scrollHeight - el.clientHeight);"
              " if (el.scrollTop < maxY - 24) {"
              "  const step = Math.max(400, Math.round(el.clientHeight * 0.85));"
              "  window.scrollTo(0, Math.min(maxY, el.scrollTop + step));"
              " } else {"
              "  window.scrollTo(0, el.scrollHeight);"
              " }"
              "}"
              f"}})({expected})")

    def candidates(grid):
        if grid.get("onPlaylist"):
            return grid["rows"]
        if (grid["origin"], grid["path"]) == ("null", "blank"):
            return None
        if grid.get("login"):
            raise RuntimeError("YouTube needs login, consent, or verification. Complete it in Chrome and retry.")
        raise RuntimeError("YouTube redirected away from the requested playlist. Open the intended playlist in Chrome and retry.")

    def normalize(row):
        video_id = row["id"]
        if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(video_id):
            return None, None
        caption = row.get("caption")
        key = f"yt:{video_id}"
        return key, {"id": key, "url": f"{_YOUTUBE}/watch?v={video_id}", "kind": "youtube",
                     "caption": (caption.strip() or None) if isinstance(caption, str) else None}

    return _scan(call, session, limit, scan_seconds, expression, scroll, candidates, normalize,
                 "Could not read the YouTube playlist. Reload the playlist in Chrome.",
                 "No playable entries were visible. Check that the YouTube playlist is non-empty and accessible in Chrome.",
                 stop_ids=stop_ids)


def _scan(call, session, limit, scan_seconds, expression, scroll, candidates, normalize, read_error, empty_error, *,
          stop_ids: set[str] | frozenset[str] | None = None, known_streak_limit: int = 6):
    rows = {}
    seen = set()
    started = monotonic()
    deadline = started + scan_seconds
    wait_until = started + 15
    last_activity = started
    last_height = None
    bottom_stalls = 0
    known_streak = 0
    next_scroll = 0.0
    while monotonic() < (poll_until := min(wait_until, deadline)):
        try:
            response = call("Runtime.evaluate", {"expression": expression, "returnByValue": True}, session, until=poll_until)
        except TimeoutError:
            if monotonic() < poll_until:
                raise
            break
        if "exceptionDetails" in response:
            raise RuntimeError(read_error)
        payload = response["result"]["value"]
        visible = candidates(payload)
        if visible is not None:
            before = len(seen)
            for entry in visible:
                key, row = normalize(entry)
                if key is None:
                    continue
                is_new = key not in seen
                seen.add(key)
                if is_new and stop_ids is not None:
                    if key in stop_ids:
                        known_streak += 1
                    else:
                        known_streak = 0
                if row is not None and key not in rows:
                    rows[key] = row
                    if len(rows) == limit:
                        return list(rows.values()), "limit"
                if is_new and stop_ids is not None and known_streak >= known_streak_limit:
                    return list(rows.values()), "known"
            now = monotonic()
            at_bottom = payload.get("atBottom") if isinstance(payload, dict) else None
            scroll_height = payload.get("scrollHeight") if isinstance(payload, dict) else None
            loading = bool(payload.get("loading")) if isinstance(payload, dict) else False
            if len(seen) != before:
                last_activity = now
                wait_until = now + 15
                bottom_stalls = 0
            if isinstance(scroll_height, (int, float)) and (last_height is None or scroll_height > last_height):
                last_height = scroll_height
                last_activity = now
                bottom_stalls = 0
            if seen and at_bottom is True and not loading and bottom_stalls >= 2 and (now - last_activity) >= 4.0:
                return list(rows.values()), "idle"
            if seen and next_scroll <= now < (scroll_until := min(wait_until, deadline)):
                try:
                    # Synthetic wheel input can stall on relay-owned background tabs.
                    call("Runtime.evaluate", {"expression": scroll, "returnByValue": True}, session, until=scroll_until)
                except TimeoutError:
                    if monotonic() < scroll_until:
                        raise
                    break
                if at_bottom is True and not loading:
                    bottom_stalls += 1
                else:
                    bottom_stalls = 0
                interval = 0.7 if at_bottom is False else 1.5
                next_scroll = monotonic() + interval
        if (remaining := min(wait_until, deadline) - monotonic()) > 0:
            sleep(min(0.5, remaining))
    if not seen:
        raise _EmptyGrid(empty_error)
    return list(rows.values()), "timeout" if monotonic() >= deadline else "idle"


def collect_saved(collection: str | None, limit: int | None, *, videos_only: bool = False,
                  scan_seconds: int = 120, cdp_port: int | None = None,
                  stop_ids: set[str] | frozenset[str] | None = None) -> tuple[str, list[dict], str]:
    """Return canonical Saved URL, qualifying posts in grid order, and scan end reason.

    With no port, use the OMP Chrome relay. Otherwise use Chrome CDP at 127.0.0.1.
    Discovery, authentication, and browser failures raise RuntimeError.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise RuntimeError("The Saved candidate limit must be a positive integer.")
    endpoint = (_cdp_and_collection(cdp_port, collection) if cdp_port is not None
                else _relay_and_collection(collection))

    def scan(call, session, saved, limit, *, scan_seconds):
        return _collect(call, session, saved, limit, videos_only=videos_only, scan_seconds=scan_seconds,
                        stop_ids=stop_ids)

    return _temporary_scan(endpoint, limit, scan_seconds, cdp_port is not None, scan, "Instagram Saved view")


def collect_playlist(collection: str | None, limit: int | None, *, scan_seconds: int = 120,
                     cdp_port: int | None = None,
                     stop_ids: set[str] | frozenset[str] | None = None) -> tuple[str, list[dict], str]:
    """Return canonical playlist URL, visible videos in playlist order, and scan end reason."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise RuntimeError("The playlist candidate limit must be a positive integer.")
    endpoint = (_cdp_and_collection(cdp_port, collection, youtube=True) if cdp_port is not None
                else _relay_and_collection(collection, youtube=True))

    def scan(call, session, playlist, limit, *, scan_seconds):
        return _collect_playlist(call, session, playlist, limit, scan_seconds=scan_seconds, stop_ids=stop_ids)

    return _temporary_scan(endpoint, limit, scan_seconds, cdp_port is not None, scan, "YouTube playlist")


def _temporary_scan(endpoint, limit, scan_seconds, standalone, scan, view):
    ws_url, collection, near_id = endpoint
    transport = "local Chrome CDP" if standalone else "OMP Chrome relay"
    try:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect
    except ImportError:
        raise RuntimeError("Install the project's browser dependency (websockets) to connect to Chrome.") from None
    try:
        with connect(ws_url, proxy=None, open_timeout=4, close_timeout=1) as ws:
            sequence = 0

            def call(method, params, session=None, *, until=None):
                nonlocal sequence
                sequence += 1
                command = {"id": sequence, "method": method, "params": params}
                if session:
                    command["sessionId"] = session
                ws.send(json.dumps(command))
                deadline = min(monotonic() + 12, until) if until is not None else monotonic() + 12
                while (remaining := deadline - monotonic()) > 0:
                    response = json.loads(ws.recv(timeout=remaining))
                    if response.get("id") == sequence:
                        if "error" in response:
                            raise RuntimeError(f"The {transport} rejected {method}. Check the Chrome connection and retry.")
                        return response["result"]
                raise TimeoutError

            # Background tabs may not fetch more rows.
            create = {"url": "about:blank", "background": limit == 1}
            if not standalone and near_id:
                create["nearTargetId"] = near_id
            deadline = monotonic() + scan_seconds
            for attempt in range(2):
                target = call("Target.createTarget", create)["targetId"]
                try:
                    session = call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
                    browser = call("Runtime.evaluate", {
                        "expression": "navigator.brave ? '' : navigator.userAgent", "returnByValue": True,
                    }, session)["result"].get("value")
                    if not _is_chrome(browser, chromium=standalone):
                        raise RuntimeError(f"The {transport} opened the temporary tab outside the supported Chrome browser.")
                    if call("Page.navigate", {"url": collection}, session).get("errorText"):
                        raise RuntimeError(f"Chrome could not open the {view}. Check the connection and retry.")
                    rows, scan_end = scan(call, session, collection, limit,
                                          scan_seconds=max(0, deadline - monotonic()))
                    return collection, rows, scan_end
                except _EmptyGrid:
                    if attempt or deadline - monotonic() < 7:
                        raise
                finally:
                    if call("Target.closeTarget", {"targetId": target}).get("success") is not True:
                        raise RuntimeError("Could not close the temporary Chrome tab. Close it manually before retrying.")
                sleep(2)
    except (OSError, WebSocketException, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError(f"Could not complete the {transport} operation ({type(error).__name__}). Check the Chrome connection and retry.") from None
