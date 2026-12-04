"""Read Instagram Saved through the OMP Chrome relay or explicit local Chrome CDP."""

from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.parse import urlsplit


_INSTAGRAM = "https://www.instagram.com"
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


def _requested_collection(explicit: str | None) -> str | None:
    if explicit is None:
        return None
    if (saved := _saved_url(explicit)) is None:
        raise RuntimeError("--collection must be a canonical HTTPS Instagram Saved view URL.")
    return saved


def _saved_pages(targets: list, requested: str | None):
    for target in targets:
        if not isinstance(target, dict) or target.get("type") != "page":
            continue
        saved = _saved_url(target.get("url"))
        target_id = target.get("id")
        if saved and (requested is None or saved == requested) and isinstance(target_id, str) and target_id:
            yield saved, target_id


def _cdp_and_collection(port: int, explicit: str | None) -> tuple[str, str, None]:
    if type(port) is not int or not 1 <= port <= 65535:
        raise RuntimeError("--cdp-port must be an integer from 1 to 65535.")
    requested = _requested_collection(explicit)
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
    matches = list(_saved_pages(targets, requested))
    if len(matches) == 1:
        return ws_url, matches[0][0], None
    if requested and not matches:
        return ws_url, requested, None
    raise RuntimeError("Open exactly one intended Instagram Saved view in Chrome, or pass its canonical URL with --collection.")


def _relay_and_collection(explicit: str | None) -> tuple[str, str, str | None]:
    requested = _requested_collection(explicit)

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

    relays = []
    matches = []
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
        relays.append(ws_url)
        matches.extend((ws_url, saved, target_id) for saved, target_id in _saved_pages(targets, requested))

    if not relays:
        raise RuntimeError("No official OMP Chrome relay found. Open Chrome with the OMP Browser Relay extension connected.")
    if len(matches) == 1:
        return matches[0]
    if requested and not matches and len(relays) == 1:
        return relays[0], requested, None
    if requested:
        raise RuntimeError("Cannot choose one Chrome Saved tab or relay for --collection. Leave only the intended Saved view open.")
    raise RuntimeError("Open exactly one Instagram Saved view in Chrome, or pass its canonical URL with --collection.")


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
    return { origin, path, rows, login: !!document.querySelector('input[type="password"]') };
})"""


class _EmptyGrid(RuntimeError):
    """A temporary Saved view did not populate."""


def _collect(call, session: str, saved: str, limit: int | None, *,
             videos_only: bool, scan_seconds: int) -> tuple[list[dict], str]:
    path = urlsplit(saved).path.rstrip("/")
    expression = f"{_GRID}({json.dumps(path)})"
    scroll = ("path => { if (location.origin === 'https://www.instagram.com' && "
              "location.pathname.replace(/\\/$/, '') === path) "
              "window.scrollTo(0, document.scrollingElement.scrollHeight); }")
    scroll = f"({scroll})({json.dumps(path)})"
    rows = {}
    seen = set()
    started = monotonic()
    deadline = started + scan_seconds
    wait_until = started + 15
    next_scroll = 0.0
    while monotonic() < (poll_until := min(wait_until, deadline)):
        try:
            response = call("Runtime.evaluate", {"expression": expression, "returnByValue": True}, session, until=poll_until)
        except TimeoutError:
            if monotonic() < poll_until:
                raise
            break
        if "exceptionDetails" in response:
            raise RuntimeError("Could not read the Instagram Saved grid. Reload the Saved view in Chrome.")
        grid = response["result"]["value"]
        if ((grid["origin"] == _INSTAGRAM and _AUTH_PATH.match(grid["path"]))
                or grid.get("login") and not grid.get("rows")):
            raise RuntimeError("Instagram needs login or verification. Complete it in Chrome and retry.")
        if (grid["origin"], grid["path"]) != (_INSTAGRAM, path):
            if grid["origin"] != "null" or grid["path"] != "blank":
                raise RuntimeError("Instagram redirected away from the requested Saved view. Open the intended view in Chrome and retry.")
        else:
            before = len(seen)
            for row in grid["rows"]:
                match = _POST_PATH.fullmatch(row["path"])
                if not match or match[2] in rows:
                    continue
                seen.add(match[2])
                kind = "video" if match[1] != "p" else row["kind"]
                if videos_only and kind != "video":
                    continue
                rows[match[2]] = {
                    "id": match[2], "url": _INSTAGRAM + row["path"].rstrip("/") + "/",
                    "kind": kind, "thumbnail": None if kind == "video" else _preview(row.get("thumbnail")),
                    "caption": row["caption"],
                }
                if len(rows) == limit:
                    return list(rows.values()), "limit"
            now = monotonic()
            if len(seen) != before:
                wait_until = now + 15
            if seen and next_scroll <= now < (scroll_until := min(wait_until, deadline)):
                try:
                    # Synthetic wheel input can stall on relay-owned background tabs.
                    call("Runtime.evaluate", {"expression": scroll, "returnByValue": True}, session, until=scroll_until)
                except TimeoutError:
                    if monotonic() < scroll_until:
                        raise
                    break
                next_scroll = monotonic() + 1.5
        if (remaining := min(wait_until, deadline) - monotonic()) > 0:
            sleep(min(0.5, remaining))
    if not seen:
        raise _EmptyGrid("No Saved posts were visible. Open a non-empty Saved collection in Chrome and retry.")
    return list(rows.values()), "timeout" if monotonic() >= deadline else "idle"


def collect_saved(collection: str | None, limit: int | None, *, videos_only: bool = False,
                  scan_seconds: int = 120, cdp_port: int | None = None) -> tuple[str, list[dict], str]:
    """Return canonical Saved URL, qualifying posts in grid order, and scan end reason.

    With no port, use the OMP Chrome relay. Otherwise use Chrome CDP at 127.0.0.1.
    Discovery, authentication, and browser failures raise RuntimeError.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise RuntimeError("The Saved candidate limit must be a positive integer.")
    standalone = cdp_port is not None
    transport = "local Chrome CDP" if standalone else "OMP Chrome relay"
    ws_url, saved, near_id = (_cdp_and_collection(cdp_port, collection) if cdp_port is not None
                              else _relay_and_collection(collection))
    try:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect
    except ImportError:
        raise RuntimeError("Install the project with its instagram extra to connect to Chrome.") from None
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

            # Instagram does not fetch its next grid page in a hidden tab.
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
                    if call("Page.navigate", {"url": saved}, session).get("errorText"):
                        raise RuntimeError("Chrome could not open the Instagram Saved view. Check the connection and retry.")
                    rows, scan_end = _collect(call, session, saved, limit, videos_only=videos_only,
                                              scan_seconds=max(0, deadline - monotonic()))
                    return saved, rows, scan_end
                except _EmptyGrid:
                    if attempt or deadline - monotonic() < 7:
                        raise
                finally:
                    if call("Target.closeTarget", {"targetId": target}).get("success") is not True:
                        raise RuntimeError("Could not close the temporary Chrome tab. Close it manually before retrying.")
                sleep(2)
    except (OSError, WebSocketException, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError(f"Could not complete the {transport} operation ({type(error).__name__}). Check the Chrome connection and retry.") from None
