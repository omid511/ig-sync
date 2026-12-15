"""Capture a single decoded YouTube frame through a dedicated Chrome tab."""

from base64 import b64decode
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import ig_chrome
from yt_capture import _VIDEO_ID, _WATCH_URL

_MAX_SECONDS = 24 * 60 * 60
_CAPTURE_SECONDS = 18
# Stay below the transport's 1 MiB WebSocket message limit, including JSON overhead.
_MAX_JPEG = 600 * 1024
_UNAVAILABLE = "YouTube frame unavailable at the requested time."

_READ_FRAME = r"""((id, seconds, maxEncoded) => {
    const url = new URL(location.href);
    if (url.href === 'about:blank') return null;
    if (url.origin !== 'https://www.youtube.com' || url.pathname !== '/watch' ||
        url.searchParams.getAll('v').length !== 1 || url.searchParams.get('v') !== id) return false;

    const visible = node => {
        const box = node.getBoundingClientRect();
        return box.width > 0 && box.height > 0 && box.right > 0 && box.bottom > 0 &&
            box.left < innerWidth && box.top < innerHeight &&
            node.checkVisibility({opacityProperty: true, visibilityProperty: true});
    };
    const player = document.querySelector('#movie_player');
    if (player?.matches('.ad-showing, .ad-interrupting') ||
        Array.from(document.querySelectorAll(
            '.ytp-error, .ytp-ad-player-overlay, ytd-consent-bump-v2-lightbox, tp-yt-paper-dialog[opened]'
        )).some(visible)) return false;

    const video = player?.querySelector('video.html5-main-video');
    if (!video) return null;
    if (video.error) return false;
    const state = player.getPlayerState?.();
    if (player.getVideoData?.()?.video_id !== id || (state !== 1 && state !== 2) ||
        !visible(video) || video.seeking || video.readyState < 2 || !video.videoWidth || !video.videoHeight ||
        !Number.isFinite(video.currentTime) || Math.abs(video.currentTime - seconds) > 3) return null;
    const quality = video.getVideoPlaybackQuality();
    if (quality.totalVideoFrames <= quality.droppedVideoFrames) return null;
    if (!video.paused) {
        video.pause();
        return null;
    }

    // Sampling the decoded video directly excludes page chrome, controls and overlays.
    const time = video.currentTime;
    const scale = Math.min(1, 960 / video.videoWidth, 540 / video.videoHeight);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    const encoded = canvas.toDataURL('image/jpeg', 0.8);
    const prefix = 'data:image/jpeg;base64,';
    if (!encoded.startsWith(prefix) || encoded.length - prefix.length > maxEncoded) return false;
    return {time, jpeg: encoded.slice(prefix.length)};
})"""


def _read_frame(call, session, _url, _limit, *, scan_seconds, video_id, seconds):
    deadline = monotonic() + scan_seconds
    expression = f"{_READ_FRAME}({json.dumps(video_id)}, {seconds}, {4 * (_MAX_JPEG // 3)})"
    while monotonic() < deadline:
        response = call("Runtime.evaluate", {"expression": expression, "returnByValue": True},
                        session, until=deadline)
        frame = response["result"].get("value")
        if monotonic() >= deadline or frame is False or "exceptionDetails" in response:
            break
        if isinstance(frame, dict):
            time, encoded = frame.get("time"), frame.get("jpeg")
            if (type(time) in (float, int) and time >= 0 and abs(time - seconds) <= 3
                    and isinstance(encoded, str) and len(encoded) <= 4 * (_MAX_JPEG // 3)):
                image = b64decode(encoded, validate=True)
                if image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"):
                    return (round(time), image), "captured"
            break
        sleep(max(0, min(0.2, deadline - monotonic())))
    raise RuntimeError(_UNAVAILABLE)


def capture_frame(url: str, seconds: int, path: Path, *, cdp_port: int | None = None) -> int:
    """Write a JPEG to a caller-owned temporary path and return its observed playhead."""
    if (not isinstance(url, str) or not url.startswith(_WATCH_URL)
            or not _VIDEO_ID.fullmatch(url[len(_WATCH_URL):])):
        raise RuntimeError("Frame capture requires a canonical HTTPS YouTube watch URL.")
    if type(seconds) is not int or not 0 <= seconds <= _MAX_SECONDS:
        raise RuntimeError(f"Frame time must be an integer from 0 to {_MAX_SECONDS} seconds.")
    try:
        standalone = cdp_port is not None
        if standalone:
            ws_url, _ = ig_chrome._cdp_endpoint(cdp_port)
        else:
            relays = [url for url, _ in ig_chrome._relay_endpoints()]
            if len(relays) != 1:
                raise RuntimeError("Use one OMP Chrome relay or set --cdp-port for visual checks.")
            ws_url, = relays
        endpoint = ws_url, f"{url}&t={seconds}s", None
        scan = partial(_read_frame, video_id=url[len(_WATCH_URL):], seconds=seconds)
        _, (observed, image), _ = ig_chrome._temporary_scan(
            endpoint, None, _CAPTURE_SECONDS, standalone, scan, "YouTube watch page",
        )
        # Publish only after successful capture and tab cleanup, without partial writes.
        with TemporaryDirectory(dir=path.parent) as staging:
            jpeg = Path(staging) / "frame.jpg"
            jpeg.write_bytes(image)
            jpeg.replace(path)
        return observed
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError(_UNAVAILABLE) from None
