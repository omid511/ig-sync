"""Compact saved YouTube captions for extraction without changing source evidence."""

from collections.abc import Iterator


def _chunks(text: str, limit: int) -> Iterator[str]:
    start = 0
    while len(text) - start > limit:
        stop = start + limit
        # Captured captions have single spaces between words. Hard-cut only a word that cannot fit.
        space = text.rfind(' ', start, stop + 1)
        if space > start:
            yield text[start:space]
            start = space + 1
        else:
            yield text[start:stop]
            start = stop
    yield text[start:]


def _groups(segments, generated: bool, cap: int) -> Iterator[tuple[int, int, str]]:
    line = ''
    last_text, last_time = None, 0
    for segment in segments:
        seconds, text = segment['seconds'], segment['text']
        if generated and text == last_text and 0 <= seconds - last_time <= 2:
            continue
        last_text, last_time = text, seconds
        if line and 0 <= seconds - start <= 15 and len(line) + 1 + len(text) <= cap:
            line += ' ' + text
            end = seconds
            continue
        if line:
            yield start, end, line
        stamp = f'[{seconds}s] '
        limit = cap - len(stamp)
        if limit < 1:
            raise ValueError('max_chars must fit a caption timestamp and text')
        start = end = seconds
        if len(text) <= limit:
            line = stamp + text
        else:
            line = ''
            for chunk in _chunks(text, limit):
                yield seconds, seconds, stamp + chunk
    if line:
        yield start, end, line


def windows(segments, *, generated: bool, max_chars: int = 12000) -> Iterator[tuple[int, int, str]]:
    """Yield bounded transcripts from saved caption rows, in source order.

    Window bounds are the timestamps of the first and last contributing rows;
    saved captions have no duration field. Whitespace in rows is already normalized.
    """
    lines, size = [], 0
    for first, last, line in _groups(segments, generated, min(500, max_chars)):
        if lines and size + 1 + len(line) > max_chars:
            yield start, end, '\n'.join(lines)
            lines, size = [], 0
        if not lines:
            start = first
        size += bool(lines) + len(line)
        lines.append(line)
        end = last
    if lines:
        yield start, end, '\n'.join(lines)
