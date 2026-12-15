"""Extract across the full YouTube caption track, checkpointing successful windows."""

from hashlib import sha256
from pathlib import Path

from ig_enrich import _TERRA, _project_name, extract
from ig_state import read_json, write_report
from yt_windows import windows

_WINDOW_CHARS = 15_000
_FOLLOWUP_LIMIT = 2


def extract_youtube(evidence: dict, directory: Path, model: str, effort: str, *, run, revision: int,
                    visual: bool = False, cdp_port: int | None = None) -> dict:
    segments = evidence['segments']
    generated = evidence['media'].get('generated') is True
    sections = list(windows(segments, generated=generated, max_chars=_WINDOW_CHARS))
    if not sections:
        raise ValueError('saved YouTube caption track is empty')
    path = directory / 'analysis-sections.json'
    digest = sha256()
    for _, _, text in sections:
        digest.update(text.encode())
        digest.update(b'\n')
    key = [revision, getattr(run, 'backend', 'omp'), model, effort, digest.hexdigest()]
    saved = read_json(path) if path.is_file() else {}
    if saved.get('key') != key:
        saved = {'key': key, 'sections': [], 'followups': {}}
    results = saved['sections']
    if len(results) > len(sections):
        raise ValueError('caption section checkpoint does not match the saved track')
    for _, _, text in sections[len(results):]:
        results.append(extract({**evidence, 'transcript': text, 'partial_source': len(sections) > 1},
                               directory, model, effort, run=run, youtube_check=True))
        write_report(path, saved)

    checks, recovered = [], []
    attempted = 0
    for index, result in enumerate(results):
        if (check := result['check']) is None:
            continue
        seconds, question = check['seconds'], check['question']
        row = dict(check)
        checks.append(row)
        if check['mode'] == 'frame' and not visual:
            row['status'] = 'visual_disabled'
            continue
        if attempted == _FOLLOWUP_LIMIT:
            row['status'] = 'check_limit'
            continue
        frame_index = attempted
        attempted += 1
        checkpoint = saved['followups'].setdefault(str(index), {})
        frames = []
        if check['mode'] == 'frame':
            from yt_frames import capture_frame

            name = f'frame-{frame_index}.jpg'
            frame = directory / name
            if not checkpoint.get('frame') or not frame.is_file() or frame.is_symlink():
                try:
                    actual = capture_frame(evidence['url'], seconds, frame, cdp_port=cdp_port)
                except (OSError, RuntimeError):
                    row['status'] = 'frame_unavailable'
                    continue
                checkpoint.update(frame={'file': name, 'seconds': actual})
                checkpoint.pop('result', None)
                write_report(path, saved)
            frames.append(checkpoint['frame'])
            row['frame'] = checkpoint['frame']
        if 'result' not in checkpoint:
            radius = 30 if frames else 90
            nearby = (segment for segment in segments if seconds - radius <= segment['seconds'] <= seconds + radius)
            context = next(windows(nearby, generated=generated, max_chars=_WINDOW_CHARS), (0, 0, ''))[2]
            followup = extract({**evidence, 'transcript': context, 'frames': frames, 'partial_source': True},
                               directory, f'openai-codex/{_TERRA}', 'low', run=run, focus=question)
            for group in ('items', 'insights', 'knowledge'):
                for finding in followup[group]:
                    if finding['evidence']['source'] == 'frame':
                        finding['evidence']['frame'] = frame_index
            checkpoint['result'] = followup
            write_report(path, saved)
        followup = checkpoint['result']
        recovered.append(followup)
        row['status'] = ('finding_recovered' if any(followup[group] for group in ('items', 'insights', 'knowledge'))
                         else 'unresolved')

    merged = {'items': [], 'insights': [], 'knowledge': [], 'gaps': [],
              'caption_coverage': {'sections_processed': len(sections), 'focused_checks': checks}}
    if len(results) == 1 and 'roundup' in results[0]:
        merged['roundup'] = results[0]['roundup']
    findings = [*results, *recovered]
    fields = {'items': 'name', 'insights': 'instruction', 'knowledge': 'detail'}

    for group, field in fields.items():
        seen = set()
        for result in findings:
            for row in result[group]:
                identity = _project_name(row[field]) if group == 'items' else ' '.join(row[field].split())
                if identity not in seen:
                    seen.add(identity)
                    merged[group].append(row)
    merged['gaps'] = list(dict.fromkeys(gap for result in findings for gap in result['gaps']))
    merged['gaps'].extend(f"[{row['seconds']}s] {row['question']} ({row['status']})"
                          for row in checks if row['status'] != 'finding_recovered')
    return merged
