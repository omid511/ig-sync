import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ig_analyze import MediaDownloadError, PublicMediaUnavailable, _download_video
from ig_enrich import _TERRA, extract, resolve_links
from ig_state import read_json, write_report
from ig_sync import KnowledgeGraph, run_batch


class RecoveryTest(TestCase):
    def test_bad_extraction_shape_retries_but_project_ideas_do_not_trigger_tool_roundup(self):
        evidence = {'caption': 'Here are five projects you can build to practice. Start by writing down scope.', 'frames': []}
        parsed = {'items': [], 'insights': [{'title': 'Scope the project', 'instruction': 'Write down scope.',
                  'evidence': {'id': 'C1'}}], 'knowledge': [], 'gaps': [],
                  'roundup': {'expected': 5, 'evidence': {'id': 'C1'}}}
        with patch('ig_enrich._omp', side_effect=[json.dumps(parsed | {'items': 'wrong'}), json.dumps(parsed)]) as model:
            result = extract(evidence, Path.cwd())
        self.assertEqual(model.call_count, 2)
        self.assertNotIn('roundup', result)
        self.assertEqual(result['insights'][0]['title'], 'Scope the project')

    def test_partial_search_keeps_verified_result_and_marks_only_other_for_retry(self):
        url = 'https://project.dev/'
        quote = 'Project creates scene previews from video clips without a cloud upload.'
        rows = [dict(index=0, status='verified', name='Project', url=url, source_url=url,
                     reason='Matches scene previews', source_quote=quote),
                dict(index=1, status='unresolved', name='Second', url=None, source_url=None,
                     reason='Search failed', source_quote=None)]
        events = [
            {'type': 'tool_execution_start', 'toolName': 'web_search'},
            {'type': 'tool_execution_end', 'toolName': 'web_search', 'isError': False,
             'result': {'content': [{'type': 'text', 'text': f'[1] Project\n{url}?utm_source=search\n{quote}'}]}},
            {'type': 'tool_execution_start', 'toolName': 'web_search'},
            {'type': 'tool_execution_end', 'toolName': 'web_search', 'isError': True},
            {'type': 'message_end', 'message': {'role': 'assistant', 'provider': 'openai-codex', 'model': _TERRA,
             'stopReason': 'stop', 'content': [{'type': 'text', 'text': json.dumps({'items': rows})}]}},
            {'type': 'agent_end'},
        ]
        with patch('ig_enrich._omp', return_value='\n'.join(map(json.dumps, events))) as model:
            links = resolve_links([{'name': 'Project', 'useful_for': 'Preview video scenes'},
                                   {'name': 'Second', 'useful_for': 'Other use'}], Path.cwd())
        self.assertEqual([(x['status'], x.get('url')) for x in links], [('verified', url), ('retryable', None)])
        self.assertEqual(links[0]['source_quote'], quote)
        model.assert_called_once()

    def test_cross_report_link_cache_reuses_recent_verified_link_without_search(self):
        from time import time

        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            prior = state / 'posts' / 'prior'
            prior.mkdir(parents=True)
            write_report(prior / 'report.json', {
                'id': 'prior', 'url': 'https://www.instagram.com/p/prior/',
                'analysis': {'items': [{'name': 'OrbUI', 'useful_for': 'React animated voice orbs for AI assistants',
                    'evidence': {'source': 'caption', 'quote': 'OrbUI voice orbs', 'frame': None}}],
                    'insights': [], 'knowledge': [], 'gaps': []},
                'links': [{'status': 'verified', 'name': 'OrbUI', 'url': 'https://orbui.dev/',
                           'source_url': 'https://orbui.dev/', 'reason': 'Official OrbUI site',
                           'source_quote': 'Motion-focused React component library for AI voice orbs.',
                           'via': 'search', 'checked_at': int(time())}],
            })
            fresh = state / 'posts' / 'fresh'
            fresh.mkdir(parents=True)
            write_report(fresh / 'evidence.json', {
                'id': 'fresh', 'url': 'https://www.instagram.com/p/fresh/', 'kind': 'video',
                'collection': None, 'speech_language': 'en', 'transcript': 'OrbUI', 'frames': [], 'media': {},
            })
            write_report(fresh / 'analysis.json', {
                'model': 'test', 'effort': 'low', 'extraction_revision': 7,
                'analysis': {'items': [{'name': 'OrbUI', 'useful_for': 'Animated voice orbs for AI chat assistants',
                    'evidence': {'source': 'transcript', 'quote': 'OrbUI', 'frame': None}}],
                    'insights': [], 'knowledge': [], 'gaps': []},
            })
            args = Namespace(command='process', ids=('fresh',), limit=1, after=None, plan=False,
                             refresh_project=None, links_only=True)
            with KnowledgeGraph(state) as graph, patch('ig_sync.resolve_links') as lookup, patch(
                'ig_sync._github_link', return_value=None
            ):
                result = run_batch(state, graph, args, None, [{'id': 'fresh'}], {})
            lookup.assert_not_called()
            self.assertEqual(len(result['processed']), 1)
            saved = read_json(fresh / 'report.json')
            self.assertEqual(saved['links'][0]['via'], 'cache')
            self.assertEqual(saved['links'][0]['url'], 'https://orbui.dev/')
            self.assertEqual(saved['links'][0]['source_quote'], 'Motion-focused React component library for AI voice orbs.')

    def test_lookup_repair_uses_completed_report_after_raw_cleanup(self):
        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            post = state / 'posts' / 'reel'
            post.mkdir(parents=True)
            report = {'id': 'reel', 'url': 'https://www.instagram.com/p/reel/', 'analysis': {
                'items': [{'name': name, 'useful_for': 'Generate diagrams', 'evidence': {
                    'source': 'caption', 'quote': f'{name} generates diagrams.', 'frame': None}}
                          for name in ('Project', 'Project (team/project)', 'Other')],
                'insights': [], 'gaps': [], 'roundup': {'expected': 3, 'identified': 3, 'status': 'complete'}}}
            verified = dict(status='verified', name='Project', url='https://github.com/team/project',
                            source_url='https://github.com/team/project', reason='Official repository')
            report['links'] = [verified, {'status': 'unresolved'}, {'status': 'unresolved'}]
            write_report(post / 'report.json', report)
            args = Namespace(command='process', retry_unresolved=True, ids=('reel',), limit=None,
                             after=None, plan=False, refresh_project=None)
            with KnowledgeGraph(state) as graph, patch('ig_sync._github_link', return_value=None), patch(
                'ig_sync.resolve_links', return_value=[verified, {'status': 'retryable', 'reason': 'Search failed'}]
            ) as resolve, patch('ig_sync.extract') as vision:
                output = run_batch(state, graph, args, None, [{'id': 'reel'}], {})
            self.assertEqual([x['name'] for x in resolve.call_args.args[0]], ['Project (team/project)', 'Other'])
            vision.assert_not_called()
            self.assertTrue(output['failed'][0]['retryable'])
            saved = read_json(post / 'report.json')
            self.assertEqual(saved['links'], [verified, verified | {'via': 'search', 'checked_at': saved['links'][1]['checked_at']},
                                             {'status': 'unresolved'}])
            self.assertEqual(saved['analysis']['roundup']['identified'], 2)

    def test_public_permalink_fallback_is_bounded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'video.mp4').write_bytes(b'video')
            attempted = []

            def run(args, *_args, **_kwargs):
                attempted.append(args[-1])
                if len(attempted) == 1:
                    raise PublicMediaUnavailable('empty public media')
                return json.dumps({'filepath': 'video.mp4'})

            with patch('ig_analyze._run', side_effect=run), patch('ig_analyze.sleep'):
                _download_video('https://www.instagram.com/p/reel/', root)
        self.assertEqual(attempted, ['https://www.instagram.com/p/reel/', 'https://www.instagram.com/reel/reel/'])

    def test_rate_limit_stops_other_downloads_and_survives_restart(self):
        with TemporaryDirectory() as tmp, patch('ig_sync.download_media', side_effect=MediaDownloadError(
            'rate_limited', 'yt-dlp download failed (HTTP 429)'
        )) as fetch:
            state = Path(tmp)
            posts = [{'id': ident, 'url': f'https://www.instagram.com/p/{ident}/'} for ident in ('one', 'two')]
            args = Namespace(command='download', ids=('one', 'two'), limit=None, after=None, plan=False,
                             refresh_project=None, retry_deferred=True)
            first = run_batch(state, None, args, None, posts, {})
            second = run_batch(state, None, args, None, posts, {})
            fetch.assert_called_once()
            self.assertEqual({row['id'] for row in first['deferred']}, {'one', 'two'})
            self.assertEqual({row['reason'] for row in second['deferred']}, {'rate_limited'})
            self.assertFalse(second['selected'])
