import json
from argparse import Namespace
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ig_enrich import _github_link, _omp
from ig_model import ModelRun, ModelStop
from ig_state import read_json, write_report
from ig_sync import KnowledgeGraph, _shortlist, run_batch


def event_stream(*turns):
    messages = [dict(role='assistant', content=[{'type': 'text', 'text': 'answer'}],
                     stopReason='stop', usage={'input': 2, 'output': 3, 'cacheRead': 7,
                                              'cacheWrite': 0, 'cost': {'total': 0.02}}) | turn
                for turn in turns]
    return '\n'.join(json.dumps(event) for event in [
        *({'type': 'message_end', 'message': msg} for msg in messages), {'type': 'agent_end'},
    ])


class ModelBudgetTest(TestCase):
    def test_usage_counts_all_turns_and_enforces_one_persistent_budget(self):
        with TemporaryDirectory() as temporary, patch('ig_enrich.subprocess.run') as child:
            state = Path(temporary)
            child.return_value = CompletedProcess([], 0, event_stream({}, {}), '')
            run = ModelRun(state, 'repair', 1, 100, 1.0)
            self.assertEqual(_omp(state, 'test', 'low', 'private prompt', run=run, sources=('reel',)), 'answer')
            self.assertEqual(run.summary()['tokens'], 24)
            self.assertEqual(run.summary()['estimated_usd'], 0.04)
            self.assertNotIn('private prompt', run.path.read_text())
            reopened = ModelRun(state, 'repair', 1, 100, 1.0)
            with self.assertRaisesRegex(ModelStop, 'budget exhausted'):
                _omp(state, 'test', 'low', 'retry', run=reopened)
            child.assert_called_once()

    def test_quota_latches_even_with_no_metering(self):
        with TemporaryDirectory() as temporary, patch('ig_enrich.subprocess.run') as child:
            state = Path(temporary)
            child.return_value = CompletedProcess([], 1, event_stream({'usage': None,
                'stopReason': 'error', 'errorMessage': 'usage_limit_reached'}), '')
            run = ModelRun(state, 'repair', 16, 100, 1.0)
            for _ in range(2):
                with self.assertRaisesRegex(ModelStop, 'quota or rate limit'):
                    _omp(state, 'test', 'low', 'retry', run=run)
            self.assertEqual(run.summary()['unmetered_launches'], 1)
            child.assert_called_once()

    def test_unknown_usage_does_not_allow_another_launch(self):
        with TemporaryDirectory() as temporary, patch('ig_enrich.subprocess.run') as child:
            state = Path(temporary)
            child.return_value = CompletedProcess([], 0, event_stream({'usage': None}), '')
            run = ModelRun(state, 'repair', 16, 100, 1.0)
            for _ in range(2):
                with self.assertRaisesRegex(ModelStop, 'usage not reported'):
                    _omp(state, 'test', 'low', 'retry', run=run)
            child.assert_called_once()


class LookupResumeTest(TestCase):
    def test_packs_reels_then_reuses_successful_chunks_after_a_stop(self):
        with TemporaryDirectory() as temporary, patch('ig_sync.resolve_links') as lookup, patch('ig_sync.extract') as extract:
            state = Path(temporary)
            rows = []
            for i in range(5):
                ident = f'reel{i}'
                p = state / 'posts' / ident
                p.mkdir(parents=True)
                url = f'https://www.instagram.com/p/{ident}/'
                rows.append({'id': ident, 'url': url})
                write_report(p / 'evidence.json', {'id': ident, 'url': url, 'kind': 'video',
                    'collection': None, 'speech_language': 'en', 'transcript': '', 'media': {}})
                write_report(p / 'analysis.json', {'extraction_revision': 1, 'analysis': {
                    'items': [{'name': f'Project {i}', 'useful_for': 'Generate site diagrams',
                               'evidence': {'source': 'caption', 'quote': f'Project {i} generates diagrams.', 'frame': None}}],
                    'insights': [], 'knowledge': [], 'gaps': [],
                }})
            link = {'status': 'verified', 'name': 'Project', 'url': 'https://project.dev/',
                    'source_url': 'https://project.dev/', 'reason': 'First-party evidence'}
            lookup.side_effect = [[link] * 4, ModelStop('provider quota'), [link]]
            args = Namespace(command='process', ids=(), limit=5, after=None, plan=False,
                             refresh_project=None, links_only=True)
            with KnowledgeGraph(state) as graph:
                first = run_batch(state, graph, args, None, rows, {})
                self.assertEqual([x['id'] for x in first['processed']], [f'reel{i}' for i in range(4)])
                self.assertEqual([(x['id'], x['retryable']) for x in first['failed']], [('reel4', False)])
                self.assertEqual(first['processed'][0]['links']['verified'], 1)
                second = run_batch(state, graph, args, None, rows, {})
                self.assertEqual([x['id'] for x in second['processed']], ['reel4'])
                self.assertEqual([len(c.args[0]) for c in lookup.call_args_list], [4, 1, 1])
                self.assertEqual(read_json(state / 'posts/reel4/report.json')['extraction_revision'], 1)
                candidates = _shortlist(state, ['reel4'])['posts'][0]['findings']
                self.assertEqual(candidates[0]['verified_url'], link['url'])
                self.assertNotIn('generates diagrams.', json.dumps(candidates))
                extract.assert_not_called()

    def test_github_handle_requires_nonfork_and_matching_purpose(self):
        with patch('ig_enrich.build_opener') as opener:
            source = opener.return_value.open.return_value.__enter__.return_value
            repo = {'full_name': 'team/project', 'description': 'Generate interactive architecture diagrams',
                    'fork': False, 'archived': False}
            project = {'name': 'team/project', 'useful_for': repo['description']}
            source.read.return_value = json.dumps(repo)
            self.assertEqual(_github_link(project)['url'], 'https://github.com/team/project')
            self.assertIsNone(_github_link(project | {'useful_for': 'Plan monthly invoices'}))
            source.read.return_value = json.dumps(repo | {
                'description': 'Interactive diagrams', 'topics': ['architecture'],
            })
            self.assertEqual(_github_link(project | {'name': 'Project (team/project)'})['url'],
                             'https://github.com/team/project')
            # URL inside useful_for resolves directly without LLM search and preserves source_quote.
            source.read.return_value = json.dumps(repo)
            from_url = _github_link({
                'name': 'Project',
                'useful_for': 'Generate interactive architecture diagrams (github.com/team/project)',
            })
            self.assertEqual(from_url['url'], 'https://github.com/team/project')
            self.assertEqual(from_url['source_quote'], repo['description'])
            source.read.return_value = json.dumps(repo | {'fork': True})
            self.assertIsNone(_github_link(project))
