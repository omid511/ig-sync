import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ig_model import ModelStop
from ig_state import read_json, write_report
from ig_sync import main


class ProjectGateTest(TestCase):
    url = 'https://github.com/original/project'
    quote = 'Project creates scene previews from video clips without a cloud upload.'

    def setUp(self):
        trial = TemporaryDirectory()
        self.addCleanup(trial.cleanup)
        self.state = Path(trial.name)
        post = self.state / 'posts' / 'reel'
        post.mkdir(parents=True)
        write_report(post / 'report.json', {
            'id': 'reel', 'url': 'https://www.instagram.com/p/reel/',
            'analysis': {'items': [{'name': 'Project', 'useful_for': 'Reel-only claim about automatic editing',
                'evidence': {'source': 'caption', 'quote': 'Reel-only claim about automatic editing', 'frame': None}}],
                'insights': [], 'knowledge': [], 'gaps': []},
            'links': [{'status': 'verified', 'name': 'Project', 'url': self.url,
                       'source_url': self.url, 'reason': 'Verified repository'}],
        })

    def cli(self, *args, code=0):
        stdout = io.StringIO()
        with patch('sys.argv', ['ig-sync', '--state', str(self.state), *args]), redirect_stdout(stdout):
            self.assertEqual(main(), code, stdout.getvalue())
        return json.loads(stdout.getvalue())

    def inspection(self, url):
        evidence = {'url': url, 'quote': self.quote}
        return '\n'.join(map(json.dumps, [
            {'type': 'tool_execution_start', 'toolName': 'web_search'},
            {'type': 'tool_execution_end', 'toolName': 'web_search', 'isError': False,
             'result': {'content': [{'type': 'text', 'text': f'[1] Project\n{url}\n{self.quote}'}]}},
            {'type': 'message_end', 'message': {'role': 'assistant', 'provider': 'openai-codex',
             'model': 'gpt-6.1-terra', 'stopReason': 'stop', 'content': [{'type': 'text', 'text':
             json.dumps({'items': [{'index': 0, 'evidence': [evidence]}]})}]}},
            {'type': 'agent_end'},
        ]))

    def test_graph_uses_official_capability_and_not_the_reel(self):
        self.cli('review', 'reel', '--keep', 'p1', '--why', 'Sounds good from the Reel', code=2)
        verdict = {'index': 0, 'status': 'keep', 'reason': 'Useful when preparing local demo clips.',
                   'capability': 'Preview video scenes locally without uploading the clips.', 'priority': 4}
        answer = json.dumps({'items': [verdict]})
        with patch('ig_project._omp', side_effect=[self.inspection(self.url), answer]) as model:
            self.assertEqual(self.cli('curate-projects', 'reel')['decisions'][0]['status'], 'keep')
            first, second = model.call_args_list
            self.assertTrue(first.kwargs['search'])
            self.assertFalse(second.kwargs.get('search', False))
            self.assertEqual(second.args[1:3], ('openai-codex/gpt-6.1-terra', 'low'))
            self.assertIn(self.quote, second.args[3])
            self.assertNotIn('Reel-only claim', second.args[3])
            self.assertEqual(self.cli('curate-projects', 'reel')['decisions'], [])
            self.assertEqual(model.call_count, 2)
        detail = self.cli('graph', 'find', 'Project')['matches'][0]['detail']
        self.assertEqual(detail, verdict['capability'])
        review = self.cli('review', 'reel')['findings'][0]
        self.assertEqual(review['detail'], 'Reel-only claim about automatic editing')
        self.assertEqual(review['project_gate']['evidence'][0]['url'], self.url)

    def test_another_repository_cannot_turn_pending_into_a_rejection(self):
        with patch('ig_project._omp', return_value=self.inspection('https://github.com/someone/other')) as model:
            result = self.cli('curate-projects', 'reel')
            self.assertEqual(result['decisions'][0]['status'], 'pending')
            self.assertEqual(result['pending'], [self.url])
            model.assert_called_once()
        self.assertEqual(self.cli('graph', 'stats')['projects'], 0)

    def test_gate_failure_preserves_inspection_for_retry(self):
        with patch('ig_project._omp', side_effect=[self.inspection(self.url), ModelStop('provider quota')]):
            result = self.cli('curate-projects', 'reel', code=1)
            self.assertFalse(result['failed'][0]['retryable'])
        with patch('ig_project._omp', return_value=json.dumps({'items': [
                {'index': 0, 'status': 'leave', 'reason': 'Documented workflow is out of scope.',
                 'capability': None, 'priority': None}
        ]})) as model:
            self.assertEqual(self.cli('curate-projects', 'reel')['decisions'][0]['status'], 'leave')
            model.assert_called_once()
            self.assertEqual(model.call_args.kwargs['stage'], 'project_gate')
        self.assertEqual(self.cli('graph', 'stats')['projects'], 0)

    def test_verified_homepage_reuses_feature_page_decision(self):
        path = self.state / 'posts' / 'reel' / 'report.json'
        report = read_json(path)
        feature = 'https://project.dev/features'
        report['links'][0].update(url=feature, source_url=feature)
        write_report(path, report)
        verdict = {'index': 0, 'status': 'keep', 'reason': 'Useful when preparing demos.',
                   'capability': 'Preview video scenes.', 'priority': 3}
        with patch('ig_project._omp', side_effect=[self.inspection(feature), json.dumps({'items': [verdict]})]) as model:
            self.cli('curate-projects', 'reel')
            alias = self.state / 'posts' / 'alias'
            alias.mkdir()
            report.update(id='alias', url='https://www.instagram.com/p/alias/')
            report['links'][0].update(url='https://project.dev/', source_url='https://project.dev/')
            write_report(alias / 'report.json', report)
            decision = self.cli('curate-projects', 'reel', 'alias')['decisions'][0]
            self.assertTrue(decision['reused'])
            self.assertEqual(model.call_count, 2)
        # A later invocation with only a new Reel can reuse the saved verdict by official identity.
        third = self.state / 'posts' / 'third'
        third.mkdir()
        report.update(id='third', url='https://www.instagram.com/p/third/')
        write_report(third / 'report.json', report)
        with patch('ig_project._omp') as model:
            self.assertTrue(self.cli('curate-projects', 'third')['decisions'][0]['reused'])
            model.assert_not_called()
        hits = self.cli('graph', 'find', 'Project')['matches']
        self.assertEqual(len(hits), 1)
        self.assertEqual({source['id'] for source in hits[0]['sources']}, {'reel', 'alias', 'third'})

    def test_capacity_is_ranked_not_awarded_in_reel_order(self):
        path = self.state / 'posts' / 'reel' / 'report.json'
        report = read_json(path)
        items, links, facts, verdicts = [], [], [], []
        for index, priority in enumerate((1, 4, 2, 5)):
            name, url = f'Project {index}', f'https://project-{index}.dev/'
            items.append(report['analysis']['items'][0] | {'name': name})
            links.append(report['links'][0] | {'name': name, 'url': url, 'source_url': url})
            facts.append([{'url': url, 'quote': self.quote}])
            verdicts.append({'index': index, 'status': 'keep', 'reason': f'Useful for demo workflow {index}.',
                             'capability': 'Preview video scenes.', 'priority': priority})
        report['analysis']['items'], report['links'] = items, links
        write_report(path, report)
        with patch('ig_sync.inspect_projects', return_value=facts), patch(
                'ig_project._omp', return_value=json.dumps({'items': verdicts})):
            result = self.cli('curate-projects', 'reel')
        self.assertEqual({row['finding']: row['status'] for row in result['admissions']}, {
            'p1': 'capacity_limited', 'p2': 'admitted', 'p3': 'admitted', 'p4': 'admitted',
        })
        self.assertEqual(self.cli('review', 'reel')['findings'][0]['status'], 'capacity_limited')
        self.assertEqual(self.cli('graph', 'stats')['projects'], 3)
        self.assertNotIn('Project 0', [row['label'] for row in self.cli('graph', 'find', 'Project')['matches']])

    def test_dense_roundup_admits_high_priority_projects_beyond_three(self):
        path = self.state / 'posts' / 'reel' / 'report.json'
        report = read_json(path)
        items, links, facts, verdicts = [], [], [], []
        for index, priority in enumerate((4, 3, 5, 3, 4, 2)):
            name, url = f'Toolkit {index}', f'https://toolkit-{index}.dev/'
            items.append(report['analysis']['items'][0] | {'name': name})
            links.append(report['links'][0] | {'name': name, 'url': url, 'source_url': url})
            facts.append([{'url': url, 'quote': self.quote}])
            verdicts.append({'index': index, 'status': 'keep', 'reason': f'Strong toolkit reference {index}.',
                             'capability': 'Build motion scenes.', 'priority': priority})
        report['analysis']['items'], report['links'] = items, links
        write_report(path, report)
        with patch('ig_sync.inspect_projects', side_effect=[facts[:4], facts[4:]]), patch(
                'ig_project._omp', side_effect=[
                    json.dumps({'items': verdicts[:4]}),
                    json.dumps({'items': [{**v, 'index': i} for i, v in enumerate(verdicts[4:])]}),
                ]):
            self.cli('curate-projects', 'reel')
            result = self.cli('curate-projects', 'reel')
        self.assertEqual({row['finding']: row['status'] for row in result['admissions']}, {
            'p1': 'admitted', 'p2': 'admitted', 'p3': 'admitted',
            'p4': 'admitted', 'p5': 'admitted', 'p6': 'capacity_limited',
        })
        self.assertEqual(self.cli('graph', 'stats')['projects'], 5)

    def test_verified_source_quote_skips_redundant_inspection_search(self):
        path = self.state / 'posts' / 'reel' / 'report.json'
        report = read_json(path)
        report['links'][0]['source_quote'] = self.quote
        write_report(path, report)
        verdict = {'index': 0, 'status': 'keep', 'reason': 'Useful for local demo clips.',
                   'capability': 'Preview video scenes locally.', 'priority': 4}
        with patch('ig_project._omp', return_value=json.dumps({'items': [verdict]})) as model:
            result = self.cli('curate-projects', 'reel')
            self.assertEqual(result['decisions'][0]['status'], 'keep')
            model.assert_called_once()
            self.assertFalse(model.call_args.kwargs.get('search', False))
            self.assertEqual(model.call_args.kwargs['stage'], 'project_gate')
            self.assertIn(self.quote, model.call_args.args[3])
