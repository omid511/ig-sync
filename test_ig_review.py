import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ReviewCLI(unittest.TestCase):
    def setUp(self):
        trial = tempfile.TemporaryDirectory()
        self.addCleanup(trial.cleanup)
        self.state = Path(trial.name)
        post = self.state / 'posts' / 'trial'
        post.mkdir(parents=True)
        (post / 'report.json').write_text(json.dumps({
            'id': 'trial', 'url': 'https://www.instagram.com/p/trial/',
            'analysis': {
                'items': [], 'knowledge': [],
                'insights': [{
                    'title': 'Load a narrow guide on demand',
                    'instruction': 'Keep detailed instructions out of the default prompt.',
                    'evidence': {'source': 'caption', 'quote': 'Read only relevant guides.', 'frame': None},
                }],
                'gaps': ['The author-only guide is not shown.'],
            },
            'links': [],
        }))

    def cli(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name('ig_sync.py')), '--state', str(self.state), *args],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return json.loads(result.stdout) if result.stdout else None

    def test_evaluation_is_independent_of_graph_and_requires_a_defer_trigger(self):
        self.cli('review', 'trial', '--evaluate', 't1', '--why', 'Reduce default context',
                 '--baseline', 'All guides visible', '--check', 'Load one guide on demand')
        entries = self.cli('review', '--queue', 'evaluation')['entries']
        self.assertEqual([(row['post_id'], row['id']) for row in entries], [('trial', 't1')])
        self.assertEqual(self.cli('graph', 'stats')['techniques'], 0)
        self.cli('review', 'trial', '--evaluate', 't1', '--outcome', 'defer', '--why', 'Low priority', code=2)
        details = self.cli('review', 'trial', '--evaluate', 't1', '--outcome', 'defer',
                           '--why', 'Low priority', '--until', 'Context starts crowding out the task')
        self.assertEqual(details['findings'][0]['curation']['revisit_when'], 'Context starts crowding out the task')
        self.assertEqual(self.cli('review', '--queue', 'evaluation')['entries'], [])

    def test_only_specific_open_requests_are_in_the_human_queue(self):
        self.assertEqual(self.cli('review', '--queue', 'human')['entries'], [])
        self.cli('review', 'trial', '--needs-human', 'g2', '--why', 'Changes the choice',
                 '--ask', 'Share the attachment if you already have it', code=2)
        self.cli('review', 'trial', '--needs-human', 'g1', '--why', 'Changes the choice',
                 '--ask', 'Share the attachment if you already have it')
        entries = self.cli('review', '--queue', 'human')['entries']
        self.assertEqual([row['id'] for row in entries], ['g1'])
        self.assertEqual(entries[0]['human_review']['request'], 'Share the attachment if you already have it')
        self.cli('review', 'trial', '--resolve-human', 'g1', '--why', 'Attachment unavailable')
        self.assertEqual(self.cli('review', '--queue', 'human')['entries'], [])

    def test_leaving_a_kept_finding_withdraws_only_its_graph_admission(self):
        self.cli('review', 'trial', '--keep', 't1', '--for-skill', '--why', 'Useful in reusable guidance')
        self.assertEqual(self.cli('review', 'trial')['findings'][0]['curation']['disposition'], 'draft_skill')
        self.assertEqual(self.cli('graph', 'stats')['techniques'], 1)
        result = self.cli('review', 'trial', '--leave', 't1', '--why', 'Already covered elsewhere')
        self.assertEqual(result['findings'][0]['curation']['disposition'], 'leave')
        self.assertEqual(self.cli('graph', 'stats')['techniques'], 0)
        self.assertEqual(self.cli('show', 'trial')['analysis']['insights'][0]['title'], 'Load a narrow guide on demand')

    def test_can_admit_more_than_three_techniques_on_a_dense_reel(self):
        report_path = self.state / 'posts' / 'trial' / 'report.json'
        report = json.loads(report_path.read_text())
        report['analysis']['insights'] = [
            {
                'title': f'Technique {i}',
                'instruction': f'Apply concrete design rule {i}.',
                'evidence': {'source': 'caption', 'quote': f'Rule {i}.', 'frame': None},
            }
            for i in range(1, 6)
        ]
        report_path.write_text(json.dumps(report))
        for i in range(1, 6):
            self.cli('review', 'trial', '--keep', f't{i}', '--for-skill', '--why', f'Useful rule {i}')
        self.assertEqual(self.cli('graph', 'stats')['techniques'], 5)


if __name__ == '__main__':
    unittest.main()
