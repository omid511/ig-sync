import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ig_enrich import extract
from ig_sync import KnowledgeGraph, run_batch


class ExtractionOutputTest(unittest.TestCase):
    def test_bad_json_retries_without_losing_cited_findings(self):
        evidence = {'caption': 'Review empty states before release.', 'frames': []}
        valid = {'items': [], 'insights': [{'title': 'Audit empty states',
                 'instruction': evidence['caption'], 'evidence': {'id': 'C1'}}],
                 'knowledge': [], 'gaps': [], 'roundup': None}
        with patch('ig_enrich._omp', side_effect=['```json', json.dumps(valid)]) as model:
            result = extract(evidence, Path.cwd())
        self.assertEqual(model.call_count, 2)
        self.assertEqual(result['insights'][0]['evidence']['quote'], evidence['caption'])

    def test_repeated_bad_json_keeps_extraction_retryable(self):
        from argparse import Namespace
        from ig_state import write_report

        with tempfile.TemporaryDirectory() as temporary, patch('ig_enrich._omp', return_value='```json') as model:
            state = Path(temporary)
            post = state / 'posts' / 'reel'
            post.mkdir(parents=True)
            url = 'https://www.instagram.com/p/reel/'
            write_report(post / 'evidence.json', {'caption': 'Review empty states before release.', 'frames': []})
            args = Namespace(command='process', ids=('reel',), limit=1, after=None,
                             plan=False, refresh_project=None, model='openai-codex/gpt-6-luna', effort='low')
            with KnowledgeGraph(state) as graph:
                result = run_batch(state, graph, args, None, [{'id': 'reel', 'url': url}], {})
            self.assertEqual(model.call_count, 2)
            self.assertEqual(result['failed'], [{'id': 'reel', 'url': url, 'stage': 'extraction',
                                                 'reason': 'invalid_output', 'retryable': True,
                                                 'error': 'OMP returned an invalid enrichment JSON object'}])
            self.assertFalse((post / 'report.json').exists())
            self.assertTrue((post / 'evidence.json').is_file())


if __name__ == '__main__':
    unittest.main()
