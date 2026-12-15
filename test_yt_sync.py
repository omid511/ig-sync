import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ig_model import ModelStop
from ig_state import read_json
from ig_sync import main
from yt_capture import CaptionUnavailable

VIDEO = 'yt:abcdefghijk'
URL = 'https://www.youtube.com/watch?v=abcdefghijk'
PLAYLIST = 'https://www.youtube.com/playlist?list=WL'
SAVED = 'https://www.instagram.com/example/saved/all-posts/'


class SavedSyncTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.state = Path(temp.name)

    def cli(self, *args, status=0):
        stdout = io.StringIO()
        with patch('sys.argv', ['saved-sync', '--state', str(self.state), *args]), redirect_stdout(stdout):
            self.assertEqual(main(), status, stdout.getvalue())
        return json.loads(stdout.getvalue())

    def test_long_video_resumes_sections_and_shared_graph_keeps_provenance(self):
        post = {'id': VIDEO, 'url': URL, 'kind': 'youtube', 'caption': 'Export a portable graph'}
        segments = [{'seconds': 1, 'text': 'intro ' * 2450},
                    {'seconds': 621, 'text': 'Export JSON and reload it before removing the old graph. ' * 20}]
        evidence = {**post, 'collection': PLAYLIST, 'speech_language': 'en', 'frames': [],
                    'segments': segments, 'media': {'caption_source': 'youtube'},
                    'transcript': ' '.join(s['text'] for s in segments)}
        with patch('ig_sync.collect_playlist', return_value=(PLAYLIST, [post], 'idle')) as collect:
            self.assertEqual(self.cli('scan', '--collection', PLAYLIST)['unprocessed'], [VIDEO])
            collect.assert_called_once()
        insta = {'id': 'reel', 'url': 'https://www.instagram.com/p/reel/', 'kind': 'video'}
        with patch('ig_sync.collect_saved', return_value=(SAVED, [insta], 'limit')):
            self.cli('scan', '--collection', SAVED)
        empty = dict(items=[], insights=[], knowledge=[], gaps=[], roundup=None, check=None)
        answer = empty | {'insights': [{'title': 'Validate the graph export',
            'instruction': 'Export JSON and reload it before removing the old graph.', 'evidence': {'id': 'T1'}}]}
        with patch('ig_sync.capture_captions', return_value=evidence) as capture, patch(
            'ig_sync.download_media'
        ) as download, patch('ig_enrich._omp', side_effect=[json.dumps(empty), ModelStop('budget exhausted'),
                                                           json.dumps(answer)]) as model:
            result = self.cli('process', '--collection', PLAYLIST, status=1)
            self.assertEqual(result['failed'][0]['stage'], 'extraction')
            self.assertFalse((self.state / 'posts' / VIDEO / 'report.json').exists())
            self.assertEqual(self.cli('process', VIDEO)['processed'][0]['insights'], 1)
            self.assertEqual(self.cli('process', VIDEO)['skipped'], [VIDEO])
            self.assertEqual(model.call_count, 3)
            prompt = model.call_args.args[3]
            self.assertIn('[621s]', prompt)
            self.assertNotIn('intro intro', prompt)
            self.assertNotIn(PLAYLIST, prompt)
            self.assertEqual(model.call_args.kwargs['frames'], ())
            capture.assert_called_once()
            download.assert_not_called()
        result = self.cli('review', VIDEO)
        self.assertIn('[621s]', result['findings'][0]['evidence']['quote'])
        self.cli('review', VIDEO, '--keep', 't1', '--for-skill', '--why', 'Verify the export before removing the source')
        matches = self.cli('graph', 'find', 'graph export')['matches']
        self.assertEqual(matches[0]['sources'], [{'id': VIDEO, 'url': URL}])
        self.assertEqual(self.cli('show', VIDEO)['analysis']['caption_coverage']['sections_processed'], 2)
        inventory = read_json(self.state / 'inventory.json')
        self.assertEqual(set(inventory['collections']), {SAVED, PLAYLIST})

    def test_only_cited_checks_escalate_and_visual_evidence_survives_resume(self):
        post = self.state / 'posts' / VIDEO
        post.mkdir(parents=True)
        segments = [{'seconds': 8, 'text': 'Select the export format shown on screen.'}]
        evidence = {'id': VIDEO, 'url': URL, 'kind': 'youtube', 'collection': None,
                    'speech_language': 'en', 'frames': [], 'transcript': segments[0]['text'],
                    'segments': segments, 'media': {'caption_source': 'youtube'}}
        (post / 'evidence.json').write_text(json.dumps(evidence))
        empty = dict(items=[], insights=[], knowledge=[], gaps=[], roundup=None)
        check = {'mode': 'frame', 'seconds': 8, 'question': 'Which format preserves edges?',
                 'evidence': {'id': 'T1'}}
        first = json.dumps(empty | {'check': check})
        answer = json.dumps(empty | {'insights': [{'title': 'Preserve edges',
            'instruction': 'Select GraphML when exporting edges.',
            'evidence': {'id': 'F1', 'observation': 'Export dialog: GraphML (preserves edges)'}}]})

        def capture(url, seconds, path, *, cdp_port):
            self.assertEqual((url, seconds, cdp_port), (URL, 8, 9222))
            path.write_bytes(b'frame fixture')
            return 9

        with patch('yt_frames.capture_frame', side_effect=capture) as browser, patch(
            'ig_enrich._omp', side_effect=[first, ModelStop('budget exhausted'), answer]
        ) as model:
            args = ('process', '--visual', '--cdp-port', '9222', VIDEO)
            self.assertEqual(self.cli(*args, status=1)['failed'][0]['stage'], 'extraction')
            self.assertEqual(self.cli(*args)['processed'][0]['insights'], 1)
            browser.assert_called_once()
            self.assertEqual([call.args[2] for call in model.call_args_list], ['off', 'low', 'low'])
            self.assertEqual(model.call_args.kwargs['stage'], 'youtube_visual')
        shown = self.cli('show', VIDEO)['analysis']
        self.assertEqual(shown['caption_coverage']['focused_checks'][0]['frame'],
                         {'file': 'frame-0.jpg', 'seconds': 9})
        self.assertEqual(self.cli('review', VIDEO)['findings'][0]['evidence']['frame'], 0)

    def test_text_check_reads_later_captions_without_using_chrome(self):
        post = self.state / 'posts' / VIDEO
        post.mkdir(parents=True)
        cue, answer = 'Where should you call main?', 'Call main after defining its helpers.'
        segments = [{'seconds': 8, 'text': cue}, {'seconds': 80, 'text': answer}]
        evidence = {'id': VIDEO, 'url': URL, 'kind': 'youtube', 'collection': None,
                    'speech_language': 'en', 'frames': [], 'transcript': f'{cue} {answer}',
                    'segments': segments, 'media': {'caption_source': 'youtube'}}
        (post / 'evidence.json').write_text(json.dumps(evidence))
        empty = dict(items=[], insights=[], knowledge=[], gaps=[], roundup=None)
        with patch('yt_frames.capture_frame') as browser, patch('ig_enrich._omp', side_effect=[
            json.dumps(empty | {'check': {'mode': 'text', 'seconds': 8, 'question': cue,
                                          'evidence': {'id': 'T1'}}}),
            json.dumps(empty | {'insights': [{'title': 'Call main last', 'instruction': answer,
                                              'evidence': {'id': 'T1'}}]}),
        ]) as model:
            self.assertEqual(self.cli('process', VIDEO)['processed'][0]['insights'], 1)
            browser.assert_not_called()
            self.assertEqual(model.call_args.kwargs['stage'], 'youtube_followup')
        summary = self.cli('review', VIDEO)
        self.assertIn(f'[80s] {answer}', summary['findings'][0]['evidence']['quote'])
        self.assertEqual(summary['caption_coverage']['focused_checks'][0]['status'], 'finding_recovered')

    def test_captions_missing_does_not_run_models_or_mark_complete(self):
        with patch('ig_sync.capture_captions', side_effect=CaptionUnavailable('captions_missing', 'No English')) as capture, patch(
            'ig_enrich._omp'
        ) as model, patch('ig_sync.download_media') as download:
            result = self.cli('process', VIDEO, status=1)
            self.assertEqual(result['deferred'][0]['reason'], 'captions_missing')
            self.assertFalse(result['processed'])
            self.assertEqual(self.cli('process', VIDEO)['deferred'][0]['id'], VIDEO)
            capture.assert_called_once()
            model.assert_not_called()
            download.assert_not_called()

    def test_video_restriction_does_not_block_other_caption_downloads(self):
        other = 'yt:ABCDEFGHIJK'
        with patch('ig_sync.capture_captions', side_effect=[CaptionUnavailable('access_blocked', 'Private video'),
                                                            {'id': other}]) as capture:
            result = self.cli('capture', VIDEO, status=1)
            self.assertEqual(result['deferred'][0]['id'], VIDEO)
            self.assertEqual(self.cli('capture', other)['captured'][0]['id'], other)
            self.assertEqual(capture.call_count, 2)
