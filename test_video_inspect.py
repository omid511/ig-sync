import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ig_sync import main
from yt_capture import CaptionUnavailable


class VideoInspectionTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name)

    def cli(self, *args, status=0):
        stdout = io.StringIO()
        with patch('sys.argv', ['saved-sync', '--state', str(self.state), 'inspect', *args]), redirect_stdout(stdout):
            self.assertEqual(main(), status, stdout.getvalue())
        return json.loads(stdout.getvalue())

    def test_public_reel_acquires_evidence_and_reuses_it_even_with_an_existing_report(self):
        url = 'https://www.instagram.com/reel/reel_id/'

        def download(source, workdir, *, lock_fd):
            self.assertEqual(source, url)
            path = workdir / 'source.mp4'
            path.write_bytes(b'video fixture')
            return path, 'Export a graph.'

        def frame(source, output, *args):
            output.write_bytes(b'frame fixture')

        finding = {'text': 'Choose GraphML in the export dialog.',
                   'evidence': {'id': 'F1', 'observation': 'Export format: GraphML'}}
        with (patch('ig_analyze._download_video', side_effect=download) as fetch,
              patch('ig_analyze._probe_video', return_value=(2, True)),
              patch('ig_analyze._frame', side_effect=frame),
              patch('ig_analyze._speech', return_value=('en', 'Select the format shown.')) as speech,
              patch('ig_enrich._omp', return_value=json.dumps({'notes': [finding]})) as model):
            result = self.cli(url + '?igsh=share', '--focus', 'Which export format is shown?')['inspection']
            self.assertEqual(result['notes'][0]['evidence'],
                             {'source': 'frame', 'quote': 'Export format: GraphML', 'frame': 0})
            self.assertIn('Which export format is shown?', model.call_args.args[3])
            self.assertNotIn('igsh=', model.call_args.args[3])
            directory = self.state / 'posts' / 'reel_id'
            self.assertEqual({p.name for p in directory.iterdir()},
                             {'download', 'evidence.json', 'frame-0.jpg', 'frame-1.jpg', 'frame-2.jpg'})
            report = directory / 'report.json'
            report.write_bytes(b'{"existing":"report"}')
            self.assertEqual(self.cli(url)['inspection']['mode'], 'summary')
            self.assertEqual(report.read_bytes(), b'{"existing":"report"}')
            fetch.assert_called_once()
            speech.assert_called_once()
        self.assertEqual({p.name for p in self.state.iterdir()}, {'.lock', 'posts', 'usage'})

    def test_youtube_focus_covers_late_captions_and_retries_invalid_citation(self):
        ident = 'yt:abcdefghijk'
        url = 'https://www.youtube.com/watch?v=abcdefghijk'
        segments = [{'seconds': 1, 'text': 'intro ' * 2450},
                    {'seconds': 621, 'text': 'The export format is GraphML. ' * 30}]
        evidence = {'id': ident, 'url': url, 'kind': 'youtube', 'collection': None,
                    'speech_language': 'en', 'frames': [], 'segments': segments,
                    'media': {'caption_source': 'youtube'}}
        good = {'text': 'The format is GraphML.', 'evidence': {'id': 'T1'}}
        with (patch('ig_sync.capture_captions', return_value=evidence),
              patch('ig_enrich._omp', side_effect=[json.dumps({'notes': []}),
                    json.dumps({'notes': [good | {'evidence': {'id': 'F1'}}]}),
                    json.dumps({'notes': [good]})]) as model):
            report = self.cli('https://youtu.be/abcdefghijk', '--focus', 'Which export format is shown?')
        self.assertEqual(report['inspection']['sections_read'], 2)
        self.assertEqual(report['inspection']['notes'][0]['text'], good['text'])
        self.assertIn('[621s] The export format is GraphML.', report['inspection']['notes'][0]['evidence']['quote'])
        self.assertEqual(model.call_count, 3)
        self.assertEqual({p.name for p in self.state.iterdir()}, {'.lock', 'posts', 'usage'})

    def test_missing_captions_remain_deferred_without_a_download_or_model_call(self):
        with (patch('ig_sync.capture_captions', side_effect=CaptionUnavailable('captions_missing', 'No English')) as capture,
              patch('ig_sync.download_media') as download, patch('ig_enrich._omp') as model):
            for _ in range(2):
                result = self.cli('yt:abcdefghijk', status=1)
                self.assertEqual(result['deferred'][0]['reason'], 'captions_missing')
                self.assertNotIn('inspection', result)
            capture.assert_called_once()
            download.assert_not_called()
            model.assert_not_called()
