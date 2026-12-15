import re
from unittest import TestCase

from yt_windows import windows


def _segments(*rows):
    return [{'seconds': seconds, 'text': text} for seconds, text in rows]


class CaptionWindowsTests(TestCase):
    def test_only_exact_nearby_generated_duplicates_are_dropped(self):
        rows = _segments((0, 'say it'), (2, 'say it'), (3, 'say it'),
                         (4, 'say it again'), (5, 'again please'))
        self.assertEqual(list(windows(rows, generated=True)), [
            (0, 5, '[0s] say it say it say it again again please'),
        ])
        self.assertEqual(list(windows(rows, generated=False)), [
            (0, 5, '[0s] say it say it say it say it again again please'),
        ])

    def test_grouping_is_bounded_from_first_row_by_time_and_line_length(self):
        first = 'a' * 490
        rows = _segments((0, first), (15, 'last'), (15, 'extra'),
                         (30, 'near'), (31, 'new'))
        self.assertEqual(list(windows(rows, generated=False)), [
            (0, 31, f'[0s] {first} last\n[15s] extra near\n[31s] new'),
        ])

    def test_oversized_caption_preserves_whole_words_and_late_windows(self):
        long_text = ' '.join(f'word{i}' for i in range(198))
        rows = _segments((7, long_text), (3600, 'late unique detail'))
        sections = list(windows(rows, generated=False, max_chars=500))
        self.assertGreater(len(sections), 1)
        self.assertEqual(sections[-1], (3600, 3600, '[3600s] late unique detail'))
        self.assertTrue(all(len(text) <= 500 for _, _, text in sections))
        words = re.sub(r'(?m)^\[\d+s\] ', '', '\n'.join(text for _, _, text in sections)).split()
        self.assertEqual(words, long_text.split() + ['late', 'unique', 'detail'])

    def test_unbreakable_word_is_not_truncated(self):
        word = 'a' * 1001
        [(start, end, text)] = windows(_segments((10, word)), generated=False)
        self.assertEqual((start, end), (10, 10))
        self.assertTrue(all(len(line) <= 500 for line in text.splitlines()))
        self.assertEqual(''.join(line.removeprefix('[10s] ') for line in text.splitlines()), word)
