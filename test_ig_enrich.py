import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ig_enrich import extract, extract_batch
from ig_graph import _SCHEMA, _compact_terms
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

    def test_extract_batch_combines_short_reels_and_remaps_local_frame_indices(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = []
            for pid, cap in (('reelA', 'Use ToolA for animations.'), ('reelB', 'Use ToolB for audio.')):
                d = root / pid
                d.mkdir()
                (d / 'frame-0.jpg').write_bytes(b'\xff\xd8\xff\xd9')
                (d / 'frame-1.jpg').write_bytes(b'\xff\xd8\xff\xd9')
                ev = {
                    'kind': 'video', 'speech_language': 'en', 'caption': cap, 'transcript': None,
                    'frames': [{'file': 'frame-0.jpg', 'seconds': 1.0}, {'file': 'frame-1.jpg', 'seconds': 5.0}],
                }
                entries.append((pid, ev, d))
            response = json.dumps({
                'reels': {
                    'reelA': {
                        'items': [{'name': 'ToolA', 'useful_for': 'Animations', 'evidence': {'id': 'C1'}}],
                        'insights': [{'title': 'Animate', 'instruction': 'Check F2', 'evidence': {'id': 'F2', 'observation': 'ToolA timeline'}}],
                        'knowledge': [], 'gaps': [], 'roundup': None,
                    },
                    'reelB': {
                        'items': [{'name': 'ToolB', 'useful_for': 'Audio', 'evidence': {'id': 'F3', 'observation': 'ToolB logo'}}],
                        'insights': [], 'knowledge': [], 'gaps': [], 'roundup': None,
                    },
                }
            })
            with patch('ig_enrich._omp', return_value=response) as model:
                result = extract_batch(entries)
            model.assert_called_once()
            self.assertEqual(len(model.call_args.kwargs['frames']), 4)
            self.assertEqual(set(result), {'reelA', 'reelB'})
            # F2 maps to reelA local frame index 1; F3 maps to reelB local frame index 0.
            self.assertEqual(result['reelA']['insights'][0]['evidence']['frame'], 1)
            self.assertEqual(result['reelB']['items'][0]['evidence']['frame'], 0)


class CompactGraphIndexTest(unittest.TestCase):
    def test_legacy_read_and_backfill_preserve_compact_lookup_without_normalizing_nodes(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            path = state / "reviewed.sqlite3"
            db = sqlite3.connect(path)
            try:
                with db:
                    db.executescript(_SCHEMA)
                    db.executemany("INSERT INTO node VALUES (?, ?, ?, ?, NULL, 0, 0)", [
                        ("storage", "project", "Ｓ３ Storage", "S3-compatible storage, excluding egress fees."),
                        ("metrics", "technique", "Storage metrics", "Track S3 compatible storage metrics."),
                    ])
                    db.executemany("INSERT INTO evidence VALUES (?, 'review', 'https://example.test/', 1)",
                                   [("metrics",), ("storage",)])
            finally:
                db.close()
            original = path.read_bytes()
            cases = [
                ("S3 Storage", None, ["storage"]),
                ("S3 compatibility storage", None, ["storage", "metrics"]),
                ("storage egress", None, ["storage"]),
                ("storage egress, excluding fees", None, []),
                ("S3 compatibility storage", {"review"}, ["storage"]),
            ]
            with KnowledgeGraph(state, read_only=True) as graph:
                baseline = [graph.find(query, compact=True, related_sources=related)
                            for query, related, _ in cases]
                full = graph.find("storage")
            self.assertEqual(path.read_bytes(), original)
            for result, (_, _, keys) in zip(baseline, cases, strict=True):
                self.assertEqual([row["id"] for row in result["matches"]], keys)

            KnowledgeGraph(state)._backfill_compact_terms()
            with KnowledgeGraph(state, read_only=True) as graph:
                for expected, (query, related, _) in zip(baseline, cases, strict=True):
                    with patch("ig_graph._compact_terms", wraps=_compact_terms) as normalize:
                        self.assertEqual(graph.find(query, compact=True, related_sources=related), expected)
                    self.assertLessEqual(normalize.call_count, 2)
                self.assertEqual(graph.find("storage"), full)

    def test_compact_index_tracks_updates_and_removal_across_connections(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)

            def write(label, detail, now):
                with KnowledgeGraph(state) as graph, graph.db:
                    graph._add("tool", "project", label, detail, None, 0, "review",
                               "https://example.test/", now, inspected=True)

            def find(query):
                with KnowledgeGraph(state, read_only=True) as graph:
                    return graph.find(query, compact=True)["matches"]

            write("Old storage", "Cloud upload", 1)
            self.assertEqual(find("Cloud upload")[0]["label"], "Old storage")
            write("New storage", "Local archive", 2)
            self.assertEqual(find("Cloud upload"), [])
            self.assertEqual(find("Local archive")[0]["label"], "New storage")
            with KnowledgeGraph(state) as graph:
                graph.prune(0, apply=True)
            self.assertEqual(find("Local archive"), [])
            write("Fresh storage", "Remote backup", 3)
            self.assertEqual(find("Local archive"), [])
            self.assertEqual(find("Remote backup")[0]["label"], "Fresh storage")
            write("Local backup", "Command-line interface for archives", 4)
            self.assertEqual(find("command line archives")[0]["label"], "Local backup")
            self.assertEqual(find("command line archives, exclude command-line interface"), [])

    def test_opt_in_weak_lead_abstains_on_ties_and_source_suppression(self):
        with tempfile.TemporaryDirectory() as temporary, KnowledgeGraph(Path(temporary)) as graph:
            def add(key, kind, label, detail, reel):
                with graph.db:
                    graph._add(key, kind, label, detail, None, 0, reel, "https://example.test/", 1)

            add("first", "technique", "Cloud upload utility", "Document it", "related")
            add("second", "project", "Archive guide", "Cloud upload", "unrelated")
            query = "cloud upload options"

            def find(*, related=frozenset(), fallback=True, text=query):
                result = graph.find(text, compact=True, related_sources=related, fallback=fallback)
                keys = [row["id"] for row in result["matches"]]
                self.assertEqual(result["total_matches"], len(keys))
                return keys

            self.assertEqual(find(fallback=False), [])
            self.assertEqual(find(), ["first"])
            self.assertEqual(find(related={"related"}), [])
            self.assertEqual(find(text=query + ", excluding utility"), ["second"])
            self.assertEqual(find(text=query + ", excluding cloud upload utility"), ["second"])
            add("tie", "project", "Cloud upload helper", "Document it", "unrelated")
            self.assertEqual(find(), [])
            add("strong", "project", "Cloud upload options guide", "Document it", "unrelated")
            self.assertEqual(find(), ["strong"])

    def test_explicit_compact_find_supports_single_keyword_and_distinctive_label_fallback(self):
        with tempfile.TemporaryDirectory() as temporary, KnowledgeGraph(Path(temporary)) as graph:
            with graph.db:
                graph._add("res1", "technique", "Tailor a resume to a role",
                           "Match job description keywords.", None, 0, "r1", "https://example.test/1", 1)
                graph._add("res2", "technique", "Check resume readability",
                           "Run an ATS and hiring-manager review.", None, 0, "r2", "https://example.test/2", 2)
                graph._add("other", "technique", "Build an iOS app",
                           "Compile and deploy to device.", None, 0, "r3", "https://example.test/3", 3)

            # Single-keyword brief search works instead of returning [].
            single = graph.find("resume", compact=True)["matches"]
            self.assertEqual({m["id"] for m in single}, {"res1", "res2"})

            # Multi-word query with generic action verb ("build") + distinctive topic ("resume")
            # falls back to distinctive label hits without matching unrelated "Build ..." nodes.
            multi = graph.find("build a resume PDF", compact=True)["matches"]
            self.assertEqual({m["id"] for m in multi}, {"res1", "res2"})

            # Preflight (related_sources != None) remains strict and does not trigger single-term fallback.
            self.assertEqual(graph.find("build a resume PDF", compact=True, related_sources=frozenset())["matches"], [])

    def test_preflight_compact_find_suppresses_harness_boilerplate_technique_noise(self):
        with tempfile.TemporaryDirectory() as temporary, KnowledgeGraph(Path(temporary)) as graph:
            with graph.db:
                graph._add("mcp1", "technique", "Connect DesignTaste MCP server to Claude Code or Codex",
                           "Install and configure MCP server for Claude Code and Codex.", None, 0, "r1", "https://example.test/1", 1)
                graph._add("proj1", "project", "Cloudflare R2",
                           "S3-compatible object storage without egress fees.", None, 0, "r2", "https://example.test/2", 2)

            # Meta discussion mentioning Claude Code, Codex, install, skills should not fire unrelated technique.
            noisy = "Everyone using Claude Code, Codex, or Antigravity to install skills hits prompt bloat."
            self.assertEqual(graph.find(noisy, compact=True, related_sources=frozenset())["matches"], [])

            # Specific topic query mentioning DesignTaste MCP still matches cleanly in preflight.
            specific = "Connect the DesignTaste MCP server to Claude Code"
            self.assertEqual([m["id"] for m in graph.find(specific, compact=True, related_sources=frozenset())["matches"]], ["mcp1"])

            # Concise project matches still pass preflight cleanly.
            storage = "Need S3-compatible object storage without egress fees"
            self.assertEqual([m["id"] for m in graph.find(storage, compact=True, related_sources=frozenset())["matches"]], ["proj1"])


if __name__ == '__main__':
    unittest.main()
