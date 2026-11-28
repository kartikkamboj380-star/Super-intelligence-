import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dataset_tools.__main__ import split_counts


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'in.jsonl'
        self.output = self.root / 'out.jsonl'
        self.manifest = self.root / 'manifest.json'

    def write(self, records):
        self.source.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')

    def run_tool(self, *args, output=None):
        return subprocess.run([sys.executable, '-m', 'dataset_tools', str(self.source), str(output or self.output), *map(str, args)], text=True, capture_output=True)

    def records(self, path=None):
        return [json.loads(line) for line in (path or self.output).read_text(encoding='utf-8').splitlines()]

    def test_cleaning_is_opt_in_and_conservative(self):
        records = [{'text': 'As an AI language model, Water is wet.', 'role': 'assistant', 'source': 'attribution'}, {'text': 'As an AI assistant, ', 'name': 'Alice'}, {'text': '  Hello  '}]
        self.write(records)
        self.assertEqual(self.run_tool().returncode, 0)
        self.assertEqual(self.records(), records)
        self.assertEqual(self.run_tool('--strip-ai-intros', '--trim-text', '--drop-field', 'name', '--manifest', self.manifest).returncode, 0)
        cleaned = self.records()
        self.assertEqual(cleaned[0], {'text': 'Water is wet.', 'role': 'assistant', 'source': 'attribution'})
        self.assertEqual(cleaned[1]['text'], 'As an AI assistant,')
        self.assertEqual(cleaned[2]['text'], 'Hello')
        report = json.loads(self.manifest.read_text())
        self.assertEqual(report['statistics']['dropped_fields'], {'name': 1})
        self.assertEqual(report['statistics']['cleaned_fields'], 3)

    def test_custom_prefix_and_selected_field(self):
        self.write([{'body': 'Intro: content', 'text': 'Intro: untouched'}, {'body': 'Intro: '}])
        self.assertEqual(self.run_tool('--text-field', 'body', '--remove-prefix', 'Intro: ').returncode, 0)
        self.assertEqual(self.records(), [{'body': 'content', 'text': 'Intro: untouched'}, {'body': 'Intro: '}])

    def test_provenance_fields_protected(self):
        self.write([{'source': 'x'}])
        for option in ('--drop-field', '--text-field'):
            result = self.run_tool(option, 'Source')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('protected', result.stderr)

    def test_dedup_canonical_objects_and_empty(self):
        self.source.write_text('{"a":1,"b":2}\n{"b":2,"a":1}\n{}\n{"a":2}\n')
        result = self.run_tool('--deduplicate', '--drop-empty', '--manifest', self.manifest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.records(), [{'a': 1, 'b': 2}, {'a': 2}])
        stats = json.loads(self.manifest.read_text())['statistics']
        self.assertEqual((stats['valid_records'], stats['duplicates_dropped'], stats['empty_records_dropped']), (4, 1, 1))

    def test_malformed_skip_and_oversized_line_drain(self):
        self.source.write_bytes(b'{"a":1}\n\ninvalid\n[]\n' + b'x'*300 + b'\n{"a":2}\n{"a":1,"a":2}\n{"a":NaN}\n')
        result = self.run_tool('--on-error', 'skip', '--max-record-bytes', '32', '--manifest', self.manifest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.records(), [{'a': 1}, {'a': 2}])
        stats = json.loads(self.manifest.read_text())['statistics']
        self.assertEqual((stats['input_lines'], stats['blank_lines'], stats['invalid_lines']), (8, 1, 5))
        self.assertEqual(json.loads(self.manifest.read_text())['input']['sha256'], hashlib.sha256(self.source.read_bytes()).hexdigest())

    def test_failed_write_preserves_existing_output(self):
        self.source.write_text('{"a":1}\n{bad}\n')
        self.output.write_text('original')
        self.assertNotEqual(self.run_tool().returncode, 0)
        self.assertEqual(self.output.read_text(), 'original')
        self.assertFalse(list(self.root.glob('.dataset-tools-*')))

    def test_shuffle_strategies_and_splits(self):
        self.write([{'id': n} for n in range(103)])
        for strategy in ('global', 'chunk'):
            dest = self.root / strategy
            args = ('--shuffle-strategy', strategy, '--seed', '123', '--chunk-records', '10', '--split', '0.8,0.1,0.1', '--manifest', self.manifest)
            result = self.run_tool(*args, output=dest)
            self.assertEqual(result.returncode, 0, result.stderr)
            paths = [dest / (name + '.jsonl') for name in ('train', 'validation', 'test')]
            first = [p.read_bytes() for p in paths]
            values = [r['id'] for p in paths for r in self.records(p)]
            self.assertEqual(sorted(values), list(range(103)))
            self.assertEqual([len(self.records(p)) for p in paths], [83, 10, 10])
            self.assertNotEqual(values, list(range(103)))
            if strategy == 'chunk':
                self.assertTrue(all(set(values[i:i+10]) == set(range(i, min(i+10, 103))) for i in range(0, 103, 10)))
            self.assertEqual(self.run_tool(*args, output=dest).returncode, 0)
            self.assertEqual(first, [p.read_bytes() for p in paths])
            info = json.loads(self.manifest.read_text())['outputs']
            self.assertEqual([item['sha256'] for item in info], [hashlib.sha256(x).hexdigest() for x in first])

    def test_option_errors_and_output_alias(self):
        self.write([{'a': 1}])
        for args in [('--split', '0.5,0.5,0.5'), ('--seed', '1'), ('--shuffle',), ('--cache-mib', '0'), ('--remove-prefix', '')]:
            self.assertNotEqual(self.run_tool(*args).returncode, 0, args)
        self.assertNotEqual(self.run_tool('--manifest', self.source).returncode, 0)
        os.link(self.source, self.output)
        self.assertNotEqual(self.run_tool().returncode, 0)

    def test_split_rounding(self):
        self.assertEqual(split_counts(1, (0.8, 0.1, 0.1)), [1, 0, 0])
        self.assertEqual(split_counts(2, (0.5, 0.25, 0.25)), [1, 1, 0])
        self.assertEqual(split_counts(0, (0.8, 0.1, 0.1)), [0, 0, 0])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'uses Linux address-space limits')
    def test_large_file_under_memory_limit(self):
        import resource
        # Input is larger than the entire subprocess address-space limit.
        count = 35000
        with self.source.open('w') as f:
            for i in range(count):
                f.write(json.dumps({'id': i, 'text': "I'm an AI assistant. " + 'x' * 2048}) + '\n')
        self.assertGreater(self.source.stat().st_size, 64 * 1024 * 1024)
        def limit():
            resource.setrlimit(resource.RLIMIT_AS, (64 * 1024 * 1024, 64 * 1024 * 1024))
        result = subprocess.run([sys.executable, '-m', 'dataset_tools', str(self.source), str(self.output), '--shuffle', '--seed', '8', '--deduplicate', '--cache-mib', '2', '--intro-mode', 'standard', '--review', str(self.root / 'review.jsonl'), '--progress-every', '0', '--manifest', str(self.manifest)], capture_output=True, text=True, preexec_fn=limit)
        self.assertEqual(result.returncode, 0, result.stderr)
        stats = json.loads(self.manifest.read_text())['statistics']
        self.assertEqual(stats['output_records'], count)
        self.assertEqual(stats['cleaned_fields'], count)
        self.assertEqual(stats['review_examples'], 20)
        with self.output.open() as stream:
            self.assertEqual(sum(1 for _ in stream), count)


if __name__ == '__main__':
    unittest.main()
