import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "input.jsonl"
        self.output = self.root / "output.jsonl"
        self.source.write_text('\n'.join(json.dumps({"id": i, "role": "assistant", "name": "Example", "text": "Hello"}) for i in range(12)) + '\n', encoding='utf-8')

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "dataset_tools", str(self.source), str(self.output), *map(str, args)], capture_output=True, text=True)

    def test_default_preserves_records(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([json.loads(x) for x in self.source.read_text().splitlines()], [json.loads(x) for x in self.output.read_text().splitlines()])

    def test_shuffle_drop_and_manifest_are_reproducible(self):
        manifest = self.root / "manifest.json"
        args = ("--shuffle", "--seed", "42", "--drop-field", "name", "--manifest", manifest)
        self.assertEqual(self.run_cli(*args).returncode, 0)
        first = self.output.read_bytes()
        report = json.loads(manifest.read_text())
        self.assertEqual(report["statistics"]["output_records"], 12)
        self.assertEqual(report["statistics"]["dropped_fields"], {"name": 12})
        records = [json.loads(x) for x in first.splitlines()]
        self.assertEqual(sorted(x["id"] for x in records), list(range(12)))
        self.assertTrue(all("name" not in x and x["role"] == "assistant" for x in records))
        self.assertEqual(self.run_cli(*args).returncode, 0)
        self.assertEqual(first, self.output.read_bytes())
        self.assertEqual(report, json.loads(manifest.read_text()))

    def test_bad_input_does_not_replace_output(self):
        self.source.write_text('{"valid": true}\nnot json\n')
        self.output.write_text('existing')
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(':2:', result.stderr)
        self.assertEqual(self.output.read_text(), 'existing')

    def test_rejects_non_objects_and_missing_seed(self):
        self.source.write_text('[]\n')
        self.assertIn('expected a JSON object', self.run_cli().stderr)
        self.assertIn('requires --seed', self.run_cli('--shuffle').stderr)

    def test_rejects_overwriting_input(self):
        result = subprocess.run([sys.executable, '-m', 'dataset_tools', str(self.source), str(self.source)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('different paths', result.stderr)


if __name__ == '__main__':
    unittest.main()
