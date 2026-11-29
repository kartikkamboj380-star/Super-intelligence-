import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from gguf_tools.format import Reader


def s(value):
    value = value.encode('utf-8')
    return struct.pack('<Q', len(value)) + value


def kv(key, typ, value):
    return s(key) + struct.pack('<I', typ) + value


def fixture(path, *, version=3, description='ChatGPT introductory text', tensor_size=32):
    metadata = [
        kv('general.architecture', 8, s('llama')),
        kv('general.name', 8, s('example')),
        kv('general.description', 8, s(description)),
        kv('general.license', 8, s('example license')),
        kv('general.alignment', 4, struct.pack('<I', 32)),
        kv('tokenizer.chat_template', 8, s('AI identity {{ messages }}')),
        kv('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, 3) + s('a') + s('b') + s('c')),
        kv('tokenizer.ggml.bos_token_id', 4, struct.pack('<I', 1)),
    ]
    header = b'GGUF' + struct.pack('<IQQ', version, 1, len(metadata)) + b''.join(metadata)
    # I8, permits a configurable sparse payload for memory tests.
    info = s('test.weight') + struct.pack('<IQIQ', 1, tensor_size, 24, 0)
    prefix = header + info
    prefix += bytes((-len(prefix)) % 32)
    with path.open('wb') as out:
        out.write(prefix)
        out.truncate(len(prefix) + tensor_size)


class GGUFTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'model.gguf'
        self.output = self.root / 'out.gguf'
        fixture(self.source)

    def run_tool(self, *args, **kwargs):
        return subprocess.run([sys.executable, '-m', 'gguf_tools', *map(str, args)], capture_output=True, text=True, **kwargs)

    def read_model(self, path):
        with path.open('rb') as f:
            model = Reader(f)
            return model, model.get_text('general.description', 1024), f.read()

    def test_inspect_and_verify_hashes_and_tokenizer(self):
        sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        result = self.run_tool('inspect', self.source, '--sha256', '--expect-sha256', sha, '--show', 'tokenizer.chat_template', '--find-text', 'identity', '--tensors')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data['sha256'], sha)
        self.assertEqual(data['tensor_count'], 1)
        self.assertEqual(data['literal_matches']['tokenizer.chat_template'], 1)
        self.assertEqual(data['selected_strings']['tokenizer.chat_template'], 'AI identity {{ messages }}')
        tokens = next(e for e in data['metadata'] if e['key'] == 'tokenizer.ggml.tokens')
        self.assertEqual(tokens['value']['count'], 3)
        self.assertNotEqual(self.run_tool('validate', self.source, '--expect-sha256', '0'*64).returncode, 0)

    def test_edit_backup_and_weight_integrity(self):
        backup, report = self.root / 'backup.gguf', self.root / 'report.json'
        before = self.source.read_bytes()
        result = self.run_tool('edit', self.source, self.output, '--key', 'general.description', '--find', 'ChatGPT ', '--backup', backup, '--report', report, '--chunk-bytes', '17')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(backup.read_bytes(), before)
        with self.source.open('rb') as a, self.output.open('rb') as b:
            old, new = Reader(a), Reader(b)
            self.assertEqual(new.get_text('general.description', 1024), 'introductory text')
            self.assertEqual(old.get_text('general.license', 1024), new.get_text('general.license', 1024))
            self.assertEqual(old.tensor_signature(), new.tensor_signature())
            a.seek(old.data_start); b.seek(new.data_start)
            self.assertEqual(a.read(), b.read())
        log = json.loads(report.read_text())
        self.assertEqual(log['input_sha256'], hashlib.sha256(before).hexdigest())
        self.assertEqual(log['output_sha256'], hashlib.sha256(self.output.read_bytes()).hexdigest())

    def test_template_and_token_id_require_confirmation(self):
        base = ('edit', self.source, self.output, '--key', 'tokenizer.chat_template', '--find', 'AI identity ')
        self.assertNotEqual(self.run_tool(*base).returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.run_tool(*base, '--confirm-template-edit').returncode, 0)
        with self.output.open('rb') as f:
            self.assertEqual(Reader(f).get_text('tokenizer.chat_template', 100), '{{ messages }}')
        self.output.unlink()
        base = ('edit', self.source, self.output, '--key', 'tokenizer.ggml.bos_token_id', '--token-id', '2')
        self.assertNotEqual(self.run_tool(*base).returncode, 0)
        self.assertEqual(self.run_tool(*base, '--confirm-tokenizer-edit').returncode, 0)
        with self.output.open('rb') as f:
            self.assertEqual(Reader(f).entry('tokenizer.ggml.bos_token_id').summary, 2)
        self.output.unlink()
        self.assertNotEqual(self.run_tool('edit', self.source, self.output, '--key', 'tokenizer.ggml.bos_token_id', '--token-id', '3', '--confirm-tokenizer-edit').returncode, 0)

    def test_edit_failures_never_overwrite(self):
        self.output.write_text('existing')
        cmd = ('edit', self.source, self.output, '--key', 'general.description', '--find', 'ChatGPT')
        self.assertNotEqual(self.run_tool(*cmd).returncode, 0)
        self.assertEqual(self.output.read_text(), 'existing')
        self.output.unlink()
        self.assertNotEqual(self.run_tool('edit', self.source, self.source, '--key', 'general.description', '--find', 'ChatGPT').returncode, 0)
        self.assertNotEqual(self.run_tool('edit', self.source, self.output, '--key', 'general.license', '--find', 'license').returncode, 0)
        self.assertNotEqual(self.run_tool('edit', self.source, self.output, '--key', 'general.description', '--find', 'absent').returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob('.gguf-tools-*')))

    def test_malformed_truncation_version_and_duplicate(self):
        before = self.source.read_bytes()
        for data in [b'broken', before[:10], before[:-1], before[:4] + struct.pack('<I', 1) + before[8:]]:
            self.source.write_bytes(data)
            self.assertNotEqual(self.run_tool('validate', self.source).returncode, 0)
        self.source.write_bytes(before)
        self.assertEqual(self.run_tool('validate', self.source).returncode, 0)
        self.source.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, 2) + kv('same', 8, s('x')) * 2)
        self.assertNotEqual(self.run_tool('validate', self.source).returncode, 0)

    def test_set_file_and_exact_match_guards(self):
        new = self.root / 'description.txt'
        new.write_text('A completely different description', encoding='utf-8')
        result = self.run_tool('edit', self.source, self.output, '--key', 'general.description', '--set-file', new)
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.output.open('rb') as stream:
            self.assertEqual(Reader(stream).get_text('general.description', 1024), new.read_text())
        self.output.unlink()
        fixture(self.source, description='repeat repeat')
        self.assertNotEqual(self.run_tool('edit', self.source, self.output, '--key', 'general.description', '--find', 'repeat').returncode, 0)
        self.assertFalse(self.output.exists())

    def test_tokenizer_warnings_and_unknown_tensor_type(self):
        data = self.source.read_bytes()
        data = data.replace(kv('tokenizer.ggml.bos_token_id', 4, struct.pack('<I', 1)),
                            kv('tokenizer.ggml.bos_token_id', 4, struct.pack('<I', 99)))
        data = data.replace(s('test.weight') + struct.pack('<IQIQ', 1, 32, 24, 0),
                            s('test.weight') + struct.pack('<IQIQ', 1, 32, 999, 0))
        self.source.write_bytes(data)
        result = self.run_tool('validate', self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        info = json.loads(result.stdout)
        self.assertEqual(info['unknown_tensor_sizes'], 1)
        self.assertTrue(any('outside' in warning for warning in info['warnings']))
        self.assertTrue(any('unverified' in warning for warning in info['warnings']))

    def test_external_invalid_output_and_shape_mismatch(self):
        tool = self.root / 'badquant'
        tool.write_text('#!/usr/bin/env python3\nimport sys\nopen(sys.argv[2], "wb").write(b"bad")\n')
        tool.chmod(0o755)
        result = self.run_tool('quantize', self.source, self.output, '--tool', tool, '--type', 'Q4_0')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        other = self.root / 'other.gguf'
        fixture(other, tensor_size=64)
        tool.write_text('#!/usr/bin/env python3\nimport shutil, sys\nshutil.copyfile(' + repr(str(other)) + ', sys.argv[2])\n')
        result = self.run_tool('quantize', self.source, self.output, '--tool', tool, '--type', 'Q4_0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('tensor names/shapes differ', result.stderr)
        self.assertFalse(self.output.exists())

    def test_version_two_and_backup(self):
        fixture(self.source, version=2)
        self.assertEqual(self.run_tool('validate', self.source).returncode, 0)
        result = self.run_tool('backup', self.source, self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.source.read_bytes(), self.output.read_bytes())
        self.assertNotEqual(self.run_tool('backup', self.source, self.output).returncode, 0)

    def test_external_wrappers_and_failures_with_mock_tools(self):
        quant = self.root / 'quantizer'
        quant.write_text('#!/usr/bin/env python3\nimport shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])\n')
        quant.chmod(0o755)
        result = self.run_tool('quantize', self.source, self.output, '--tool', quant, '--type', 'Q4_0', '--threads', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_bytes(), self.source.read_bytes())
        self.output.unlink()
        converter = self.root / 'convert.py'
        converter.write_text('import shutil, sys\nshutil.copyfile(sys.argv[1] + "/model.gguf", sys.argv[sys.argv.index("--outfile")+1])\n')
        result = self.run_tool('convert', self.root, self.output, '--tool', converter)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.output.unlink()
        quant.write_text('#!/usr/bin/env python3\nimport sys\nopen(sys.argv[2], "w").write("broken")\nsys.exit(2)\n')
        self.assertNotEqual(self.run_tool('quantize', self.source, self.output, '--tool', quant, '--type', 'Q4_0').returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob('.gguf-tools-*')))

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux address-space limit')
    def test_large_payload_under_memory_limit(self):
        import resource
        fixture(self.source, tensor_size=70 * 1024 * 1024)
        def limit():
            resource.setrlimit(resource.RLIMIT_AS, (64 * 1024 * 1024, 64 * 1024 * 1024))
        result = self.run_tool('edit', self.source, self.output, '--key', 'general.name', '--find', 'example', '--replace-with', 'renamed', '--chunk-bytes', '65536', preexec_fn=limit)
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.source.open('rb') as a, self.output.open('rb') as b:
            old, new = Reader(a), Reader(b)
            self.assertEqual(old.size - old.data_start, new.size - new.data_start)
        self.assertEqual(json.loads(result.stdout)['tensor_count'], 1)


if __name__ == '__main__':
    unittest.main()
