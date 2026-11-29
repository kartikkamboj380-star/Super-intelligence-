"""CLI for inspecting and cautiously editing GGUF without loading weights."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from . import __version__
from .format import GGUFError, Reader, TENSOR_TYPES, copy_range, hash_range

TEXT_KEYS = ('general.name', 'general.description', 'tokenizer.chat_template')
TOKEN_KEYS = tuple('tokenizer.ggml.' + name + '_token_id' for name in ('bos', 'eos', 'unk', 'pad'))
EDITABLE = TEXT_KEYS + TOKEN_KEYS


def positive(value):
    try:
        n = int(value)
        if n < 1:
            raise ValueError
        return n
    except ValueError as exc:
        raise argparse.ArgumentTypeError('must be a positive integer') from exc


def file_id(f):
    s = os.fstat(f.fileno())
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def ensure_unchanged(f, before):
    if file_id(f) != before:
        raise GGUFError('input changed during processing; output was not published')


def distinct(paths):
    paths = [Path(p) for p in paths if p is not None]
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path.resolve() == other.resolve() or (path.exists() and other.exists() and os.path.samefile(path, other)):
                raise GGUFError('input, output, backup and report paths must be distinct')


def check_new(path):
    if os.path.lexists(path):
        raise GGUFError(f'destination already exists: {path}')
    if not path.parent.is_dir():
        raise GGUFError(f'destination directory does not exist: {path.parent}')


def temp_for(path):
    fd, name = tempfile.mkstemp(prefix='.gguf-tools-', suffix='.tmp', dir=path.parent)
    os.close(fd)
    return Path(name)


def publish(temp, target):
    # Same-directory hard link is atomic and refuses replacement even in a race.
    # Filesystems without hard-link support fail closed rather than clobbering.
    os.link(temp, target)
    temp.unlink()


def checksum(f, size, chunk):
    return hash_range(f, 0, size, chunk)


def expected_hash(value):
    if not re.fullmatch('[0-9a-fA-F]{64}', value):
        raise argparse.ArgumentTypeError('expected a 64-digit SHA-256 hex digest')
    return value.lower()


def write_report(path, data):
    if not path:
        return
    path = Path(path)
    check_new(path)
    temp = temp_for(path)
    try:
        with temp.open('w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write('\n')
        publish(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def create_backup(src, target, size, chunk, expected):
    target = Path(target)
    check_new(target)
    temp = temp_for(target)
    try:
        digest = hashlib.sha256()
        with temp.open('wb') as out:
            copy_range(src, out, 0, size, chunk, digest)
        if digest.hexdigest() != expected:
            raise GGUFError('source changed while backing up')
        with temp.open('rb') as f:
            if checksum(f, size, chunk) != expected:
                raise GGUFError('backup checksum mismatch')
        publish(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def report_base(action):
    return {'tool_version': __version__, 'operation': action,
            'timestamp_utc': datetime.now(timezone.utc).isoformat()}


def inspect(args):
    with Path(args.input).open('rb') as f:
        before = file_id(f)
        model = Reader(f)
        meta = [{'key': e.key, 'type': e.type, 'value': e.summary} for e in model.entries]
        data = {'version': model.version, 'file_bytes': model.size, 'alignment': model.alignment,
                'metadata': meta, 'tensor_count': len(model.tensors),
                'tensor_data_offset': model.data_start,
                'known_tensor_sizes': sum(t.size is not None for t in model.tensors),
                'unknown_tensor_sizes': sum(t.size is None for t in model.tensors),
                'tensor_types': {str(key): value for key, value in sorted(Counter(t.type for t in model.tensors).items())},
                'warnings': model.warnings,
                'validation_scope': 'structural checks; known tensor size bounds only; not model compatibility or tensor values'}
        if args.show:
            data['selected_strings'] = {key: model.get_text(key, args.max_text_bytes) for key in args.show}
        if args.find_text:
            if not args.show:
                raise GGUFError('--find-text requires at least one --show key')
            data['literal_matches'] = {key: text.count(args.find_text) for key, text in data['selected_strings'].items()}
        if args.tensors:
            data['tensors'] = [{'name': t.name, 'dimensions': t.dims, 'type': t.type,
                                'type_name': TENSOR_TYPES[t.type][0] if t.type in TENSOR_TYPES else 'unknown',
                                'offset': t.offset, 'size': t.size} for t in model.tensors]
        if args.sha256 or args.expect_sha256:
            data['sha256'] = checksum(f, model.size, args.chunk_bytes)
            if args.expect_sha256 and data['sha256'] != args.expect_sha256:
                raise GGUFError('SHA-256 does not match expected digest')
        if args.tensor_hash:
            data['tensor_data_sha256'] = hash_range(f, model.data_start, model.size - model.data_start, args.chunk_bytes)
        ensure_unchanged(f, before)
        print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def edit(args):
    src, out = Path(args.input), Path(args.output)
    backup = Path(args.backup) if args.backup else None
    report = Path(args.report) if args.report else None
    value_file = Path(args.set_file) if args.set_file else None
    distinct([src, out, backup, report, value_file])
    for path in (out, backup, report):
        if path:
            check_new(path)
    if args.key == 'tokenizer.chat_template' and not args.confirm_template_edit:
        raise GGUFError('chat templates can break inference: pass --confirm-template-edit to proceed')
    if args.key in TOKEN_KEYS and not args.confirm_tokenizer_edit:
        raise GGUFError('token IDs can break inference: pass --confirm-tokenizer-edit to proceed')
    if args.key in TOKEN_KEYS and args.token_id is None:
        raise GGUFError('token ID keys require --token-id')
    if args.key in TEXT_KEYS and args.token_id is not None:
        raise GGUFError('--token-id requires a supported token ID key')
    if (value_file or args.token_id is not None) and args.replace_with:
        raise GGUFError('--replace-with can only be used with --find')
    with src.open('rb') as f:
        initial = file_id(f)
        model = Reader(f)
        entry = model.entry(args.key)
        if not entry:
            raise GGUFError('editable key must already exist')
        if args.key in TOKEN_KEYS:
            if entry.type != 4:
                raise GGUFError('token ID must have uint32 type')
            tokens = model.entry('tokenizer.ggml.tokens')
            if not tokens or tokens.type != 9 or tokens.summary['array_type'] != 8:
                raise GGUFError('tokenizer.ggml.tokens must be a string array')
            if args.token_id < 0 or args.token_id >= tokens.summary['count'] or args.token_id > 0xffffffff:
                raise GGUFError('token ID is outside the tokenizer vocabulary')
            original = entry.summary
            replacement = args.token_id
            if original == replacement:
                raise GGUFError('replacement does not change the value')
            new_value = struct.pack('<I', replacement)
            old_value_bytes, new_value_bytes = 4, 4
            matches = None
        else:
            if entry.type != 8:
                raise GGUFError('editable key must have string type')
            original = model.get_text(args.key, args.max_text_bytes)
            if value_file:
                with value_file.open('rb') as content:
                    replacement = content.read(args.max_text_bytes + 1)
                if len(replacement) > args.max_text_bytes:
                    raise GGUFError('replacement file exceeds --max-text-bytes')
                replacement = replacement.decode('utf-8')
                matches = None
            else:
                if not args.find:
                    raise GGUFError('--find must not be empty')
                matches = original.count(args.find)
                if matches != 1:
                    raise GGUFError(f'--find must match exactly once; found {matches}')
                replacement = original.replace(args.find, args.replace_with, 1)
            if replacement == original:
                raise GGUFError('replacement does not change the value')
            encoded = replacement.encode('utf-8')
            if len(encoded) > args.max_text_bytes:
                raise GGUFError('replacement exceeds --max-text-bytes')
            new_value = struct.pack('<Q', len(encoded)) + encoded
            old_value_bytes, new_value_bytes = len(original.encode('utf-8')), len(encoded)
        print('Hashing input; this reads the complete model.', file=sys.stderr, flush=True)
        input_hash = checksum(f, model.size, args.chunk_bytes)
        if args.expect_sha256 and input_hash != args.expect_sha256:
            raise GGUFError('SHA-256 does not match expected digest')
        if backup:
            print('Creating and verifying backup.', file=sys.stderr, flush=True)
            create_backup(f, backup, model.size, args.chunk_bytes, input_hash)
        temp = temp_for(out)
        try:
            print('Writing edited model and verifying tensor data.', file=sys.stderr, flush=True)
            old_tensor_hash = hashlib.sha256()
            with temp.open('wb') as target:
                copy_range(f, target, 0, entry.value_start, args.chunk_bytes)
                target.write(new_value)
                copy_range(f, target, entry.end, model.tensor_info_end - entry.end, args.chunk_bytes)
                padding = (-target.tell()) % model.alignment
                target.write(b'\0' * padding)
                copy_range(f, target, model.data_start, model.size - model.data_start, args.chunk_bytes, old_tensor_hash)
            ensure_unchanged(f, initial)
            with temp.open('rb') as output:
                updated = Reader(output)
                edited_value = updated.entry(args.key).summary if args.key in TOKEN_KEYS else updated.get_text(args.key, args.max_text_bytes)
                if edited_value != replacement:
                    raise GGUFError('edited metadata verification failed')
                if model.tensor_signature() != updated.tensor_signature():
                    raise GGUFError('tensor descriptor verification failed')
                new_tensor_hash = hash_range(output, updated.data_start, updated.size - updated.data_start, args.chunk_bytes)
                if new_tensor_hash != old_tensor_hash.hexdigest():
                    raise GGUFError('tensor data checksum mismatch')
                output_hash = checksum(output, updated.size, args.chunk_bytes)
            ensure_unchanged(f, initial)
            log = report_base('edit')
            log.update({'input': str(src), 'output': str(out), 'backup': str(backup) if backup else None,
                        'key': args.key, 'old_value_bytes': old_value_bytes, 'new_value_bytes': new_value_bytes,
                        'old_token_id': original if args.key in TOKEN_KEYS else None,
                        'new_token_id': replacement if args.key in TOKEN_KEYS else None,
                        'matches': matches, 'input_sha256': input_hash, 'output_sha256': output_hash,
                        'tensor_data_sha256': new_tensor_hash, 'tensor_count': len(model.tensors)})
            publish(temp, out)
            write_report(report, log)
            print(json.dumps(log, indent=2))
        finally:
            temp.unlink(missing_ok=True)


def backup_command(args):
    src, dst = Path(args.input), Path(args.output)
    distinct([src, dst])
    check_new(dst)
    with src.open('rb') as f:
        initial = file_id(f)
        model = Reader(f)
        print('Hashing and backing up model.', file=sys.stderr, flush=True)
        digest = checksum(f, model.size, args.chunk_bytes)
        if args.expect_sha256 and args.expect_sha256 != digest:
            raise GGUFError('SHA-256 does not match expected digest')
        create_backup(f, dst, model.size, args.chunk_bytes, digest)
        ensure_unchanged(f, initial)
    print(json.dumps({'operation': 'backup', 'output': str(dst), 'sha256': digest}, indent=2))


def external(args):
    src, dst, tool = Path(args.input), Path(args.output), Path(args.tool)
    report = Path(args.report) if args.report else None
    distinct([src, dst, tool, report])
    check_new(dst)
    if report:
        check_new(report)
    if not tool.is_file():
        raise GGUFError('external tool path is not a file')
    if args.command == 'quantize' and not src.is_file():
        raise GGUFError('quantization input must be a GGUF file')
    if args.command == 'convert' and not src.is_dir():
        raise GGUFError('conversion input must be a local model directory')
    with tool.open('rb') as tool_file:
        tool_stat = file_id(tool_file)
        tool_hash = checksum(tool_file, tool_stat[2], args.chunk_bytes)
        ensure_unchanged(tool_file, tool_stat)
    original = None
    source_file = None
    try:
        if args.command == 'quantize':
            source_file = src.open('rb')
            original_id = file_id(source_file)
            original = Reader(source_file)
            original_hash = checksum(source_file, original.size, args.chunk_bytes)
            if args.expect_sha256 and args.expect_sha256 != original_hash:
                raise GGUFError('SHA-256 does not match expected digest')
        temp = temp_for(dst)
        temp.unlink()  # external tools create the path
        try:
            if args.command == 'quantize':
                cmd = [str(tool.resolve()), str(src.resolve()), str(temp.resolve()), args.type]
                if args.threads:
                    cmd.append(str(args.threads))
            else:
                cmd = [sys.executable, str(tool.resolve()), str(src.resolve()), '--outfile', str(temp.resolve()), '--outtype', args.outtype]
            print('Running external tool; logs follow on stderr.', file=sys.stderr, flush=True)
            result = subprocess.run(cmd, stdout=sys.stderr, stderr=sys.stderr, check=False)
            if result.returncode:
                raise GGUFError(f'external tool failed with exit code {result.returncode}')
            if not temp.is_file() or temp.is_symlink():
                raise GGUFError('external tool did not create a regular output file')
            with temp.open('rb') as out:
                model = Reader(out)
                architecture = model.entry('general.architecture')
                if not model.tensors or not architecture or architecture.type != 8:
                    raise GGUFError('output has no tensors or architecture')
                if original:
                    old_arch = original.entry('general.architecture')
                    if not old_arch or old_arch.type != 8 or model.tensor_signature() != original.tensor_signature() or model.get_text('general.architecture', 4096) != original.get_text('general.architecture', 4096):
                        raise GGUFError('quantized output architecture or tensor names/shapes differ')
                    ensure_unchanged(source_file, original_id)
                out_hash = checksum(out, model.size, args.chunk_bytes)
            log = report_base(args.command)
            log.update({'input': str(src), 'output': str(dst), 'external_tool': str(tool.resolve()),
                        'external_tool_sha256': tool_hash,
                        'output_sha256': out_hash, 'tensor_count': len(model.tensors),
                        'architecture': architecture.summary,
                        'quantization_type': args.type if original else None,
                        'output_type': args.outtype if not original else None,
                        'input_sha256': original_hash if original else None})
            publish(temp, dst)
            write_report(report, log)
            print(json.dumps(log, indent=2))
        finally:
            temp.unlink(missing_ok=True)
    finally:
        if source_file:
            source_file.close()


def build_parser():
    parser = argparse.ArgumentParser(description='Inspect and cautiously process little-endian GGUF models.')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('inspect', 'validate'):
        p = sub.add_parser(name, help='Read metadata and structurally validate GGUF')
        p.add_argument('input')
        p.add_argument('--show', action='append', default=[], metavar='KEY', help='Show full string value for a key')
        p.add_argument('--find-text', help='Count an exact string in each --show value')
        p.add_argument('--tensors', action='store_true', help='List tensor descriptors (not weights)')
        p.add_argument('--sha256', action='store_true', help='Compute whole-file SHA-256')
        p.add_argument('--tensor-hash', action='store_true', help='Compute SHA-256 of entire tensor data region')
        p.add_argument('--expect-sha256', type=expected_hash)
        p.add_argument('--max-text-bytes', type=positive, default=1048576)
        p.add_argument('--chunk-bytes', type=positive, default=1048576)
        p.set_defaults(func=inspect)
    p = sub.add_parser('edit', help='Write a new model with one selected metadata string changed')
    p.add_argument('input'); p.add_argument('output')
    p.add_argument('--key', choices=EDITABLE, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--find', help='Exact text to replace (must occur exactly once)')
    group.add_argument('--set-file', help='UTF-8 file containing the entire new value')
    group.add_argument('--token-id', type=int, help='New special-token ID (checked against vocabulary size)')
    p.add_argument('--replace-with', default='', help='Replacement text for --find (default: empty)')
    p.add_argument('--confirm-template-edit', action='store_true')
    p.add_argument('--confirm-tokenizer-edit', action='store_true')
    p.add_argument('--backup'); p.add_argument('--report')
    p.add_argument('--expect-sha256', type=expected_hash)
    p.add_argument('--max-text-bytes', type=positive, default=1048576)
    p.add_argument('--chunk-bytes', type=positive, default=1048576)
    p.set_defaults(func=edit)
    p = sub.add_parser('backup', help='Create a new checksum-verified copy')
    p.add_argument('input'); p.add_argument('output')
    p.add_argument('--expect-sha256', type=expected_hash)
    p.add_argument('--chunk-bytes', type=positive, default=1048576)
    p.set_defaults(func=backup_command)
    p = sub.add_parser('quantize', help='Run an installed llama-quantize executable')
    p.add_argument('input'); p.add_argument('output'); p.add_argument('--tool', required=True)
    p.add_argument('--type', required=True, type=quant_type)
    p.add_argument('--threads', type=positive); p.add_argument('--expect-sha256', type=expected_hash)
    p.add_argument('--report'); p.add_argument('--chunk-bytes', type=positive, default=1048576)
    p.set_defaults(func=external)
    p = sub.add_parser('convert', help='Run an installed llama.cpp HF-to-GGUF converter')
    p.add_argument('input', help='Local Hugging Face model directory'); p.add_argument('output')
    p.add_argument('--tool', required=True, help='Path to convert_hf_to_gguf.py')
    p.add_argument('--outtype', choices=('f32', 'f16', 'bf16'), default='f16')
    p.add_argument('--report'); p.add_argument('--chunk-bytes', type=positive, default=1048576)
    p.set_defaults(func=external)
    return parser


def quant_type(value):
    if not re.fullmatch(r'[A-Za-z0-9_]{1,32}', value):
        raise argparse.ArgumentTypeError('quantization type must contain only letters, numbers or underscore')
    return value


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (GGUFError, OSError, UnicodeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'error: {exc}\n')
    except KeyboardInterrupt:
        parser.exit(130, 'interrupted; staging files cleaned up where possible\n')


if __name__ == '__main__':
    main()
