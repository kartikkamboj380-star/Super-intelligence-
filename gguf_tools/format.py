"""Bounded GGUF v2/v3 structural reader. Never reads tensor payload into RAM."""
import codecs
from dataclasses import dataclass
import hashlib
import math
import os
import struct


class GGUFError(ValueError):
    pass


# Metadata scalar type -> struct format. Type numbers follow the GGUF spec.
SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
           6: 'f', 7: 'B', 10: 'Q', 11: 'q', 12: 'd'}
# Only sizes we can verify without guessing quantization layouts.
TENSOR_TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2),
                2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20),
                6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24),
                8: ('Q8_0', 32, 34), 24: ('I8', 1, 1),
                25: ('I16', 1, 2), 26: ('I32', 1, 4),
                27: ('I64', 1, 8), 28: ('F64', 1, 8), 30: ('BF16', 1, 2)}
MAX_ITEMS = 1_000_000
MAX_KEY = 65535
MAX_ALIGNMENT = 1024 * 1024


@dataclass
class Entry:
    key: str
    type: int
    start: int
    value_start: int
    end: int
    summary: object


@dataclass
class Tensor:
    name: str
    dims: tuple
    type: int
    offset: int
    size: object


class Reader:
    def __init__(self, f):
        self.f = f
        self.size = os.fstat(f.fileno()).st_size
        self.entries = []
        self.tensors = []
        self.parse()

    def need(self, n):
        if n < 0 or n > self.size - self.f.tell():
            raise GGUFError('unexpected end of file')

    def read(self, n):
        self.need(n)
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError('unexpected end of file')
        return b

    def unpack(self, code):
        return struct.unpack('<' + code, self.read(struct.calcsize('<' + code)))[0]

    def skip(self, n):
        self.need(n)
        self.f.seek(n, 1)

    def string(self, limit, capture=True):
        n = self.unpack('Q')
        self.need(n)
        if capture:
            if n > limit:
                raise GGUFError('string exceeds configured limit')
            try:
                return self.read(n).decode('utf-8')
            except UnicodeDecodeError as exc:
                raise GGUFError('invalid UTF-8 string') from exc
        # Strings are checked in bounded blocks; avoids loading tokenizer vocab.
        decoder = codecs.getincrementaldecoder('utf-8')('strict')
        try:
            while n:
                data = self.read(min(n, 65536))
                decoder.decode(data)
                n -= len(data)
            decoder.decode(b'', final=True)
        except UnicodeDecodeError as exc:
            raise GGUFError('invalid UTF-8 string') from exc
        return None

    def value(self, typ, depth=0, summarize=True):
        if typ in SCALARS:
            value = self.unpack(SCALARS[typ])
            if typ == 7 and value not in (0, 1):
                raise GGUFError('invalid bool value')
            if isinstance(value, float) and not math.isfinite(value):
                # Represent non-finite metadata safely in JSON, without modifying it.
                return repr(value)
            return bool(value) if typ == 7 else value
        if typ == 8:
            start = self.f.tell()
            n = self.unpack('Q')
            self.f.seek(start)
            if summarize and n <= 4096:
                return self.string(4096)
            self.string(0, capture=False)
            return {'string_bytes': n}
        if typ == 9:
            if depth >= 8:
                raise GGUFError('metadata arrays nested too deeply')
            element = self.unpack('I')
            count = self.unpack('Q')
            if element not in SCALARS and element not in (8, 9):
                raise GGUFError(f'unknown array element type {element}')
            if count > self.size - self.f.tell():
                raise GGUFError('array count exceeds remaining file size')
            if element in SCALARS and element != 7:
                self.skip(count * struct.calcsize('<' + SCALARS[element]))
            else:
                for _ in range(count):
                    self.value(element, depth + 1, False)
            return {'array_type': element, 'count': count}
        raise GGUFError(f'unknown metadata type {typ}')

    def parse(self):
        if self.read(4) != b'GGUF':
            raise GGUFError('not a GGUF file')
        self.version = self.unpack('I')
        if self.version not in (2, 3):
            raise GGUFError('only little-endian GGUF versions 2 and 3 are supported')
        tensor_count, metadata_count = self.unpack('Q'), self.unpack('Q')
        if tensor_count > MAX_ITEMS or metadata_count > MAX_ITEMS:
            raise GGUFError('unreasonable metadata or tensor count')
        keys = set()
        for _ in range(metadata_count):
            start = self.f.tell()
            key = self.string(MAX_KEY)
            if not key or key in keys:
                raise GGUFError('empty or duplicate metadata key')
            keys.add(key)
            typ = self.unpack('I')
            value_start = self.f.tell()
            summary = self.value(typ)
            self.entries.append(Entry(key, typ, start, value_start, self.f.tell(), summary))
        self.tensor_info_start = self.f.tell()
        names = set()
        for _ in range(tensor_count):
            name = self.string(64)
            if not name or name in names:
                raise GGUFError('empty or duplicate tensor name')
            names.add(name)
            n = self.unpack('I')
            if n < 1 or n > 4:
                raise GGUFError('unsupported tensor dimension count')
            dims = tuple(self.unpack('Q') for _ in range(n))
            if any(d == 0 for d in dims):
                raise GGUFError('zero tensor dimension')
            typ, offset = self.unpack('I'), self.unpack('Q')
            info = TENSOR_TYPES.get(typ)
            size = None
            if info:
                _, block, block_bytes = info
                if dims[0] % block:
                    raise GGUFError(f'invalid block dimension for tensor {name}')
                size = math.prod(dims) // block * block_bytes
            self.tensors.append(Tensor(name, dims, typ, offset, size))
        self.tensor_info_end = self.f.tell()
        alignment_entry = next((e for e in self.entries if e.key == 'general.alignment'), None)
        if alignment_entry and alignment_entry.type != 4:
            raise GGUFError('general.alignment must be uint32')
        self.alignment = alignment_entry.summary if alignment_entry else 32
        if not isinstance(self.alignment, int) or self.alignment < 8 or self.alignment % 8 or self.alignment > MAX_ALIGNMENT:
            raise GGUFError('invalid or unsupported alignment')
        self.data_start = (self.tensor_info_end + self.alignment - 1) // self.alignment * self.alignment
        if self.data_start > self.size:
            raise GGUFError('missing alignment padding')
        self.warnings = []
        arch = self.entry('general.architecture')
        if not arch or arch.type != 8:
            self.warnings.append('general.architecture missing or not a string')
        tokens = self.entry('tokenizer.ggml.tokens')
        if tokens and (tokens.type != 9 or tokens.summary['array_type'] != 8):
            self.warnings.append('tokenizer.ggml.tokens is not a string array')
        for key in ('bos', 'eos', 'unk', 'pad'):
            token = self.entry('tokenizer.ggml.' + key + '_token_id')
            if token and token.type != 4:
                self.warnings.append(token.key + ' is not uint32')
            elif token and tokens and tokens.type == 9 and tokens.summary['array_type'] == 8 and token.summary >= tokens.summary['count']:
                self.warnings.append(token.key + ' is outside the token array')
        if any(t.size is None for t in self.tensors):
            self.warnings.append('one or more tensor types have unverified sizes')
        ordered = sorted(self.tensors, key=lambda t: t.offset)
        available = self.size - self.data_start
        for i, tensor in enumerate(ordered):
            if tensor.offset % self.alignment or tensor.offset >= available:
                raise GGUFError(f'invalid data offset for tensor {tensor.name}')
            end = ordered[i + 1].offset if i + 1 < len(ordered) else available
            if end <= tensor.offset or (tensor.size is not None and tensor.size > end - tensor.offset):
                raise GGUFError(f'overlapping or truncated tensor {tensor.name}')

    def entry(self, key):
        return next((entry for entry in self.entries if entry.key == key), None)

    def get_text(self, key, max_bytes):
        entry = self.entry(key)
        if not entry or entry.type != 8:
            raise GGUFError(f'{key} is missing or not a string')
        self.f.seek(entry.value_start)
        return self.string(max_bytes)

    def tensor_signature(self):
        digest = hashlib.sha256()
        for t in sorted(self.tensors, key=lambda tensor: tensor.name):
            digest.update(t.name.encode('utf-8') + b'\0')
            digest.update(struct.pack('<I', len(t.dims)))
            for d in t.dims:
                digest.update(struct.pack('<Q', d))
        return digest.hexdigest()


def copy_range(source, dest, start, length, chunk_size, digest=None):
    source.seek(start)
    while length:
        chunk = source.read(min(length, chunk_size))
        if not chunk:
            raise GGUFError('source changed or was truncated while copying')
        dest.write(chunk)
        if digest is not None:
            digest.update(chunk)
        length -= len(chunk)


def hash_range(source, start, length, chunk_size):
    digest = hashlib.sha256()
    source.seek(start)
    while length:
        data = source.read(min(length, chunk_size))
        if not data:
            raise GGUFError('file truncated while hashing')
        digest.update(data)
        length -= len(data)
    return digest.hexdigest()
