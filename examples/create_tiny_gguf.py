"""Create a synthetic structural example, NOT a working inference model."""
import argparse
from pathlib import Path
import struct


def string(text):
    value = text.encode('utf-8')
    return struct.pack('<Q', len(value)) + value


def metadata(key, value):
    return string(key) + struct.pack('<I', 8) + string(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='New output path; never overwritten')
    args = p.parse_args()
    pairs = [metadata('general.architecture', 'llama'),
             metadata('general.name', 'synthetic example'),
             metadata('general.description', 'Example identity: DemoAI. Synthetic test.'),
             metadata('general.license', 'synthetic example; not model weights'),
             metadata('tokenizer.chat_template', '{{ messages }}')]
    header = b'GGUF' + struct.pack('<IQQ', 3, 1, len(pairs)) + b''.join(pairs)
    tensor = string('example.weight') + struct.pack('<IQIQ', 1, 8, 0, 0)
    data = header + tensor
    data += b'\0' * ((-len(data)) % 32)
    data += struct.pack('<8f', *range(8))
    with args.output.open('xb') as out:
        out.write(data)
    print('Created a structural example; it is not an inference-ready model.')


if __name__ == '__main__':
    main()
