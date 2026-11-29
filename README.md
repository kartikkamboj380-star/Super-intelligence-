# Super-intelligence: GGUF & dataset tools

## GGUF model toolkit

Inspect, structurally validate and cautiously edit GGUF metadata, chat templates and selected special-token IDs without shuffling or loading tensor weights into RAM. Create SHA-256 verified backups and run separately installed llama.cpp conversion/quantization tools. Edits produce new files and check the complete tensor data region; quantization changes weights and may reduce quality. This does **not** remove identity learned in model weights or guarantee preserved coding ability.

**[GGUF guide: safety, Colab, CLI examples, limitations and testing](docs/GGUF.md)**

```bash
python -m gguf_tools --help
python -m gguf_tools inspect /path/to/model.gguf --show tokenizer.chat_template
python -m gguf_tools validate /path/to/model.gguf --sha256 --tensor-hash
```

The existing JSONL dataset toolkit remains available below; its shuffle applies only to dataset records, never GGUF weights.

# Responsible Dataset Tools

A small, CPU-only toolkit for preparing model-independent JSONL datasets for legitimate AI research and training. It streams records through a disk-backed SQLite store, supports reproducible external shuffling and exact deduplication, and makes potentially destructive cleaning opt-in. It has **no runtime dependencies outside Python's standard library**.

> Data transformations can change meaning or obligations. Review data, licenses, cleaning rules and outputs before training or redistribution. This tool does not determine whether data is lawful, safe or properly licensed.

## Features and constraints

- Bounded, incremental input reading; configurable maximum line size and SQLite cache. No whole-dataset in-memory list.
- Global disk-backed shuffle or independently shuffled chunks, both seeded; exact-count train/validation/test splitting after cleaning and deduplication.
- Optional exact duplicate removal, empty-object removal, explicit top-level field removal, and conservative AI-introduction cleaning in selected text fields or assistant messages.
- Optional bounded before/after review snippets and rule-level counts, so changes can be inspected before use.
- JSONL output, line-numbered errors, progress, counts, SHA-256 hashes, and an optional processing manifest.
- Temporary output files prevent a malformed input from replacing an existing output. SQLite and staging files normally get cleaned up on failure or Ctrl-C.

The dataset tool currently supports **UTF-8 JSONL objects only**; no CSV, Parquet, compression, remote streams, nested field selectors, PII detection, semantic/near-duplicate detection, GPU support, or distributed execution. One record must fit in memory. See [Limitations](#limitations) before use.

## Installation

Python 3.9+ and SQLite (normally included with Python) are required. Clone this repository, then either run from the checkout without installing:

```bash
git clone https://github.com/kartikkamboj380-star/Super-intelligence-.git
cd Super-intelligence-
python -m dataset_tools --help
python -m unittest discover -s tests -v
```

Or install locally with `python -m pip install .` and use `dataset-tools --help` or `gguf-tools --help`. No dataset download is included. The only bundled data is a tiny synthetic example.

## Google Colab: copy-paste example

Start a fresh Colab Python notebook, then run this cell. It clones the public repository and processes its synthetic example, without a GPU or Google Drive:

```python
!git clone https://github.com/kartikkamboj380-star/Super-intelligence-.git
%cd /content/Super-intelligence-
!python -m dataset_tools examples/sample.jsonl /content/processed --shuffle --seed 42 --split 0.8,0.1,0.1 --drop-field assistant_name --manifest /content/processed/manifest.json
!cat /content/processed/manifest.json
!python -m unittest discover -s tests -v
```

The example has only three records, so rounding may yield an empty split. Colab's local filesystem is **ephemeral**. Download your outputs or, if you have permission, mount Drive and copy output and the manifest there. Drive storage may be slower and must have sufficient capacity; local `/content` is typically faster but disappears when the runtime resets. Review Colab and Drive privacy terms before uploading sensitive datasets.

For your own authorized dataset, replace the input path in the example. This command uses local temporary disk and processes one line at a time:

```bash
python -m dataset_tools /content/my-data.jsonl /content/result \
  --shuffle-strategy global --seed 123 --split 0.98,0.01,0.01 \
  --deduplicate --cache-mib 4 --max-record-bytes 4194304 \
  --temp-dir /content --manifest /content/result/manifest.json
```

In a notebook shell cell, prefix each shell command with `!` or use `%%bash`. Do not upload restricted datasets to the repository.

## AI introduction removal + shuffle

For a dataset where each line has an assistant answer in a top-level `text` field:

```bash
python -m dataset_tools input.jsonl processed/clean-shuffled.jsonl \
  --intro-mode standard --text-field text --shuffle --seed 42 \
  --manifest processed/manifest.json --review processed/review.jsonl
```

For chat records with a `messages` array of `{ "role": "...", "content": "..." }`, select the array instead. Only messages with the exact role `assistant` and string `content` are cleaned; user and system messages, ordering within each conversation, source fields and other metadata remain untouched. Shuffle moves **whole records**, never individual turns:

```bash
python -m dataset_tools examples/synthetic_chat.jsonl processed/chats.jsonl \
  --messages-field messages --intro-mode standard --shuffle --seed 42 \
  --review processed/review.jsonl --manifest processed/chat-manifest.json
cat processed/review.jsonl
```

The synthetic example includes English and Hindi introductions and a contextual limitation that is deliberately retained. `standard` is opt-in and rule-based, not an AI classifier. It handles a narrow set of sentence-initial identity introductions (e.g. “I'm an AI assistant.”, “I am a large language model.”, “My name is ChatGPT.”, “Hello, I'm ChatGPT, an AI assistant.”, “मैं एक एआई सहायक हूँ।” and “As an AI language model, ”), case-insensitively. Built-in names are ChatGPT, Claude, Gemini, Copilot and Bard. Add a name with `--assistant-name 'Llama-3'` (repeatable; literal text, not regex). Only complete identity sentences followed by whitespace and remaining nonblank text are removed; the `As an AI...` language-model, assistant and chatbot clauses also match. A clause followed by `I`, `my` or `me` is retained to avoid losing personal limitations. At most eight consecutive standard intros are removed. No match is made in the middle of content, on an identity-only value, on arbitrary names, on descriptions like “created by…”, or when the grammar differs. The rules may still remove meaningful content or miss an intro: inspect results and use custom exact prefixes only after reviewing the data. The older `--strip-ai-intros` keeps its original two exact, case-sensitive prefixes.

`--review` is optional and writes at most 20 changed-field examples by default, with input line, field location, rules, and before/after snippets. The report is sampled in input order before shuffle or deduplication; it is not an exhaustive change log. Increase `--review-limit` or `--review-chars` deliberately. **Review files can contain sensitive data**: store them securely and do not commit them. Manifest `statistics.intro_rules` counts rule matches before deduplication, and `cleaned_fields` includes trimming and custom prefix edits. Review counts refer to successfully parsed and serialized input records even if later dropped as duplicates.

For a Colab notebook, after the clone cell above, try the chat example:

```python
!python -m dataset_tools examples/synthetic_chat.jsonl /content/chats.jsonl --messages-field messages --intro-mode standard --shuffle --seed 42 --review /content/review.jsonl --manifest /content/chat-manifest.json
!cat /content/review.jsonl
```

## Usage

Input is one JSON object per UTF-8 line. Blank lines are counted and ignored. JSON arrays/scalars, duplicate keys, non-standard NaN/Infinity, invalid UTF-8, malformed JSON, and lines larger than the limit are errors by default. Use `--on-error skip` only after reviewing the implications: skipped lines are not saved separately. Output is compact UTF-8 JSONL with one object and a newline per record. Whitespace/key serialization may change, but values and record order are otherwise preserved by default.

```bash
# Copy and normalize without changing order or removing fields
python -m dataset_tools examples/sample.jsonl processed/copy.jsonl \
  --manifest processed/copy.manifest.json

# Shuffle all records and split; no cleaning unless explicitly requested
python -m dataset_tools examples/sample.jsonl processed/splits \
  --shuffle --seed 42 --split 0.8,0.1,0.1 \
  --manifest processed/manifest.json

# Inspect a schema first. Explicitly clean only the specified top-level text field.
python -m dataset_tools examples/sample.jsonl processed/clean.jsonl \
  --text-field text --trim-text --remove-prefix 'Introduction: ' \
  --drop-field assistant_name --deduplicate --manifest processed/clean.manifest.json
```

`--split` interprets the output argument as a directory containing `train.jsonl`, `validation.jsonl`, and `test.jsonl`. Ratios must be three nonnegative numbers summing to one. Counts are computed **after** cleaning/deduplication by largest-remainder rounding, with ties in train, validation, test order; ratios therefore cannot always be exact for small inputs. Without shuffling, splits are contiguous and may be biased. With shuffling, they are non-overlapping at the record level, but related records can still leak across splits; group-aware splitting is not supported.

### Options

Run `python -m dataset_tools --help` for the complete CLI. Important options:

| Option | Behavior |
| --- | --- |
| `--shuffle` / `--shuffle-strategy global` | Assign seeded random 128-bit keys and sort all retained records on disk. Requires `--seed`. |
| `--shuffle-strategy chunk --chunk-records N` | Shuffle within successive groups of N retained records; chunks remain in original order. Requires `--seed`. This is not a global shuffle. |
| `--shuffle-strategy none` | Default: preserve input order. Do not supply a seed. |
| `--deduplicate` | Keep the first exact post-cleaning record, comparing SHA-256 hashes of canonical JSON with sorted object keys. Does not detect near duplicates; hash collisions are theoretically possible. |
| `--drop-empty` | Drop empty objects after field removal, not records merely containing empty values. |
| `--drop-field NAME` | Remove an exact top-level field; repeat for multiple fields. Explicitly protected source/license names are refused. |
| `--text-field NAME` | Select an exact top-level string field for text cleaning; repeatable. Defaults to `text` if omitted. Nested fields and non-string values are untouched. |
| `--trim-text` | Trim whitespace at both ends of selected string fields. |
| `--intro-mode none` / `exact` / `standard` | Select no introduction cleaning (default), the two legacy exact prefixes, or the broader documented leading-introduction rules. |
| `--strip-ai-intros` | Legacy alias for `--intro-mode exact`. |
| `--assistant-name NAME` | Add a literal name for standard identity-sentence matching; repeatable and requires `--intro-mode standard`. |
| `--messages-field NAME` | Clean assistant `content` in a top-level messages array; repeatable. If no `--text-field` is given, the default `text` field is disabled when this option is used. |
| `--review PATH` | Write before/after JSONL snippets for review; sensitive and opt-in. `--review-limit` and `--review-chars` bound the count and snippet length. |
| `--remove-prefix TEXT` | Opt in to removing one exact, case-sensitive leading string; repeatable. Only one matching prefix is removed per field and only if content remains. Trim runs first, then selected intro rules; custom prefixes are tried in order only if no intro rule matched. |
| `--on-error fail` / `skip` | Abort on the first invalid line (default), or count and skip invalid/oversized lines. |
| `--max-record-bytes N` | Maximum raw line bytes **including its newline**, default 8 MiB; oversized lines are drained incrementally. |
| `--cache-mib N` | SQLite page-cache target, default 8 MiB; not a total process RAM limit. |
| `--temp-dir DIR` | Existing directory for the temporary SQLite database. SQLite may also use the system temporary directory for sorting. |
| `--progress-every N` | Report input progress every N lines to stderr (default 10,000; 0 disables); a summary is always printed. |
| `--manifest PATH` | Save input/output hashes, paths, counts, and settings as JSON. Paths and custom prefixes may themselves be sensitive. |

Review rules against samples and preserve meaningful instructions, conversation roles, identities when relevant, and attribution. The protected top-level names are `license`, `licence`, `copyright`, `attribution`, `source`, `provenance`, `dataset_license`, and `source_url` (case-insensitive). This is a limited guardrail, not an exhaustive license detector: other names, nested data and text can contain provenance. Never remove information required by a license or use cleaning to disguise a dataset's origin.

### Reproducibility and integrity

A fixed input byte stream, settings and compatible Python/SQLite environment produce the same ordering and output bytes. The random-key sort uses the input's retained-record order as a tie breaker. The manifest records SHA-256 of the entire input byte stream (including skipped lines) and each output, plus counts and transformation settings; it does not include source licenses or the content of skipped records. Preserve an independent dataset card with origin, version, license, attribution, intended use, limitations, and review decisions.

Files are staged next to their final destinations and individually replaced only after the full input and all staged outputs have been written. Existing destinations are overwritten. Input, outputs, manifest and review cannot refer to the same path or existing hard link. **Multiple replacements are not atomic as a group**: interruption, a crash, or an I/O error during replacement can leave a mix of old and new outputs or a stale manifest. Keep backups and verify manifest hashes before using results. Abrupt termination (such as SIGKILL or a Colab reset) can leave temporary files; remove `.dataset-tools-*` staging files and `dataset-tools-*` temporary directories after checking no job is using them. No resume/checkpoint support is provided.

## Memory and disk guide

Input is read with a bounded line reader; oversized lines are drained in bounded pieces. SQLite holds records and indexes on disk, and the output cursor is consumed one record at a time. RAM depends on the largest line and its parsed/serialized copies, Python overhead, SQLite cache and sort internals; `--cache-mib` is not an OS memory cap. Use a smaller `--max-record-bytes` and `--cache-mib` if appropriate. Chunk shuffle does not load a chunk into Python memory; `--chunk-records` controls shuffle scope, not RAM. Complex or deeply nested JSON can still require substantially more memory than raw bytes.

Allow **multiple times the input size** in free disk space for the database, indexes, SQLite temporary sort files, staged output, and any existing output; actual usage varies with records, deduplication and shuffle strategy. `--temp-dir` moves the database but not necessarily SQLite's sort files or output staging. Use a local disk with sufficient space and keep sensitive data out of shared temporary locations. Progress during input ingestion is printed to stderr; the later index/sort/output phases can take time without intermediate progress messages.

## Troubleshooting

- **Line error:** inspect the reported line; correct it, increase `--max-record-bytes`, or deliberately use `--on-error skip` and inspect the count. A JSON array is not a JSONL object.
- **Disk full:** free space on both the temporary and output filesystems or choose a larger `--temp-dir`; see the disk guide above. A failed run may need temporary-file cleanup.
- **Out of memory:** lower cache and record size limits; a single record and its decoded objects must still fit. Split exceptionally large records upstream only if semantics and license permit it.
- **Shuffle appears unchanged:** a small file can coincidentally retain its order; chunk size 1 always does. Global shuffle requires a seed.
- **Permissions or path errors:** ensure the input is readable, the temp directory exists and is writable, and output destinations are writable and distinct.

## Responsible use and licensing

Check dataset licenses, consent, permitted processing/training/redistribution, and attribution obligations before use. Document provenance and changes; review for personal information, representation and safety risks. Do not rely on this tool to anonymize data, enforce policy, validate facts, or remove all introductory text. Only the small synthetic sample is included, with no external dataset or model weights. No license has been specified for the repository code; permission is needed for uses not otherwise allowed by law until the owner selects a license. Dataset licenses remain separate.

## Limitations

This is a single-process JSONL processor, not a general-purpose distributed ETL system. It does not do near-duplicate detection, fuzzy boilerplate detection, arbitrary nested cleaning, schema-specific validation, PII redaction, provenance discovery, group-aware splits, or resumption. Exact deduplication considers the **whole** cleaned object, including metadata, not just text. For safety, the introduction rules are deliberately narrow; they may miss many introductions, and even a match can be meaningful. Validate results manually and keep your original dataset unchanged.
