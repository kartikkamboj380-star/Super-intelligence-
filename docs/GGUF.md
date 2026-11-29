# GGUF model processing

This toolkit is a conservative **GGUF container** inspector/editor, not a model retrainer. Commands run on CPU with standard-library Python 3.9+. It keeps model tensors on disk and streams data in bounded blocks; a GPU is not needed for inspection or metadata editing.

## Safety and what is actually supported

| Operation | What happens | Caveats |
| --- | --- | --- |
| Inspect/validate | Reads little-endian GGUF v2/v3 headers, metadata and tensor descriptors. Strings and arrays are streamed; weights are not interpreted. Checks offsets, dimensions, duplicates, alignment and known tensor-size bounds. Reports tokenizer array counts, selected strings and warnings. | Structural validation is **not** proof the model loads or works. Unknown tensor types are reported with unverified sizes; payload values, Jinja syntax, model architecture semantics, special-token semantics, and every possible GGUF invariant are not validated. Big-endian and v1 are unsupported. |
| Edit `general.name` or `general.description` | Changes one existing string in a **new** output file; copies all other metadata, tensor descriptors and tensor data. Compares the entire original and output tensor-data-region SHA-256. | Reversible by keeping the original or a verified backup; a checksum comparison provides strong integrity evidence but not a formal proof of runtime behavior. Description may include legally required attribution; do not remove it. |
| Edit `tokenizer.chat_template` | Replace exactly one explicitly selected literal or replace the entire template from a UTF-8 file; requires `--confirm-template-edit`. | Risky: syntax, special tokens and prompt formatting may break generation and coding behavior. No Jinja parser or model compatibility test is included. Test in the intended runtime. |
| Edit BOS/EOS/UNK/PAD token IDs | Changes one existing uint32 `tokenizer.ggml.*_token_id`, only when the string token array is present and the new ID is in range. Requires `--confirm-tokenizer-edit`. | High risk: an in-range ID can still be wrong. Vocabulary, merges, scores and tensor embeddings are **never edited**. Test tokenization and inference in the actual runtime. |
| Quantize | Runs a user-provided `llama-quantize` executable; validates output structure, architecture string, and tensor names/shapes (order-independent). | Quantization deliberately changes weights, is generally lossy and is **not reversible** except by retaining the original. Quality and coding capability can degrade; compare evaluations. External tool can consume substantial RAM/disk and can fail on unsupported types/models. |
| Convert | Runs a user-provided `convert_hf_to_gguf.py` on a local Hugging Face model directory; checks that the output is structurally readable and contains an architecture and tensors. | Conversion is external and depends on that tool's dependencies and architecture support. `f16`/`bf16` conversion can lose precision. Wrapper tests use a mock converter; a full Hugging Face conversion has **not** been independently tested here. |
| Backup/hash | A separate backup is copied and SHA-256 verified. Hashes cover the bytes actually read. | A checksum verifies equality to the supplied digest or another file, not authenticity unless obtained from a trusted source. Keep backups on independent storage if needed. |

**Nothing shuffles weights or token IDs.** GGUF metadata and chat templates may contain visible names or introductory text; inspect them with `--show` and `--find-text`, then make an explicit exact replacement if justified. GGUF does not contain a reliable “AI identity switch”: text learned in weights cannot safely be searched and removed by deleting bytes or editing metadata. The model may still introduce itself after an edit. This toolkit does not promise preserved coding accuracy after template, token, conversion, or quantization changes. Evaluate with your own representative tests and preserve the unmodified model.

Do not remove license notices, attribution, source references or identity disclosures required by a model's terms. The editable metadata whitelist deliberately excludes license, source, architecture and tensor keys. A name or description can still contain attribution, so review it before editing. Respect original model licenses, privacy, access restrictions and redistribution terms.

## Quick start

```bash
python -m gguf_tools --help
python -m gguf_tools inspect /path/to/model.gguf --show tokenizer.chat_template
python -m gguf_tools validate /path/to/model.gguf --sha256 --tensor-hash
# Verify a trusted checksum; nonzero exit on mismatch
python -m gguf_tools validate /path/to/model.gguf --expect-sha256 YOUR_64_HEX_SHA256
```

`inspect` and `validate` perform the same structural checks and print JSON. `--tensors` includes descriptors, and `--show` may be repeated for individual string keys. Large token arrays are summarized by element type and count, never dumped. `--find-text` counts a **case-sensitive literal** in each requested `--show` string; it does not scan tensor bytes. `--max-text-bytes` (default 1 MiB) bounds explicit string reads/edits. Output contains metadata which may itself be sensitive; don't publish logs or models without review.

```bash
# Inspect a literal in the description, then remove it only if permitted.
python -m gguf_tools inspect model.gguf --show general.description --find-text 'Example identity: DemoAI. '
python -m gguf_tools edit model.gguf cleaned.gguf --key general.description \
  --find 'Example identity: DemoAI. ' --backup original-backup.gguf \
  --report edit-report.json

# Back up independently. Existing output, backup and report files are never overwritten.
python -m gguf_tools backup model.gguf another-backup.gguf

# Template edit: review the exact text first and test in your runtime afterward.
python -m gguf_tools inspect model.gguf --show tokenizer.chat_template
python -m gguf_tools edit model.gguf template-edited.gguf \
  --key tokenizer.chat_template --find 'unwanted literal text' \
  --confirm-template-edit --report template-edit.json

# Or use a UTF-8 file for the complete replacement template.
python -m gguf_tools edit model.gguf template-edited.gguf \
  --key tokenizer.chat_template --set-file new-template.txt --confirm-template-edit

# Advanced: an in-range ID does not mean a correct ID. Test thoroughly.
python -m gguf_tools edit model.gguf tokenizer-edited.gguf \
  --key tokenizer.ggml.bos_token_id --token-id 1 --confirm-tokenizer-edit
```

`--find` must occur **exactly once**, otherwise the operation fails. `--replace-with TEXT` sets replacement text (the default is empty); no pattern matching or automatic broad removal is performed. `--set-file` replaces the complete string. Keys must already exist; adding or deleting keys and modifying vocabularies or tensor dimensions is not supported. The ID example requires an existing BOS ID different from 1 and a vocabulary of at least two tokens. `--expect-sha256` optionally checks the original against a trusted digest before writing.

An edit creates an optional verified backup first, stages a new model in the destination directory, reparses it, compares tensor names/shapes and the full tensor data region, then publishes it without overwriting anything. A JSON operation report includes input/output hashes, key, byte counts and tensor-region hash, not metadata text. stderr reports stages. Each file is published atomically using a same-filesystem hard link; a filesystem without hard-link support (some mounted drives) fails closed. Work on local `/content` if necessary, then copy files to Drive after verification. Backup, model and report publication are **not an atomic group**: if a later step fails, earlier published files can remain. A crash or SIGKILL may leave `.gguf-tools-*.tmp` files; remove them only when no operation is using them. No resume support. Keep backups and original files until your evaluation passes.

## Conversion and quantization with llama.cpp

Install/build a trusted compatible [llama.cpp](https://github.com/ggml-org/llama.cpp) version separately. Inspect its licenses, dependencies, documentation and command-line syntax first. External programs run with your user permissions and can read or write files; never use untrusted binaries/scripts. No shell is used to invoke them. Their full logs go to stderr; optional reports record operation, paths, hashes, selected type, tool path and executable/script SHA-256 (not external tool stdout/stderr). Pin and record the external tool version separately. The wrappers do not accept arbitrary external flags.

```bash
# Local HF model directory, not another GGUF file. Install the converter's
# Python dependencies separately according to the checked-out llama.cpp version.
python -m gguf_tools convert /path/to/hf-model converted-f16.gguf \
  --tool /path/to/llama.cpp/convert_hf_to_gguf.py --outtype f16 \
  --report conversion.json

# Keep the original. Choose a quantization type supported by your tool/model.
python -m gguf_tools quantize converted-f16.gguf quantized-q4.gguf \
  --tool /path/to/llama.cpp/build/bin/llama-quantize --type Q4_K_M \
  --threads 2 --report quantization.json
python -m gguf_tools validate quantized-q4.gguf --sha256
```

Output checks cannot prove equivalent inference or detect all errors. Quantizers may reorder tensors and choose fallback tensor types; the wrapper compares the set of tensor names/shapes and architecture, not tensor types or weight equality. It does not support GGUF shard sets as a single operation, requantization flags, importance matrices, GPU settings, or remote model downloads. Only `f32`, `f16`, `bf16` conversion output types are passed through. Conversion input directories can contain private data; the wrapper does not hash an entire source directory. Keep a separate provenance record. External conversion and quantization have their own memory requirements; free Colab may not fit your model.

## Fresh Google Colab example (synthetic, no downloads of model weights)

In a fresh notebook run this cell. It creates a tiny synthetic GGUF with one dummy tensor; **it is not an inference-ready model**.

```python
!git clone https://github.com/kartikkamboj380-star/Super-intelligence-.git
%cd /content/Super-intelligence-
!python examples/create_tiny_gguf.py /content/demo.gguf
!python -m gguf_tools inspect /content/demo.gguf --show general.description --find-text 'Example identity: DemoAI. '
!python -m gguf_tools edit /content/demo.gguf /content/demo-clean.gguf --key general.description --find 'Example identity: DemoAI. ' --backup /content/demo-backup.gguf --report /content/edit-report.json
!python -m gguf_tools validate /content/demo-clean.gguf --sha256 --tensor-hash
!cat /content/edit-report.json
```

For a real GGUF, upload or mount only a model you are authorized to use and substitute its path. Colab `/content` is ephemeral: download or copy the original, outputs and logs to authorized storage before the runtime ends. Leave several times the model size free for source, output, backup and temporary files; quantization/conversion can need additional space. Copying/hashing reads the whole model multiple times and can be slow. `--chunk-bytes 262144` reduces the default 1 MiB transfer buffer, not the external tool's RAM. Metadata entry/tensor tables and individual editable strings still consume memory; parser limits are one million metadata entries/tensors, 65,535-byte keys, four tensor dimensions, eight array nesting levels and 1 MiB maximum alignment. These are compatibility limits, not hard caps on overall process memory.

## Testing and limitations

```bash
python -m unittest discover -s tests -v
```

The default tests build tiny synthetic GGUF files in temporary directories; no model weights are distributed. They check structural errors, exact metadata edits, backup/hash integrity, tokenizer/template guards, external-wrapper error handling with mock tools, and a 70 MiB tensor under a 64 MiB Linux address-space limit. An optional real llama.cpp quantization interoperability test uses the independently maintained `gguf` and `numpy` packages:

```bash
# Install these dependencies in an isolated environment and build llama-quantize first.
GGUF_TEST_QUANTIZER=/path/to/llama-quantize python -m unittest discover -s tests -p 'test_gguf_integration.py' -v
```

That test generated a synthetic tiny Llama-shaped model and ran real Q4_0 quantization against llama.cpp in the development environment; it is not an inference benchmark and does not establish support for all model families. The GGUF format evolves; unsupported versions/types should be validated using the toolchain that produced them. Validation does not run inference, detect weight corruption without a trusted hash, ensure licensing compliance, validate chat-template execution, or assure coding capability. External conversion is only mock-tested. Always test with the target inference engine and retain a backup.
