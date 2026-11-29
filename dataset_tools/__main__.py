"""Streaming JSONL processing with a disk-backed ordering and deduplication store."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile

from . import __version__
from .cleaning import custom_name_rules, strip_introductions

PROTECTED = frozenset(("license", "licence", "copyright", "attribution", "source", "provenance", "dataset_license", "source_url"))


def positive_int(value):
    try:
        number = int(value)
        if number <= 0:
            raise ValueError
        return number
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc


def split_ratios(value):
    try:
        ratios = tuple(float(part) for part in value.split(","))
        if len(ratios) != 3 or any(not math.isfinite(n) or n < 0 for n in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
            raise ValueError
        return ratios
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected three nonnegative ratios summing to 1, e.g. 0.8,0.1,0.1") from exc


def sha_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def same_path(a, b):
    if a.resolve() == b.resolve():
        return True
    try:
        return os.path.samefile(a, b)
    except FileNotFoundError:
        return False


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"non-standard JSON constant {value}")


def lines(stream, max_bytes, digest):
    """Yield bounded byte lines, draining oversized lines without buffering them."""
    number = 0
    while True:
        data = stream.readline(max_bytes + 1)
        if not data:
            return
        number += 1
        digest.update(data)
        oversized = len(data) > max_bytes
        if oversized and not data.endswith(b"\n"):
            while True:
                tail = stream.readline(max_bytes + 1)
                digest.update(tail)
                if not tail or tail.endswith(b"\n"):
                    break
        yield number, None if oversized else data


def clean(record, args, counts, line_number):
    changes = {"cleaned_fields": 0, "intro_rules": {}, "dropped_fields": {}, "review": []}
    for field in args.drop_field:
        if field in record:
            del record[field]
            changes["dropped_fields"][field] = 1

    def clean_value(container, field, location):
        text = container.get(field)
        if not isinstance(text, str):
            return
        original = text
        if args.trim_text:
            text = text.strip()
        text, rules = strip_introductions(text, args.intro_mode, args.remove_prefix, args.name_rules)
        if text == original:
            return
        container[field] = text
        changes["cleaned_fields"] += 1
        for rule in rules:
            changes["intro_rules"][rule] = changes["intro_rules"].get(rule, 0) + 1
        if args.review and counts["review_examples"] + len(changes["review"]) < args.review_limit:
            # Bounded snippets only, but still potentially sensitive: strictly opt-in.
            example = {"line": line_number, "field": location, "rules": rules,
                       "before": original[:args.review_chars], "after": text[:args.review_chars],
                       "before_truncated": len(original) > args.review_chars,
                       "after_truncated": len(text) > args.review_chars}
            changes["review"].append(example)

    for field in args.text_field:
        clean_value(record, field, field)
    for field in args.messages_field:
        messages = record.get(field)
        if not isinstance(messages, list):
            continue
        for index, message in enumerate(messages):
            if isinstance(message, dict) and message.get("role") == "assistant":
                clean_value(message, "content", f"{field}[{index}].content")
    return changes


def parser_factory():
    p = argparse.ArgumentParser(description="Disk-backed, reproducible JSONL preprocessing. See README for safety and resource limits.")
    p.add_argument("input", help="UTF-8 JSONL input")
    p.add_argument("output", help="Output JSONL file, or output directory when --split is used")
    p.add_argument("--shuffle", action="store_true", help="Alias for --shuffle-strategy global")
    p.add_argument("--shuffle-strategy", choices=("none", "global", "chunk"), default="none")
    p.add_argument("--seed", type=int, help="Required for shuffled strategies")
    p.add_argument("--chunk-records", type=positive_int, default=10000, help="Records per independently shuffled chunk (default: 10000)")
    p.add_argument("--split", type=split_ratios, metavar="TRAIN,VALIDATION,TEST", help="Ratios summing to 1; output is a directory")
    p.add_argument("--deduplicate", action="store_true", help="Remove exact post-cleaning duplicates (canonical JSON SHA-256)")
    p.add_argument("--drop-empty", action="store_true", help="Drop empty JSON objects after cleaning")
    p.add_argument("--on-error", choices=("fail", "skip"), default="fail", help="Malformed, oversized, or non-object input lines (default: fail)")
    p.add_argument("--drop-field", action="append", default=[], metavar="NAME", help="Remove exact top-level field; repeatable (protected provenance fields cannot be removed)")
    p.add_argument("--text-field", action="append", default=[], metavar="NAME", help="Top-level text field to clean; repeatable (default: text)")
    p.add_argument("--strip-ai-intros", action="store_true", help="Legacy alias for --intro-mode exact")
    p.add_argument("--intro-mode", choices=("none", "exact", "standard"), default="none", help="Opt-in leading AI introduction rules (default: none)")
    p.add_argument("--assistant-name", action="append", default=[], metavar="NAME", help="Extra literal AI name to match in standard mode; repeatable")
    p.add_argument("--messages-field", action="append", default=[], metavar="NAME", help="Clean content only in assistant-role messages in this top-level array; repeatable")
    p.add_argument("--review", metavar="PATH", help="Save bounded before/after snippets of changes as JSONL (may contain sensitive data)")
    p.add_argument("--review-limit", type=positive_int, default=20, help="Maximum review examples (default: 20)")
    p.add_argument("--review-chars", type=positive_int, default=240, help="Maximum characters per before/after snippet (default: 240)")
    p.add_argument("--remove-prefix", action="append", default=[], metavar="TEXT", help="Remove this exact leading text, only when content remains; repeatable")
    p.add_argument("--trim-text", action="store_true", help="Trim leading/trailing whitespace in selected text fields")
    p.add_argument("--manifest", help="Write processing report JSON to a separate file")
    p.add_argument("--temp-dir", help="Directory for temporary SQLite storage (must have sufficient disk space)")
    p.add_argument("--cache-mib", type=positive_int, default=8, help="SQLite cache budget in MiB (default: 8; not a total RAM limit)")
    p.add_argument("--max-record-bytes", type=positive_int, default=8 * 1024 * 1024, help="Maximum raw JSONL line size including newline (default: 8 MiB)")
    p.add_argument("--progress-every", type=int, default=10000, help="Report progress every N input lines; 0 disables (default: 10000)")
    return p


def split_counts(n, ratios):
    sizes = [n * ratio for ratio in ratios]
    floors = [math.floor(size) for size in sizes]
    for i in sorted(range(3), key=lambda x: (-(sizes[x] - floors[x]), x))[:n - sum(floors)]:
        floors[i] += 1
    return floors


def run(args):
    src, dest = Path(args.input), Path(args.output)
    manifest = Path(args.manifest) if args.manifest else None
    review = Path(args.review) if args.review else None
    if args.strip_ai_intros:
        if args.intro_mode not in ("none", "exact"):
            raise ValueError("--strip-ai-intros conflicts with --intro-mode")
        args.intro_mode = "exact"
    if args.shuffle and args.shuffle_strategy not in ("none", "global"):
        raise ValueError("--shuffle conflicts with the selected strategy")
    strategy = "global" if args.shuffle else args.shuffle_strategy
    if (strategy != "none") != (args.seed is not None):
        raise ValueError("shuffling requires --seed; --seed requires a shuffled strategy")
    if args.assistant_name and args.intro_mode != "standard":
        raise ValueError("--assistant-name requires --intro-mode standard")
    if any(not name.strip() or name != name.strip() or len(name) > 100 for name in args.assistant_name):
        raise ValueError("assistant names must be 1-100 characters without surrounding whitespace")
    args.name_rules = custom_name_rules(args.assistant_name)
    if args.progress_every < 0:
        raise ValueError("--progress-every must be nonnegative")
    if any(not p for p in args.remove_prefix):
        raise ValueError("--remove-prefix cannot be empty")
    if any(field.casefold() in PROTECTED for field in args.drop_field):
        raise ValueError("refusing to drop a protected provenance or license field")
    args.drop_field = list(dict.fromkeys(args.drop_field))
    args.text_field = list(dict.fromkeys(args.text_field or ([] if args.messages_field else ["text"])))
    args.messages_field = list(dict.fromkeys(args.messages_field))
    if any(field.casefold() in PROTECTED for field in args.text_field + args.messages_field):
        raise ValueError("refusing to clean a protected provenance or license field")
    outputs = [dest / (name + ".jsonl") for name in ("train", "validation", "test")] if args.split else [dest]
    paths = [src] + outputs + ([manifest] if manifest else []) + ([review] if review else [])
    for i, path in enumerate(paths):
        if any(same_path(path, other) for other in paths[:i]):
            raise ValueError("input, output, manifest, and review must be different paths")
    counts = {"input_lines": 0, "blank_lines": 0, "invalid_lines": 0, "valid_records": 0, "empty_records_dropped": 0, "duplicates_dropped": 0, "output_records": 0, "cleaned_fields": 0, "intro_rules": {}, "review_examples": 0, "dropped_fields": {field: 0 for field in args.drop_field}}
    input_hash = hashlib.sha256()
    rng = random.Random(args.seed)
    staged = []
    try:
        with tempfile.TemporaryDirectory(prefix="dataset-tools-", dir=args.temp_dir) as temp:
            db = sqlite3.connect(str(Path(temp) / "records.sqlite"))
            try:
                db.execute("PRAGMA journal_mode=OFF")
                db.execute("PRAGMA temp_store=FILE")
                db.execute(f"PRAGMA cache_size={-args.cache_mib * 1024}")
                db.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, grp INTEGER, ordering BLOB, content TEXT, fingerprint BLOB)")
                if review:
                    db.execute("CREATE TABLE review (content TEXT NOT NULL)")
                if args.deduplicate:
                    db.execute("CREATE UNIQUE INDEX fingerprints ON records(fingerprint)")
                with src.open("rb") as stream:
                    for number, raw in lines(stream, args.max_record_bytes, input_hash):
                        counts["input_lines"] += 1
                        if args.progress_every and number % args.progress_every == 0:
                            print(f"Read {number:,} lines; kept {counts['output_records']:,} records", file=sys.stderr, flush=True)
                        if raw is not None and not raw.strip():
                            counts["blank_lines"] += 1
                            continue
                        try:
                            if raw is None:
                                raise ValueError("line exceeds --max-record-bytes")
                            record = json.loads(raw.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_object)
                            if not isinstance(record, dict):
                                raise ValueError("expected a JSON object")
                            changes = clean(record, args, counts, number)
                            content = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                            content.encode("utf-8")  # reject unpaired surrogates before writing
                        except (ValueError, UnicodeError, RecursionError) as exc:
                            counts["invalid_lines"] += 1
                            if args.on_error == "fail":
                                raise ValueError(f"{src}:{number}: {exc}") from exc
                            continue
                        # Apply metrics and review only after the record has serialized
                        # successfully, so --on-error skip cannot report phantom edits.
                        counts["cleaned_fields"] += changes["cleaned_fields"]
                        for rule, amount in changes["intro_rules"].items():
                            counts["intro_rules"][rule] = counts["intro_rules"].get(rule, 0) + amount
                        for field, amount in changes["dropped_fields"].items():
                            counts["dropped_fields"][field] += amount
                        for example in changes["review"]:
                            db.execute("INSERT INTO review(content) VALUES (?)", (json.dumps(example, ensure_ascii=False),))
                            counts["review_examples"] += 1
                        counts["valid_records"] += 1
                        if args.drop_empty and not record:
                            counts["empty_records_dropped"] += 1
                            continue
                        fingerprint = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")).digest() if args.deduplicate else None
                        order = rng.getrandbits(128).to_bytes(16, "big") if strategy != "none" else b""
                        group = counts["output_records"] // args.chunk_records if strategy == "chunk" else 0
                        result = db.execute("INSERT OR IGNORE INTO records(grp, ordering, content, fingerprint) VALUES (?, ?, ?, ?)", (group, order, content, fingerprint))
                        if result.rowcount == 0:
                            counts["duplicates_dropped"] += 1
                        else:
                            counts["output_records"] += 1
                        if number % 1000 == 0:
                            db.commit()
                db.commit()
                if strategy != "none":
                    db.execute("CREATE INDEX ordering_idx ON records(grp, ordering, id)")
                sizes = split_counts(counts["output_records"], args.split) if args.split else [counts["output_records"]]
                order_sql = "grp, ordering, id" if strategy != "none" else "id"
                cursor = db.execute(f"SELECT content FROM records ORDER BY {order_sql}")
                output_info = []
                for path, size in zip(outputs, sizes):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".dataset-tools-", delete=False) as out:
                        staged.append((Path(out.name), path))
                        sha = hashlib.sha256()
                        for _ in range(size):
                            row = cursor.fetchone()
                            if row is None:
                                raise RuntimeError("internal record count mismatch")
                            data = row[0].encode("utf-8") + b"\n"
                            out.write(data)
                            sha.update(data)
                    output_info.append({"path": str(path), "records": size, "sha256": sha.hexdigest()})
                if cursor.fetchone() is not None:
                    raise RuntimeError("internal record count mismatch")
                if review:
                    review.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=review.parent, prefix=".dataset-tools-", delete=False) as out:
                        staged.append((Path(out.name), review))
                        for row in db.execute("SELECT content FROM review ORDER BY rowid"):
                            out.write(row[0] + "\n")
                if manifest:
                    report = {"tool_version": __version__, "input": {"path": str(src), "sha256": input_hash.hexdigest()}, "outputs": output_info, "statistics": counts, "settings": {"shuffle_strategy": strategy, "seed": args.seed, "chunk_records": args.chunk_records if strategy == "chunk" else None, "split": args.split, "deduplicate": args.deduplicate, "drop_empty": args.drop_empty, "on_error": args.on_error, "drop_fields": args.drop_field, "text_fields": args.text_field, "trim_text": args.trim_text, "strip_ai_intros": args.strip_ai_intros, "intro_mode": args.intro_mode, "assistant_names": args.assistant_name, "messages_fields": args.messages_field, "review": str(review) if review else None, "review_limit": args.review_limit, "review_chars": args.review_chars, "remove_prefixes": args.remove_prefix, "max_record_bytes": args.max_record_bytes}}
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest.parent, prefix=".dataset-tools-", delete=False) as out:
                        staged.append((Path(out.name), manifest))
                        json.dump(report, out, ensure_ascii=False, indent=2)
                        out.write("\n")
            finally:
                db.close()
        for temp_path, target in staged:
            os.replace(temp_path, target)
        print(f"Processed {counts['input_lines']:,} lines; wrote {counts['output_records']:,} records; cleaned {counts['cleaned_fields']:,} fields; skipped {counts['invalid_lines']:,} invalid, {counts['duplicates_dropped']:,} duplicates", file=sys.stderr)
    finally:
        for temp_path, _ in staged:
            temp_path.unlink(missing_ok=True)


def main(argv=None):
    parser = parser_factory()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, UnicodeError, ValueError, sqlite3.Error, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "interrupted; temporary files cleaned up\n")


if __name__ == "__main__":
    main()
