from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Any

from .annotation_sampling import ANNOTATION_FIELDS
from .annotation_validation import _build_jsonl_row, _normalize_annotation_row, _apply_suffix, _resolve_filename_suffix
from .config import DEFAULT_DISCOVERY_ROOT_DIR
from .utils import atomic_write_json, atomic_write_jsonl, ensure_directory, normalize_title, utc_timestamp


DEFAULT_INPUT_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "clean_labeled_train.csv"
DEFAULT_OUTPUT_DIR = DEFAULT_DISCOVERY_ROOT_DIR
DEFAULT_SPLIT_SEED = 20260531
TRAIN_FILENAME = "train.jsonl"
VAL_FILENAME = "val.jsonl"
TEST_FILENAME = "test.jsonl"
SPLIT_STATS_FILENAME = "split_stats.json"
ALLOWED_LABELS = {"0", "1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split cleaned annotation labels into train/val/test JSONL files.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Path to clean_labeled_train.csv")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for split outputs")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED, help="Deterministic split seed")
    parser.add_argument(
        "--filename-suffix",
        default=None,
        help="Optional filename suffix like _v2. Defaults to inferring a suffix from the input filename.",
    )
    return parser.parse_args()


def split_labeled_annotations(
    input_csv_path: Path,
    output_dir: Path,
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    filename_suffix: str | None = None,
) -> dict[str, Any]:
    rows = _load_and_validate_rows(input_csv_path)
    deduped_rows, duplicate_dropped_ids = _dedupe_rows(rows)
    if not deduped_rows:
        raise ValueError("No rows remain after dedupe.")

    train_rows, val_rows, test_rows = _split_rows_by_label(deduped_rows, seed=seed)
    ensure_directory(output_dir)
    suffix = _resolve_filename_suffix(input_csv_path, filename_suffix=filename_suffix, stem_prefix="clean_labeled_train")

    train_path = output_dir / _apply_suffix(TRAIN_FILENAME, suffix)
    val_path = output_dir / _apply_suffix(VAL_FILENAME, suffix)
    test_path = output_dir / _apply_suffix(TEST_FILENAME, suffix)
    stats_path = output_dir / _apply_suffix(SPLIT_STATS_FILENAME, suffix)

    train_jsonl_rows = [_build_jsonl_row(row) for row in train_rows]
    val_jsonl_rows = [_build_jsonl_row(row) for row in val_rows]
    test_jsonl_rows = [_build_jsonl_row(row) for row in test_rows]

    stats = _build_stats(
        input_csv_path=input_csv_path,
        input_rows=rows,
        deduped_rows=deduped_rows,
        duplicate_dropped_ids=duplicate_dropped_ids,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        seed=seed,
    )

    atomic_write_jsonl(train_path, train_jsonl_rows)
    atomic_write_jsonl(val_path, val_jsonl_rows)
    atomic_write_jsonl(test_path, test_jsonl_rows)
    atomic_write_json(stats_path, stats)

    return {
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "stats": stats_path,
        "summary": {
            "input_count": len(rows),
            "deduped_count": len(deduped_rows),
            "duplicate_drop_count": len(duplicate_dropped_ids),
            "train_count": len(train_rows),
            "val_count": len(val_rows),
            "test_count": len(test_rows),
        },
    }


def _load_and_validate_rows(input_path: Path) -> list[dict[str, str]]:
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if fieldnames != ANNOTATION_FIELDS:
            raise ValueError(f"Unexpected clean_labeled_train.csv columns: {fieldnames}")

        rows: list[dict[str, str]] = []
        seen_ids: dict[str, int] = {}
        for line_number, raw_row in enumerate(reader, start=2):
            row = _normalize_annotation_row(raw_row)
            annotation_id = row["annotation_id"]
            if not annotation_id:
                raise ValueError(f"Missing annotation_id at CSV line {line_number}.")
            if annotation_id in seen_ids:
                first_line = seen_ids[annotation_id]
                raise ValueError(
                    f"Duplicate annotation_id {annotation_id} at CSV line {line_number}; first seen at line {first_line}."
                )
            seen_ids[annotation_id] = line_number
            if row["label"] not in ALLOWED_LABELS:
                raise ValueError(
                    f"Invalid label {row['label']!r} for annotation_id {annotation_id} at CSV line {line_number}."
                )
            if not row["title"]:
                raise ValueError(f"Missing title for annotation_id {annotation_id} at CSV line {line_number}.")
            rows.append(row)

    return rows


def _dedupe_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    seen_keys: set[str] = set()
    deduped_rows: list[dict[str, str]] = []
    duplicate_ids: list[str] = []
    for row in rows:
        dedupe_key = _build_dedupe_key(row)
        if dedupe_key in seen_keys:
            duplicate_ids.append(row["annotation_id"])
            continue
        seen_keys.add(dedupe_key)
        deduped_rows.append(row)
    return deduped_rows, duplicate_ids


def _build_dedupe_key(row: dict[str, str]) -> str:
    if row["doi"]:
        return f"doi:{row['doi']}"
    if row["pmid"]:
        return f"pmid:{row['pmid']}"
    normalized = normalize_title(row["title"])
    if not normalized:
        raise ValueError(f"Unable to build normalized_title dedupe key for annotation_id {row['annotation_id']}.")
    return f"title:{normalized}"


def _split_rows_by_label(rows: list[dict[str, str]], *, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    label_buckets = {"0": [], "1": []}
    for row in rows:
        label_buckets[row["label"]].append(row)

    for label, bucket in label_buckets.items():
        if len(bucket) < 6:
            raise ValueError(
                f"Need at least 6 rows for label {label} to produce train/val/test splits with both labels, found {len(bucket)}."
            )

    rng = random.Random(seed)
    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    for label in ("0", "1"):
        bucket = list(label_buckets[label])
        rng.shuffle(bucket)
        train_count, temp_count = _allocate_counts(len(bucket), [0.7, 0.3])
        temp_bucket = bucket[train_count:]
        val_count, test_count = _allocate_counts(len(temp_bucket), [0.5, 0.5])
        train_rows.extend(bucket[:train_count])
        val_rows.extend(temp_bucket[:val_count])
        test_rows.extend(temp_bucket[val_count : val_count + test_count])

    for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        labels = {row["label"] for row in split_rows}
        if labels != {"0", "1"}:
            raise ValueError(f"Split {split_name} does not contain both labels after stratified split.")

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return train_rows, val_rows, test_rows


def _allocate_counts(total: int, ratios: list[float]) -> tuple[int, ...]:
    raw_values = [total * ratio for ratio in ratios]
    counts = [math.floor(value) for value in raw_values]
    remainder = total - sum(counts)
    order = sorted(range(len(ratios)), key=lambda idx: (raw_values[idx] - counts[idx], -idx), reverse=True)
    for index in order:
        if remainder <= 0:
            break
        counts[index] += 1
        remainder -= 1
    return tuple(counts)


def _count_labels(rows: list[dict[str, str]]) -> dict[str, int]:
    counts = {"0": 0, "1": 0}
    for row in rows:
        counts[row["label"]] += 1
    return counts


def _build_stats(
    *,
    input_csv_path: Path,
    input_rows: list[dict[str, str]],
    deduped_rows: list[dict[str, str]],
    duplicate_dropped_ids: list[str],
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    seed: int,
) -> dict[str, Any]:
    return {
        "input_path": str(input_csv_path),
        "input_count": len(input_rows),
        "deduped_count": len(deduped_rows),
        "duplicate_drop_count": len(duplicate_dropped_ids),
        "duplicate_dropped_annotation_ids": duplicate_dropped_ids,
        "seed": seed,
        "split_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "split_label_counts": {
            "train": _count_labels(train_rows),
            "val": _count_labels(val_rows),
            "test": _count_labels(test_rows),
        },
        "label_counts_before_dedupe": _count_labels(input_rows),
        "label_counts_after_dedupe": _count_labels(deduped_rows),
        "exported_at": utc_timestamp(),
    }
