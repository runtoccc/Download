from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .annotation_sampling import ANNOTATION_FIELDS
from .config import DEFAULT_DISCOVERY_ROOT_DIR
from .utils import (
    atomic_write_csv_rows,
    atomic_write_json,
    atomic_write_jsonl,
    ensure_directory,
    normalize_doi,
    normalize_pmid,
    normalize_whitespace,
    utc_timestamp,
)


DEFAULT_INPUT_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "annotation_sample.csv"
DEFAULT_OUTPUT_DIR = DEFAULT_DISCOVERY_ROOT_DIR
CLEAN_LABELED_TRAIN_CSV_FILENAME = "clean_labeled_train.csv"
CLEAN_LABELED_TRAIN_JSONL_FILENAME = "clean_labeled_train.jsonl"
ANNOTATION_UNSURE_CSV_FILENAME = "annotation_unsure.csv"
ANNOTATION_LABEL_STATS_FILENAME = "annotation_label_stats.json"
ALLOWED_LABELS = {"1", "0", "unsure"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate annotation labels and export training-ready outputs.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Path to annotation_sample.csv")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for cleaned outputs")
    parser.add_argument(
        "--filename-suffix",
        default=None,
        help="Optional filename suffix like _v2. Defaults to inferring a suffix from the input filename.",
    )
    return parser.parse_args()


def validate_and_export_annotation_labels(
    input_path: Path,
    output_dir: Path,
    *,
    filename_suffix: str | None = None,
) -> dict[str, Any]:
    rows = _load_and_validate_rows(input_path)
    ensure_directory(output_dir)
    suffix = _resolve_filename_suffix(input_path, filename_suffix=filename_suffix, stem_prefix="annotation_sample")

    clean_rows = [row.copy() for row in rows if row["label"] in {"0", "1"}]
    unsure_rows = [row.copy() for row in rows if row["label"] == "unsure"]
    jsonl_rows = [_build_jsonl_row(row) for row in clean_rows]

    stats = _build_stats(rows, input_path)
    stats["clean_labeled_train_count"] = len(clean_rows)
    stats["unsure_count"] = len(unsure_rows)
    stats["exported_at"] = utc_timestamp()

    clean_csv_path = output_dir / _apply_suffix(CLEAN_LABELED_TRAIN_CSV_FILENAME, suffix)
    clean_jsonl_path = output_dir / _apply_suffix(CLEAN_LABELED_TRAIN_JSONL_FILENAME, suffix)
    unsure_csv_path = output_dir / _apply_suffix(ANNOTATION_UNSURE_CSV_FILENAME, suffix)
    stats_path = output_dir / _apply_suffix(ANNOTATION_LABEL_STATS_FILENAME, suffix)

    atomic_write_csv_rows(clean_csv_path, clean_rows, ANNOTATION_FIELDS)
    atomic_write_jsonl(clean_jsonl_path, jsonl_rows)
    atomic_write_csv_rows(unsure_csv_path, unsure_rows, ANNOTATION_FIELDS)
    atomic_write_json(stats_path, stats)

    return {
        "clean_labeled_train_csv": clean_csv_path,
        "clean_labeled_train_jsonl": clean_jsonl_path,
        "annotation_unsure_csv": unsure_csv_path,
        "annotation_label_stats_json": stats_path,
        "stats": stats,
    }


def _load_and_validate_rows(input_path: Path) -> list[dict[str, str]]:
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if fieldnames != ANNOTATION_FIELDS:
            raise ValueError(f"Unexpected annotation_sample.csv columns: {fieldnames}")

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

            label = row["label"]
            if label not in ALLOWED_LABELS:
                raise ValueError(
                    f"Invalid label {label!r} for annotation_id {annotation_id} at CSV line {line_number}."
                )
            if not row["title"]:
                raise ValueError(f"Missing title for annotation_id {annotation_id} at CSV line {line_number}.")
            rows.append(row)
    return rows


def _normalize_annotation_row(raw_row: dict[str, str]) -> dict[str, str]:
    return {
        "annotation_id": normalize_whitespace(raw_row.get("annotation_id", "")),
        "species": normalize_whitespace(raw_row.get("species", "")),
        "title": normalize_whitespace(raw_row.get("title", "")),
        "abstract": normalize_whitespace(raw_row.get("abstract", "")),
        "doi": normalize_doi(raw_row.get("doi", "")),
        "pmid": normalize_pmid(raw_row.get("pmid", "")),
        "source": normalize_whitespace(raw_row.get("source", "")),
        "query_term": normalize_whitespace(raw_row.get("query_term", "")),
        "label": normalize_whitespace(raw_row.get("label", "")),
        "note": normalize_whitespace(raw_row.get("note", "")),
    }


def _build_jsonl_row(row: dict[str, str]) -> dict[str, Any]:
    text = row["title"]
    if row["abstract"]:
        text = f"{row['title']}\n\n{row['abstract']}"
    return {
        "text": text,
        "label": int(row["label"]),
        "metadata": {
            "annotation_id": row["annotation_id"],
            "species": row["species"],
            "doi": row["doi"],
            "pmid": row["pmid"],
            "source": row["source"],
            "query_term": row["query_term"],
        },
    }


def _build_stats(rows: list[dict[str, str]], input_path: Path) -> dict[str, Any]:
    label_counts = {"1": 0, "0": 0, "unsure": 0}
    for row in rows:
        label_counts[row["label"]] += 1
    return {
        "input_path": str(input_path),
        "input_count": len(rows),
        "clean_labeled_train_count": 0,
        "unsure_count": 0,
        "label_counts": label_counts,
        "duplicate_annotation_id_count": 0,
        "missing_title_count": 0,
        "invalid_label_count": 0,
        "exported_at": "",
    }


def _resolve_filename_suffix(input_path: Path, *, filename_suffix: str | None, stem_prefix: str) -> str:
    if filename_suffix is not None:
        return _normalize_filename_suffix(filename_suffix)
    stem = input_path.stem
    if stem.startswith(stem_prefix):
        return _normalize_filename_suffix(stem[len(stem_prefix) :])
    return ""


def _normalize_filename_suffix(value: str) -> str:
    text = normalize_whitespace(value)
    if not text:
        return ""
    return text if text.startswith("_") else f"_{text}"


def _apply_suffix(filename: str, suffix: str) -> str:
    path = Path(filename)
    return f"{path.stem}{suffix}{path.suffix}"
