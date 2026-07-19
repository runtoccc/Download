from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DISCOVERY_ROOT_DIR = ROOT / "discovery_output"
DEFAULT_MODEL_DIR = ROOT / "models" / "scibert_relevance_v1"

try:
    from .config import DEFAULT_DISCOVERY_ROOT_DIR as CONFIG_DISCOVERY_ROOT_DIR, ROOT as CONFIG_ROOT

    ROOT = CONFIG_ROOT
    DEFAULT_DISCOVERY_ROOT_DIR = CONFIG_DISCOVERY_ROOT_DIR
except ImportError:
    pass

try:
    from .utils import atomic_write_csv_rows, atomic_write_json, atomic_write_jsonl, ensure_directory, normalize_whitespace
except ImportError:
    def ensure_directory(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path

    def normalize_whitespace(value: object) -> str:
        text = str(value or "").strip()
        return " ".join(text.split()) if text else ""

    def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
        ensure_directory(path.parent)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")

    def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        ensure_directory(path.parent)
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        if text:
            text += "\n"
        path.write_text(text, encoding="utf-8")

    def atomic_write_csv_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
        ensure_directory(path.parent)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})


try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except ImportError:
    torch = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None


DEFAULT_INPUT_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "scibert_primary.jsonl"
DEFAULT_VAL_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "val.jsonl"
DEFAULT_OUTPUT_DIR = DEFAULT_DISCOVERY_ROOT_DIR
DEFAULT_PREDICTIONS_FILENAME = "scibert_predictions.jsonl"
DEFAULT_SCREENED_FILENAME = "scibert_screened.csv"
DEFAULT_STATS_FILENAME = "scibert_screening_stats.json"
DEFAULT_MODEL_NAME = "allenai/scibert_scivocab_uncased"
DEFAULT_MAX_LENGTH = 384
DEFAULT_BATCH_SIZE = 16
DEFAULT_POSITIVE_PRECISION_TARGET = 0.90
DEFAULT_POSITIVE_PRECISION_FALLBACK = 0.85
DEFAULT_NEGATIVE_PRECISION_TARGET = 0.90
DEFAULT_NEGATIVE_PRECISION_FALLBACK = 0.85
SCREENED_FIELDS = [
    "source_record_id",
    "species",
    "title",
    "doi",
    "pmid",
    "source",
    "query_term",
    "relevant_score",
    "decision",
    "decision_source",
    "hard_drop_reason",
]
HARD_DROP_PATTERNS = [
    "technical report",
    "final report",
    "proceedings",
    "bibliography",
    "catalog",
    "catalogue",
]


@dataclass
class ThresholdSelection:
    threshold: float
    precision: float
    support_count: int
    target_precision: float
    fallback_used: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full SciBERT inference and triage keep/review/drop decisions.")
    parser.add_argument("--model-name-or-path", default=str(DEFAULT_MODEL_DIR), help="Local model directory or HF id")
    parser.add_argument("--local-files-only", action="store_true", help="Load tokenizer/model from local files only")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Path to scibert_primary.jsonl")
    parser.add_argument("--val", default=str(DEFAULT_VAL_PATH), help="Path to val.jsonl for threshold calibration")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for screening outputs")
    parser.add_argument("--batch-size", "--per-device-eval-batch-size", dest="batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Inference batch size")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="Tokenizer max length")
    parser.add_argument("--high-threshold", type=float, default=None, help="Optional manual keep threshold")
    parser.add_argument("--low-threshold", type=float, default=None, help="Optional manual drop threshold")
    parser.add_argument("--use-cpu", action="store_true", help="Force CPU inference even if CUDA is available")
    return parser.parse_args()


def run_scibert_screening(
    *,
    model_name_or_path: str,
    input_path: Path,
    val_path: Path,
    output_dir: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    high_threshold: float | None = None,
    low_threshold: float | None = None,
    local_files_only: bool = False,
    use_cpu: bool = False,
) -> dict[str, Any]:
    _require_inference_dependencies()
    _validate_runtime_args(batch_size=batch_size, max_length=max_length, high_threshold=high_threshold, low_threshold=low_threshold)

    model_path = Path(model_name_or_path)
    if model_path.suffix.lower() == ".zip":
        raise ValueError("Model input must be a directory, not a zip file. Extract scibert_relevance_v1.zip first.")

    output_dir = output_dir.resolve()
    ensure_directory(output_dir)

    tokenizer, model, device = _load_model_bundle(
        model_name_or_path=model_name_or_path,
        local_files_only=local_files_only,
        use_cpu=use_cpu,
    )

    threshold_source = "manual" if high_threshold is not None or low_threshold is not None else "auto"
    threshold_summary: dict[str, Any]
    if high_threshold is None or low_threshold is None:
        val_rows = load_labeled_jsonl(val_path)
        val_scores = score_labeled_rows(val_rows, tokenizer=tokenizer, model=model, device=device, batch_size=batch_size, max_length=max_length)
        selected_high, selected_low = select_dual_thresholds(val_scores)
        if high_threshold is None:
            high_threshold = selected_high.threshold
        if low_threshold is None:
            low_threshold = selected_low.threshold
        threshold_summary = {
            "high_threshold_selection": {
                "threshold": selected_high.threshold,
                "precision": selected_high.precision,
                "support_count": selected_high.support_count,
                "target_precision": selected_high.target_precision,
                "fallback_used": selected_high.fallback_used,
            },
            "low_threshold_selection": {
                "threshold": selected_low.threshold,
                "precision": selected_low.precision,
                "support_count": selected_low.support_count,
                "target_precision": selected_low.target_precision,
                "fallback_used": selected_low.fallback_used,
            },
        }
    else:
        threshold_summary = {
            "high_threshold_selection": {"threshold": high_threshold, "manual": True},
            "low_threshold_selection": {"threshold": low_threshold, "manual": True},
        }

    if low_threshold is None or high_threshold is None:
        raise RuntimeError("Threshold selection failed.")
    if low_threshold >= high_threshold:
        raise ValueError(
            f"Invalid threshold configuration: low_threshold ({low_threshold}) must be less than high_threshold ({high_threshold})."
        )

    primary_rows = load_primary_jsonl(input_path)
    predictions, screened_rows, stats = screen_primary_rows(
        primary_rows,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        threshold_source=threshold_source,
        threshold_summary=threshold_summary,
    )

    predictions_path = output_dir / DEFAULT_PREDICTIONS_FILENAME
    screened_path = output_dir / DEFAULT_SCREENED_FILENAME
    stats_path = output_dir / DEFAULT_STATS_FILENAME
    atomic_write_jsonl(predictions_path, predictions)
    atomic_write_csv_rows(screened_path, screened_rows, SCREENED_FIELDS)
    atomic_write_json(stats_path, stats)
    return {
        "predictions": predictions_path,
        "screened": screened_path,
        "stats": stats_path,
        "summary": {
            "input_count": stats["input_count"],
            "hard_drop_count": stats["hard_drop_count"],
            "model_scored_count": stats["model_scored_count"],
            "keep_count": stats["keep_count"],
            "review_count": stats["review_count"],
            "drop_count": stats["drop_count"],
            "high_threshold": stats["high_threshold"],
            "low_threshold": stats["low_threshold"],
        },
    }


def load_primary_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}.")
            text = normalize_whitespace(payload.get("text", ""))
            metadata = payload.get("metadata")
            if not text or not isinstance(metadata, dict):
                raise ValueError(f"Invalid stage 5 input row at {path}:{line_number}.")
            rows.append(
                {
                    "text": text,
                    "metadata": {
                        "species": normalize_whitespace(metadata.get("species", "")),
                        "query_term": normalize_whitespace(metadata.get("query_term", "")),
                        "source_record_id": normalize_whitespace(metadata.get("source_record_id", "")),
                        "doi": normalize_whitespace(metadata.get("doi", "")),
                        "pmid": normalize_whitespace(metadata.get("pmid", "")),
                        "pmcid": normalize_whitespace(metadata.get("pmcid", "")),
                        "title": normalize_whitespace(metadata.get("title", "")),
                        "abstract": normalize_whitespace(metadata.get("abstract", "")),
                        "journal": normalize_whitespace(metadata.get("journal", "")),
                        "year": normalize_whitespace(metadata.get("year", "")),
                        "authors": normalize_whitespace(metadata.get("authors", "")),
                        "url": normalize_whitespace(metadata.get("url", "")),
                        "retrieved_at": normalize_whitespace(metadata.get("retrieved_at", "")),
                        "openalex_match_strength": normalize_whitespace(metadata.get("openalex_match_strength", "")),
                        "source": _normalize_sources(metadata.get("sources", metadata.get("source", ""))),
                    },
                    "quality_tier": normalize_whitespace(payload.get("quality_tier", "")),
                }
            )
    if not rows:
        raise ValueError(f"No primary rows found in {path}.")
    return rows


def load_labeled_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}.")
            label = payload.get("label")
            text = normalize_whitespace(payload.get("text", ""))
            if label not in (0, 1) or not text:
                raise ValueError(f"Invalid labeled validation row at {path}:{line_number}.")
            rows.append({"text": text, "label": int(label), "metadata": payload.get("metadata", {})})
    if not rows:
        raise ValueError(f"No validation rows found in {path}.")
    return rows


def score_labeled_rows(
    rows: list[dict[str, Any]],
    *,
    tokenizer: Any,
    model: Any,
    device: Any,
    batch_size: int,
    max_length: int,
) -> list[dict[str, Any]]:
    scores = predict_scores([row["text"] for row in rows], tokenizer=tokenizer, model=model, device=device, batch_size=batch_size, max_length=max_length)
    return [
        {
            "score": score,
            "label": row["label"],
            "metadata": row.get("metadata", {}),
        }
        for row, score in zip(rows, scores)
    ]


def select_dual_thresholds(val_scores: list[dict[str, Any]]) -> tuple[ThresholdSelection, ThresholdSelection]:
    high = _select_high_threshold(val_scores, target_precision=DEFAULT_POSITIVE_PRECISION_TARGET, fallback_precision=DEFAULT_POSITIVE_PRECISION_FALLBACK)
    low = _select_low_threshold(val_scores, target_precision=DEFAULT_NEGATIVE_PRECISION_TARGET, fallback_precision=DEFAULT_NEGATIVE_PRECISION_FALLBACK)
    if low.threshold >= high.threshold:
        raise ValueError(
            f"Automatic thresholds overlap: low_threshold ({low.threshold}) must be less than high_threshold ({high.threshold})."
        )
    return high, low


def _select_high_threshold(
    val_scores: list[dict[str, Any]],
    *,
    target_precision: float,
    fallback_precision: float,
) -> ThresholdSelection:
    scores = sorted({float(item["score"]) for item in val_scores})
    selection = _scan_high_threshold(val_scores, scores, target_precision)
    if selection is not None:
        return selection
    selection = _scan_high_threshold(val_scores, scores, fallback_precision)
    if selection is not None:
        return ThresholdSelection(
            threshold=selection.threshold,
            precision=selection.precision,
            support_count=selection.support_count,
            target_precision=fallback_precision,
            fallback_used=True,
        )
    raise ValueError("Unable to find a high_threshold meeting positive precision >= 0.85 on the validation set.")


def _scan_high_threshold(val_scores: list[dict[str, Any]], unique_scores: list[float], required_precision: float) -> ThresholdSelection | None:
    for threshold in unique_scores:
        positives = [item for item in val_scores if float(item["score"]) >= threshold]
        if not positives:
            continue
        true_positive = sum(1 for item in positives if item["label"] == 1)
        precision = true_positive / len(positives)
        if precision >= required_precision:
            return ThresholdSelection(
                threshold=threshold,
                precision=precision,
                support_count=len(positives),
                target_precision=required_precision,
                fallback_used=False,
            )
    return None


def _select_low_threshold(
    val_scores: list[dict[str, Any]],
    *,
    target_precision: float,
    fallback_precision: float,
) -> ThresholdSelection:
    scores = sorted({float(item["score"]) for item in val_scores})
    selection = _scan_low_threshold(val_scores, scores, target_precision)
    if selection is not None:
        return selection
    selection = _scan_low_threshold(val_scores, scores, fallback_precision)
    if selection is not None:
        return ThresholdSelection(
            threshold=selection.threshold,
            precision=selection.precision,
            support_count=selection.support_count,
            target_precision=fallback_precision,
            fallback_used=True,
        )
    raise ValueError("Unable to find a low_threshold meeting negative precision >= 0.85 on the validation set.")


def _scan_low_threshold(val_scores: list[dict[str, Any]], unique_scores: list[float], required_precision: float) -> ThresholdSelection | None:
    for threshold in reversed(unique_scores):
        negatives = [item for item in val_scores if float(item["score"]) <= threshold]
        if not negatives:
            continue
        true_negative = sum(1 for item in negatives if item["label"] == 0)
        precision = true_negative / len(negatives)
        if precision >= required_precision:
            return ThresholdSelection(
                threshold=threshold,
                precision=precision,
                support_count=len(negatives),
                target_precision=required_precision,
                fallback_used=False,
            )
    return None


def screen_primary_rows(
    rows: list[dict[str, Any]],
    *,
    tokenizer: Any,
    model: Any,
    device: Any,
    batch_size: int,
    max_length: int,
    high_threshold: float,
    low_threshold: float,
    threshold_source: str,
    threshold_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    hard_drop_results: list[dict[str, Any]] = []
    model_candidates: list[dict[str, Any]] = []

    for row in rows:
        hard_drop_reason = classify_hard_drop(row["metadata"])
        if hard_drop_reason is not None:
            hard_drop_results.append(_build_hard_drop_prediction(row, hard_drop_reason))
        else:
            model_candidates.append(row)

    scores = predict_scores(
        [row["text"] for row in model_candidates],
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )

    model_results: list[dict[str, Any]] = []
    for row, score in zip(model_candidates, scores):
        decision = "keep" if score >= high_threshold else "drop" if score <= low_threshold else "review"
        predicted_label = 1 if score >= 0.5 else 0
        model_results.append(
            {
                "text": row["text"],
                "metadata": row["metadata"],
                "quality_tier": row.get("quality_tier", ""),
                "relevant_score": score,
                "decision": decision,
                "decision_source": "model",
                "predicted_label": predicted_label,
                "hard_drop_reason": "",
            }
        )

    predictions = hard_drop_results + model_results
    predictions.sort(key=lambda item: _prediction_sort_key(item))
    screened_rows = [_build_screened_row(item) for item in predictions]
    stats = {
        "input_count": len(rows),
        "hard_drop_count": len(hard_drop_results),
        "model_scored_count": len(model_results),
        "keep_count": sum(1 for item in predictions if item["decision"] == "keep"),
        "review_count": sum(1 for item in predictions if item["decision"] == "review"),
        "drop_count": sum(1 for item in predictions if item["decision"] == "drop"),
        "high_threshold": high_threshold,
        "low_threshold": low_threshold,
        "threshold_source": threshold_source,
        "val_threshold_selection_summary": threshold_summary,
        "exported_at": utc_timestamp(),
    }
    return predictions, screened_rows, stats


def classify_hard_drop(metadata: dict[str, Any]) -> str | None:
    title = normalize_whitespace(metadata.get("title", "")).casefold()
    journal = normalize_whitespace(metadata.get("journal", "")).casefold()
    abstract = normalize_whitespace(metadata.get("abstract", "")).casefold()
    search_space = " ".join(part for part in [title, journal] if part)

    for pattern in HARD_DROP_PATTERNS:
        if pattern in search_space:
            return pattern

    if "case report" in search_space:
        species_names = [item.casefold() for item in normalize_species_names(metadata.get("species", ""))]
        combined = " ".join(part for part in [title, abstract] if part)
        if not any(species_name and species_name in combined for species_name in species_names):
            return "case report"
    return None


def normalize_species_names(species_field: str) -> list[str]:
    return [normalize_whitespace(item) for item in str(species_field or "").split(";") if normalize_whitespace(item)]


def _build_hard_drop_prediction(row: dict[str, Any], hard_drop_reason: str) -> dict[str, Any]:
    return {
        "text": row["text"],
        "metadata": row["metadata"],
        "quality_tier": row.get("quality_tier", ""),
        "relevant_score": 0.0,
        "decision": "drop",
        "decision_source": "hard_drop",
        "predicted_label": 0,
        "hard_drop_reason": hard_drop_reason,
    }


def _prediction_sort_key(item: dict[str, Any]) -> tuple[str, str, str]:
    metadata = item.get("metadata", {})
    return (
        str(metadata.get("source_record_id", "")),
        str(metadata.get("title", "")),
        str(metadata.get("doi", "")),
    )


def _build_screened_row(prediction: dict[str, Any]) -> dict[str, str]:
    metadata = prediction["metadata"]
    return {
        "source_record_id": normalize_whitespace(metadata.get("source_record_id", "")),
        "species": normalize_whitespace(metadata.get("species", "")),
        "title": normalize_whitespace(metadata.get("title", "")),
        "doi": normalize_whitespace(metadata.get("doi", "")),
        "pmid": normalize_whitespace(metadata.get("pmid", "")),
        "source": normalize_whitespace(metadata.get("source", "")),
        "query_term": normalize_whitespace(metadata.get("query_term", "")),
        "relevant_score": f"{float(prediction['relevant_score']):.6f}",
        "decision": prediction["decision"],
        "decision_source": prediction["decision_source"],
        "hard_drop_reason": prediction["hard_drop_reason"],
    }


def predict_scores(
    texts: list[str],
    *,
    tokenizer: Any,
    model: Any,
    device: Any,
    batch_size: int,
    max_length: int,
) -> list[float]:
    if not texts:
        return []
    model.eval()
    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()}
            outputs = model(**encoded)
            probabilities = torch.softmax(outputs.logits, dim=-1)[:, 1]
            scores.extend(float(item) for item in probabilities.detach().cpu().tolist())
    return scores


def _load_model_bundle(*, model_name_or_path: str, local_files_only: bool, use_cpu: bool) -> tuple[Any, Any, Any]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, local_files_only=local_files_only)
    except ValueError:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    if use_cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
    model.to(device)
    return tokenizer, model, device


def _normalize_sources(value: object) -> str:
    if isinstance(value, list):
        return ";".join(normalize_whitespace(item) for item in value if normalize_whitespace(item))
    return normalize_whitespace(value)


def _require_inference_dependencies() -> None:
    missing = []
    if torch is None:
        missing.append("torch")
    if AutoTokenizer is None or AutoModelForSequenceClassification is None:
        missing.append("transformers")
    if missing:
        raise RuntimeError(
            "Missing stage 5 inference dependencies: "
            + ", ".join(missing)
            + ". Install them in the active environment before running screening."
        )


def _validate_runtime_args(
    *,
    batch_size: int,
    max_length: int,
    high_threshold: float | None,
    low_threshold: float | None,
) -> None:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}.")
    if max_length <= 0:
        raise ValueError(f"max_length must be > 0, got {max_length}.")
    for name, value in (("high_threshold", high_threshold), ("low_threshold", low_threshold)):
        if value is None:
            continue
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1, got {value}.")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def main() -> int:
    args = parse_args()
    outputs = run_scibert_screening(
        model_name_or_path=args.model_name_or_path,
        input_path=Path(args.input),
        val_path=Path(args.val),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        max_length=args.max_length,
        high_threshold=args.high_threshold,
        low_threshold=args.low_threshold,
        local_files_only=args.local_files_only,
        use_cpu=args.use_cpu,
    )
    print(f"predictions: {outputs['predictions']}")
    print(f"screened: {outputs['screened']}")
    print(f"stats: {outputs['stats']}")
    for key, value in outputs["summary"].items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
