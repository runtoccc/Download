from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import requests

from .annotation_sampling import ANNOTATION_FIELDS
from .config import DEFAULT_DISCOVERY_ROOT_DIR, HTTP_USER_AGENT
from .deepseek_aliases import _normalize_chat_completions_url, _parse_model_json, load_deepseek_config
from .utils import atomic_write_csv_rows, ensure_directory, normalize_whitespace, utc_timestamp

DEFAULT_INPUT_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "annotation_sample.csv"
DEFAULT_GUIDE_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "annotation_guide.md"
DEFAULT_AUDIT_LOG_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "annotation_sample.deepseek_audit.jsonl"
DEFAULT_BATCH_SIZE = 20
ALLOWED_LABELS = {"1", "0", "unsure"}


def auto_label_annotation_sample(
    input_path: Path,
    guide_path: Path,
    audit_log_path: Path,
    *,
    config_path: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided.")

    config = load_deepseek_config(config_path)
    guide_text = guide_path.read_text(encoding="utf-8-sig")
    rows = _load_annotation_rows(input_path)
    pending_indices_all = _select_pending_indices(rows, force=force)
    pending_indices = pending_indices_all[:limit] if limit is not None else pending_indices_all

    ensure_directory(audit_log_path.parent)
    session = requests.Session()
    endpoint = _normalize_chat_completions_url(normalize_whitespace(config.get("base_url", "")))
    model = normalize_whitespace(config.get("model", "deepseek-chat"))
    timeout_seconds = int(config.get("timeout_seconds", 60) or 60)
    max_retries = int(config.get("max_retries", 3) or 3)
    rate_limit_seconds = float(config.get("rate_limit_seconds", 1.0) or 1.0)
    temperature = float(config.get("temperature", 0.0) or 0.0)
    max_tokens = int(config.get("max_tokens", 800) or 800)
    headers = {
        "Authorization": f"Bearer {normalize_whitespace(config.get('api_key', ''))}",
        "Content-Type": "application/json",
        "User-Agent": HTTP_USER_AGENT,
    }

    last_request_at = 0.0
    processed_count = 0
    batch_count = 0
    for batch_count, batch_indices in enumerate(_chunk_indices(pending_indices, batch_size), start=1):
        batch_rows = [rows[index] for index in batch_indices]
        parsed_results, last_request_at = _request_annotation_batch(
            session=session,
            endpoint=endpoint,
            headers=headers,
            model=model,
            guide_text=guide_text,
            batch_rows=batch_rows,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            rate_limit_seconds=rate_limit_seconds,
            temperature=temperature,
            max_tokens=max_tokens,
            audit_log_path=audit_log_path,
            batch_number=batch_count,
            last_request_at=last_request_at,
        )
        for row_index in batch_indices:
            annotation_id = rows[row_index]["annotation_id"]
            result = parsed_results[annotation_id]
            rows[row_index]["label"] = result["label"]
            rows[row_index]["note"] = result["note"]
        atomic_write_csv_rows(input_path, rows, ANNOTATION_FIELDS)
        processed_count += len(batch_indices)

    remaining_pending_count = len(_select_pending_indices(rows, force=False))
    return {
        "input_path": input_path,
        "guide_path": guide_path,
        "audit_log_path": audit_log_path,
        "model": model,
        "batch_size": batch_size,
        "batch_count": batch_count,
        "processed_count": processed_count,
        "pending_before_count": len(pending_indices_all),
        "selected_count": len(pending_indices),
        "skipped_pre_labeled_count": 0 if force else len(rows) - len(pending_indices_all),
        "remaining_pending_count": remaining_pending_count,
    }


def _load_annotation_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if fieldnames != ANNOTATION_FIELDS:
            raise ValueError(f"Unexpected annotation_sample.csv columns: {fieldnames}")
        rows = [{field: normalize_whitespace(row.get(field, "")) for field in ANNOTATION_FIELDS} for row in reader]

    seen_ids: set[str] = set()
    for row in rows:
        annotation_id = row["annotation_id"]
        if not annotation_id:
            raise ValueError("annotation_sample.csv contains an empty annotation_id.")
        if annotation_id in seen_ids:
            raise ValueError(f"annotation_sample.csv contains duplicate annotation_id: {annotation_id}")
        seen_ids.add(annotation_id)
    return rows


def _select_pending_indices(rows: list[dict[str, str]], *, force: bool) -> list[int]:
    indices: list[int] = []
    for index, row in enumerate(rows):
        if force or not normalize_whitespace(row.get("label", "")):
            indices.append(index)
    return indices


def _chunk_indices(indices: list[int], batch_size: int) -> list[list[int]]:
    return [indices[start : start + batch_size] for start in range(0, len(indices), batch_size)]


def _request_annotation_batch(
    *,
    session: requests.Session,
    endpoint: str,
    headers: dict[str, str],
    model: str,
    guide_text: str,
    batch_rows: list[dict[str, str]],
    timeout_seconds: int,
    max_retries: int,
    rate_limit_seconds: float,
    temperature: float,
    max_tokens: int,
    audit_log_path: Path,
    batch_number: int,
    last_request_at: float,
) -> tuple[dict[str, dict[str, str]], float]:
    expected_ids = [row["annotation_id"] for row in batch_rows]
    prompt = _build_batch_prompt(guide_text, batch_rows)
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "Return strict JSON only. No markdown, no prose, no code fences."},
            {"role": "user", "content": prompt},
        ],
    }

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        raw_model_output = ""
        parsed_results_for_audit: list[dict[str, str]] = []
        try:
            elapsed = time.monotonic() - last_request_at
            if elapsed < rate_limit_seconds:
                time.sleep(rate_limit_seconds - elapsed)
            raw_model_output = _send_chat_completion_request(
                session=session,
                endpoint=endpoint,
                headers=headers,
                payload=payload,
                timeout_seconds=timeout_seconds,
            )
            last_request_at = time.monotonic()
            parsed_results = _parse_annotation_response(raw_model_output, expected_ids)
            parsed_results_for_audit = [parsed_results[annotation_id] for annotation_id in expected_ids]
            _append_audit_entry(
                audit_log_path,
                {
                    "timestamp": utc_timestamp(),
                    "batch_number": batch_number,
                    "attempt": attempt,
                    "success": True,
                    "model": model,
                    "annotation_ids": expected_ids,
                    "raw_model_output": raw_model_output,
                    "parsed_results": parsed_results_for_audit,
                    "error": "",
                },
            )
            return parsed_results, last_request_at
        except Exception as exc:
            last_error = exc
            _append_audit_entry(
                audit_log_path,
                {
                    "timestamp": utc_timestamp(),
                    "batch_number": batch_number,
                    "attempt": attempt,
                    "success": False,
                    "model": model,
                    "annotation_ids": expected_ids,
                    "raw_model_output": raw_model_output,
                    "parsed_results": parsed_results_for_audit,
                    "error": normalize_whitespace(str(exc)),
                },
            )
            if attempt >= max_retries:
                break
            sleep_seconds = (2 ** (attempt - 1)) + random.uniform(0, 0.25)
            time.sleep(sleep_seconds)

    raise RuntimeError(f"DeepSeek annotation labeling failed for batch {batch_number}: {last_error}")


def _send_chat_completion_request(
    *,
    session: requests.Session,
    endpoint: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: int,
) -> str:
    response = session.post(endpoint, headers=headers, json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    body = response.json()
    return normalize_whitespace(body["choices"][0]["message"]["content"])


def _parse_annotation_response(raw_model_output: str, expected_ids: list[str]) -> dict[str, dict[str, str]]:
    parsed = _parse_model_json(raw_model_output)
    if set(parsed.keys()) != {"results"}:
        raise ValueError("DeepSeek response must be a JSON object with only the 'results' key.")
    raw_results = parsed.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("DeepSeek response 'results' must be a list.")

    results_by_id: dict[str, dict[str, str]] = {}
    for item in raw_results:
        if not isinstance(item, dict):
            raise ValueError("Each DeepSeek result entry must be a JSON object.")
        if set(item.keys()) != {"annotation_id", "label", "note"}:
            raise ValueError("Each DeepSeek result entry must contain only annotation_id, label, and note.")
        annotation_id = normalize_whitespace(item.get("annotation_id", ""))
        label = normalize_whitespace(item.get("label", ""))
        note = normalize_whitespace(item.get("note", ""))
        if not annotation_id:
            raise ValueError("DeepSeek response contains an empty annotation_id.")
        if annotation_id in results_by_id:
            raise ValueError(f"DeepSeek response contains duplicate annotation_id: {annotation_id}")
        if label not in ALLOWED_LABELS:
            raise ValueError(f"DeepSeek response contains invalid label for {annotation_id}: {label}")
        results_by_id[annotation_id] = {
            "annotation_id": annotation_id,
            "label": label,
            "note": note,
        }

    expected_id_set = set(expected_ids)
    actual_id_set = set(results_by_id)
    if actual_id_set != expected_id_set or len(results_by_id) != len(expected_ids):
        missing_ids = sorted(expected_id_set - actual_id_set)
        extra_ids = sorted(actual_id_set - expected_id_set)
        raise ValueError(
            "DeepSeek response annotation_id set mismatch. "
            f"missing={missing_ids or []}, extra={extra_ids or []}"
        )
    return results_by_id


def _build_batch_prompt(guide_text: str, batch_rows: list[dict[str, str]]) -> str:
    batch_records = [
        {
            "annotation_id": row["annotation_id"],
            "species": row["species"],
            "title": row["title"],
            "abstract": row["abstract"],
            "doi": row["doi"],
            "pmid": row["pmid"],
            "source": row["source"],
            "query_term": row["query_term"],
        }
        for row in batch_rows
    ]
    schema = {
        "results": [
            {
                "annotation_id": "ANN000001",
                "label": "1",
                "note": "short reason",
            }
        ]
    }
    return (
        "Use the annotation guide below to label each literature record.\n\n"
        "Rules:\n"
        "- Return exactly one JSON object and nothing else.\n"
        "- The root object must contain only the key `results`.\n"
        "- Return exactly one result for each input record.\n"
        "- Each result object must contain only `annotation_id`, `label`, and `note`.\n"
        "- `label` must be one of `1`, `0`, or `unsure`.\n"
        "- `note` must be a short single-line reason, or an empty string.\n"
        "- If the abstract is insufficient or the case is borderline, prefer `unsure`.\n\n"
        "Annotation guide:\n"
        f"{guide_text}\n\n"
        "Output schema example:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Input records:\n"
        f"{json.dumps(batch_records, ensure_ascii=False, indent=2)}"
    )


def _append_audit_entry(path: Path, payload: dict[str, Any]) -> None:
    ensure_directory(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
