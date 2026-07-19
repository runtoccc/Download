from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


PMID_RE = re.compile(r"^\d+$")
PMC_RE = re.compile(r"^PMC\d+$", re.IGNORECASE)
YEAR_RE = re.compile(r"(19|20)\d{2}")
ATOMIC_REPLACE_RETRYABLE_WINERRORS = {5, 32, 33}
ATOMIC_REPLACE_MAX_RETRIES = 6
ATOMIC_REPLACE_BACKOFF_SECONDS = 0.05


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_whitespace(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return " ".join(text.split())


def normalize_pmid(value: object) -> str:
    text = normalize_whitespace(value)
    return text if PMID_RE.match(text) else ""


def normalize_pmcid(value: object) -> str:
    text = normalize_whitespace(value).upper().replace(" ", "")
    if not text:
        return ""
    if PMC_RE.match(text):
        return text
    if text.isdigit():
        return f"PMC{text}"
    return ""


def normalize_doi(value: object) -> str:
    text = normalize_whitespace(value)
    if not text:
        return ""
    if text.lower().startswith("doi:"):
        text = text[4:].strip()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    return text.lower()


def normalize_title(value: object) -> str:
    text = normalize_whitespace(value).casefold()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def stable_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def chunked(items: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def join_values(values: Iterable[str]) -> str:
    return " | ".join(dedupe_preserve_order([normalize_whitespace(value) for value in values if normalize_whitespace(value)]))


def sort_pmids(pmids: Iterable[str]) -> list[str]:
    return sorted({pmid for pmid in pmids if normalize_pmid(pmid)}, key=lambda item: int(item))


def sort_text_values(values: Iterable[str]) -> list[str]:
    return sorted({value for value in values if value})


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    ensure_directory(path.parent)
    tmp_path = _build_atomic_write_tmp_path(path)
    tmp_path.write_text(text, encoding=encoding)
    _replace_atomic_write_target(tmp_path, path, text=text, encoding=encoding)


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")


def atomic_write_csv_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in fieldnames})
    atomic_write_text(path, buffer.getvalue(), encoding="utf-8-sig")


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    text = "\n".join(lines)
    if text:
        text += "\n"
    atomic_write_text(path, text, encoding="utf-8")


def _build_atomic_write_tmp_path(path: Path) -> Path:
    suffix = f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    return path.with_name(path.name + suffix)


def _replace_atomic_write_target(tmp_path: Path, path: Path, *, text: str, encoding: str) -> None:
    last_error: OSError | None = None
    for attempt in range(ATOMIC_REPLACE_MAX_RETRIES):
        try:
            tmp_path.replace(path)
            return
        except OSError as exc:
            last_error = exc
            if _target_text_matches(path, text, encoding=encoding):
                _cleanup_atomic_tmp_path(tmp_path)
                return
            if not _is_retryable_atomic_replace_error(exc) or attempt + 1 >= ATOMIC_REPLACE_MAX_RETRIES:
                break
            time.sleep(ATOMIC_REPLACE_BACKOFF_SECONDS * (2**attempt))
    _cleanup_atomic_tmp_path(tmp_path)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Atomic replace failed for {path}")


def _target_text_matches(path: Path, expected_text: str, *, encoding: str) -> bool:
    if not path.exists():
        return False
    try:
        return path.read_text(encoding=encoding) == expected_text
    except OSError:
        return False


def _is_retryable_atomic_replace_error(exc: OSError) -> bool:
    return getattr(exc, "winerror", None) in ATOMIC_REPLACE_RETRYABLE_WINERRORS


def _cleanup_atomic_tmp_path(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extract_year(text: object) -> str:
    match = YEAR_RE.search(normalize_whitespace(text))
    return match.group(0) if match else ""


def slugify_species(species_name: str) -> str:
    normalized = normalize_whitespace(species_name).casefold()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return slug or "species"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class WarningLogger:
    def __init__(self, path: Path, *, reset: bool = True) -> None:
        self.path = path
        ensure_directory(path.parent)
        if reset or not self.path.exists():
            atomic_write_text(self.path, "", encoding="utf-8")

    def warn(self, message: str) -> None:
        line = f"[{utc_timestamp()}] WARNING {normalize_whitespace(message)}"
        print(line)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def read_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None
    return read_json(path)
