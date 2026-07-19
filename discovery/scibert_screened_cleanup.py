from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import normalize_whitespace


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

RULE_SERIOLA_LALANDI = "drop_seriola_lalandi_cross_hit"
RULE_ORYZIAS_NON_TARGET_HOST = "drop_oryzias_non_target_host"
RULE_CYPRINID_GENERIC_REVIEW = "drop_cyprinid_generic_non_species_focused"
RULE_ELECTROPHORUS_BIOMED = "drop_electrophorus_biomedical_system"

TARGET_LABEO_CIRRHINUS = {
    "Labeo rohita": ("labeo rohita", "rohu"),
    "Cirrhinus mrigala": ("cirrhinus mrigala", "cirrhina mrigala", "mrigal"),
    "Cirrhinus molitorella": ("cirrhinus molitorella",),
}

SERIOLA_TARGET_MARKERS = (
    "seriola dumerili",
    "seriola dumerilii",
    "greater amberjack",
    "mediterranean yellowtail",
)
SERIOLA_EXCLUDE_RE = re.compile(r"\bseriola\s+lalandi\b|yellowtail kingfish|california yellowtail", re.IGNORECASE)

ORYZIAS_TARGET_MARKERS = ("oryzias melastigma", "marine medaka", "brackish medaka")
ORYZIAS_EXCLUDE_RE = re.compile(
    r"\bfrog\b|\btoad\b|hoplobatrachus|amphib|scylla paramamosain|mud crab|"
    r"\btrematod|\bheterophyidae\b|\bechinostomatidae\b|metacercariae|life cycle",
    re.IGNORECASE,
)

CYPRINID_GENERIC_RE = re.compile(
    r"shotgun metagenomics|gut microbiome|microbiome data|microbial diversity|"
    r"supply chain|fish community|community structure|fish diversity|"
    r"three indian major carps|polyculture system|piscine model|fish-farming community|"
    r"zoonotic trematodes in fish|horseshoe crab",
    re.IGNORECASE,
)

ELECTROPHORUS_EXCLUDE_RE = re.compile(
    r"acetylcholine receptor|acetylcholinesterase|cholinesterase|electroplax|"
    r"embryonic muscle cells|end-plates?|myasthenia|thymus|postsynaptic|"
    r"peripheral anionic site|ion flux|crotoxin|chemiluminescent probes",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CleanupChange:
    source_record_id: str
    species: str
    title: str
    query_term: str
    old_decision: str
    new_decision: str
    cleanup_reason: str


def read_screened_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_screened_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCREENED_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in SCREENED_FIELDS})


def load_primary_metadata(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    exact_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            metadata = payload.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            key = (
                normalize_whitespace(metadata.get("source_record_id", "")),
                _normalize_title(metadata.get("title", "")),
                normalize_whitespace(metadata.get("species", "")),
            )
            if not all(key):
                continue
            exact_index.setdefault(key, metadata)
    return exact_index


def apply_cleanup(
    screened_rows: list[dict[str, str]],
    primary_index: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    cleaned_rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, Any]] = []
    cleanup_reason_counts: Counter[str] = Counter()
    species_change_counts: Counter[str] = Counter()
    original_counts = _count_decisions(screened_rows)

    for row in screened_rows:
        updated_row = dict(row)
        old_decision = normalize_whitespace(row.get("decision", "")).lower()
        metadata = _lookup_primary_metadata(row, primary_index)
        title_text = normalize_whitespace(row.get("title", "")).lower()
        title_abstract_text = _build_title_abstract_text(row, metadata)
        cleanup_reason = ""

        if old_decision in {"keep", "review"}:
            cleanup_reason = _determine_cleanup_reason(row, title_text, title_abstract_text)
            if cleanup_reason:
                updated_row["decision"] = "drop"
                updated_row["decision_source"] = "post_rule_cleanup"
                updated_row["hard_drop_reason"] = cleanup_reason
                audit_rows.append(
                    {
                        "source_record_id": normalize_whitespace(row.get("source_record_id", "")),
                        "species": normalize_whitespace(row.get("species", "")),
                        "title": normalize_whitespace(row.get("title", "")),
                        "query_term": normalize_whitespace(row.get("query_term", "")),
                        "old_decision": old_decision,
                        "new_decision": "drop",
                        "cleanup_reason": cleanup_reason,
                        "abstract": normalize_whitespace(metadata.get("abstract", "")),
                    }
                )
                cleanup_reason_counts[cleanup_reason] += 1
                for species_name in _split_species(row.get("species", "")):
                    species_change_counts[species_name] += 1

        cleaned_rows.append(updated_row)

    cleaned_counts = _count_decisions(cleaned_rows)
    summary = {
        "input_row_count": len(screened_rows),
        "original_decision_counts": dict(original_counts),
        "cleaned_decision_counts": dict(cleaned_counts),
        "demoted_row_count": len(audit_rows),
        "cleanup_reason_counts": dict(cleanup_reason_counts),
        "species_change_counts": dict(species_change_counts),
    }
    return cleaned_rows, audit_rows, summary


def build_cleaned_stats(original_stats: dict[str, Any], cleaned_rows: list[dict[str, str]], audit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    cleaned_counts = _count_decisions(cleaned_rows)
    cleaned_stats = dict(original_stats)
    cleaned_stats["input_count"] = len(cleaned_rows)
    cleaned_stats["keep_count"] = cleaned_counts.get("keep", 0)
    cleaned_stats["review_count"] = cleaned_counts.get("review", 0)
    cleaned_stats["drop_count"] = cleaned_counts.get("drop", 0)
    cleaned_stats["post_rule_cleanup_demoted_count"] = len(audit_rows)
    cleaned_stats["post_rule_cleanup_reason_counts"] = dict(Counter(row["cleanup_reason"] for row in audit_rows))
    return cleaned_stats


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def write_summary_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# SciBERT Screened Cleanup Summary",
        "",
        "## Overview",
        f"- Input rows: {summary['input_row_count']}",
        f"- Demoted rows: {summary['demoted_row_count']}",
        "",
        "## Decisions Before",
    ]
    for key, value in sorted(summary["original_decision_counts"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Decisions After"])
    for key, value in sorted(summary["cleaned_decision_counts"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Cleanup Reasons"])
    for key, value in sorted(summary["cleanup_reason_counts"].items()):
        lines.append(f"- {key}: {value}")
    if not summary["cleanup_reason_counts"]:
        lines.append("- none")
    lines.extend(["", "## Species Changed"])
    for key, value in sorted(summary["species_change_counts"].items()):
        lines.append(f"- {key}: {value}")
    if not summary["species_change_counts"]:
        lines.append("- none")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _lookup_primary_metadata(row: dict[str, str], primary_index: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, Any]:
    key = (
        normalize_whitespace(row.get("source_record_id", "")),
        _normalize_title(row.get("title", "")),
        normalize_whitespace(row.get("species", "")),
    )
    return dict(primary_index.get(key, {}))


def _build_title_abstract_text(row: dict[str, str], metadata: dict[str, Any]) -> str:
    parts = [
        normalize_whitespace(row.get("title", "")),
        normalize_whitespace(metadata.get("abstract", "")),
    ]
    return " ".join(part for part in parts if part).lower()


def _determine_cleanup_reason(row: dict[str, str], title_text: str, title_abstract_text: str) -> str:
    species_values = set(_split_species(row.get("species", "")))

    if "Seriola dumerili" in species_values:
        if SERIOLA_EXCLUDE_RE.search(title_text) and not _contains_any(title_text, SERIOLA_TARGET_MARKERS):
            return RULE_SERIOLA_LALANDI
        if SERIOLA_EXCLUDE_RE.search(title_abstract_text) and not _contains_any(title_abstract_text, SERIOLA_TARGET_MARKERS):
            return RULE_SERIOLA_LALANDI

    if "Oryzias melastigma" in species_values:
        if ORYZIAS_EXCLUDE_RE.search(title_text) and not _contains_any(title_text, ORYZIAS_TARGET_MARKERS):
            return RULE_ORYZIAS_NON_TARGET_HOST
        if ORYZIAS_EXCLUDE_RE.search(title_abstract_text) and not _contains_any(title_abstract_text, ORYZIAS_TARGET_MARKERS):
            return RULE_ORYZIAS_NON_TARGET_HOST

    labeo_cirrhinus_species = sorted(species_values & set(TARGET_LABEO_CIRRHINUS))
    if labeo_cirrhinus_species:
        target_markers: list[str] = []
        for species_name in labeo_cirrhinus_species:
            target_markers.extend(TARGET_LABEO_CIRRHINUS[species_name])
        target_marker_tuple = tuple(target_markers)
        if CYPRINID_GENERIC_RE.search(title_text) and not _contains_any(title_text, target_marker_tuple):
            return RULE_CYPRINID_GENERIC_REVIEW
        if CYPRINID_GENERIC_RE.search(title_abstract_text) and not _contains_any(title_abstract_text, target_marker_tuple):
                return RULE_CYPRINID_GENERIC_REVIEW

    if "Electrophorus electricus" in species_values:
        if ELECTROPHORUS_EXCLUDE_RE.search(title_text) or ELECTROPHORUS_EXCLUDE_RE.search(title_abstract_text):
            return RULE_ELECTROPHORUS_BIOMED

    return ""


def _count_decisions(rows: list[dict[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[normalize_whitespace(row.get("decision", "")).lower()] += 1
    return counts


def _split_species(value: str) -> list[str]:
    return [normalize_whitespace(part) for part in str(value or "").split(";") if normalize_whitespace(part)]


def _normalize_title(value: str) -> str:
    return normalize_whitespace(value).lower()


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)
