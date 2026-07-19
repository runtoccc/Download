from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .config import GLOBAL_METADATA_CANDIDATES_CSV_PATH, METADATA_FIELDS, ROOT
from .load_species import load_local_alias_data
from .query_builder import build_alias_bundle, build_search_terms
from .record_models import dedupe_query_term_details, normalize_query_term_detail
from .utils import (
    WarningLogger,
    atomic_write_csv_rows,
    atomic_write_json,
    atomic_write_jsonl,
    dedupe_preserve_order,
    ensure_directory,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_title,
    normalize_whitespace,
)


SCIBERT_PRIMARY_FILENAME = "scibert_primary.jsonl"
SCIBERT_SUPPLEMENT_FILENAME = "scibert_supplement.jsonl"
SCIBERT_DROP_FILENAME = "scibert_drop.csv"
SCIBERT_RULE_DROP_FILENAME = "scibert_dropped_by_rules.jsonl"
SCIBERT_STATS_FILENAME = "scibert_stats.json"
SCIBERT_DROP_FIELDS = METADATA_FIELDS + ["drop_reason", "duplicate_of"]
COMPLETENESS_FIELDS = ["abstract", "doi", "pmid", "pmcid", "journal", "year", "authors", "url"]
TAG_RE = re.compile(r"<[^>]+>")
STRICT_ALIAS_TYPES = {"accepted_scientific_name", "synonym", "historical_name"}
HIGH_RISK_ALIAS_TYPES = {"common_name", "abbreviation", "spelling_variant"}
DROP_HIGH_RISK_COMMON_NAME_ONLY = "drop_high_risk_common_name_only"
DROP_ABBREVIATION_ONLY = "drop_abbreviation_only"
DROP_NO_SPECIES_NAME_IN_TITLE_ABSTRACT = "drop_no_species_name_in_title_abstract"
DROP_AMBIGUOUS_ALIAS = "drop_ambiguous_alias"
KEEP_EXACT_SCIENTIFIC_NAME = "keep_exact_scientific_name"
KEEP_RELIABLE_SYNONYM = "keep_reliable_synonym"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export discovery metadata candidates into SciBERT-ready files.")
    parser.add_argument("--input", default=str(GLOBAL_METADATA_CANDIDATES_CSV_PATH), help="Input CSV path")
    parser.add_argument(
        "--output-dir",
        default=str(GLOBAL_METADATA_CANDIDATES_CSV_PATH.parent),
        help="Directory for scibert_primary.jsonl and related outputs",
    )
    return parser.parse_args()


def export_scibert_inputs(input_path: Path, output_dir: Path) -> dict[str, Path]:
    ensure_directory(output_dir)
    warning_logger = WarningLogger(output_dir / "scibert_export_warnings.log", reset=True)
    normalized_rows: list[dict[str, str]] = []
    drop_rows: list[dict[str, str]] = []
    rule_drop_rows: list[dict[str, Any]] = []
    input_source_counts: dict[str, int] = {}
    stats = {
        "input_rows": 0,
        "missing_doi_count": 0,
        "missing_abstract_count": 0,
        "missing_title_count": 0,
        "duplicate_drop_count": 0,
        "empty_text_drop_count": 0,
        "input_source_distribution": input_source_counts,
        "rule_filter_keep_count": 0,
        "rule_filter_drop_count": 0,
        "drop_reason_counts": {},
        "keep_reason_counts": {},
    }

    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            stats["input_rows"] += 1
            row = _normalize_candidate_row(raw_row)
            if not row["doi"]:
                stats["missing_doi_count"] += 1
            if not row["abstract"]:
                stats["missing_abstract_count"] += 1
            if not row["title"]:
                stats["missing_title_count"] += 1
            for source_name in _split_semicolon_field(row["source"]):
                input_source_counts[source_name] = input_source_counts.get(source_name, 0) + 1
            normalized_rows.append(row)

    primary_rows: list[dict[str, Any]] = []
    supplement_rows: list[dict[str, Any]] = []
    output_source_counts: dict[str, int] = {}
    deduped_rows = 0
    drop_reason_counts: Counter[str] = Counter()
    keep_reason_counts: Counter[str] = Counter()
    species_profiles = _load_species_profiles(normalized_rows, warning_logger=warning_logger)

    deduped_groups, duplicate_drop_rows = _deduplicate_rows(normalized_rows)
    for duplicate_row in duplicate_drop_rows:
        drop_rows.append(_select_drop_row_fields(duplicate_row))
    stats["duplicate_drop_count"] = len(duplicate_drop_rows)

    for group_reference, row in deduped_groups:
        deduped_rows += 1
        for source_name in _split_semicolon_field(row["source"]):
            output_source_counts[source_name] = output_source_counts.get(source_name, 0) + 1

        if not row["title"] and not row["abstract"]:
            dropped = row.copy()
            dropped["drop_reason"] = "missing_title_and_abstract"
            dropped["duplicate_of"] = group_reference
            drop_rows.append(_select_drop_row_fields(dropped))
            stats["empty_text_drop_count"] += 1
            continue

        keep_decision, keep_reason, dropped_evaluations = _evaluate_rule_filter(row, species_profiles)
        if not keep_decision:
            stats["rule_filter_drop_count"] += 1
            for dropped_eval in dropped_evaluations:
                rule_drop_rows.append(dropped_eval)
                drop_reason_counts[dropped_eval["drop_reason"]] += 1
            continue

        stats["rule_filter_keep_count"] += 1
        keep_reason_counts[keep_reason] += 1
        json_row = _build_jsonl_row(row)
        if row["title"] and row["abstract"]:
            primary_rows.append(json_row)
        else:
            supplement_rows.append(json_row)

    stats.update(
        {
            "deduped_row_count": deduped_rows,
            "primary_count": len(primary_rows),
            "supplement_count": len(supplement_rows),
            "drop_count": len(drop_rows),
            "output_source_distribution": output_source_counts,
            "drop_reason_counts": dict(drop_reason_counts),
            "keep_reason_counts": dict(keep_reason_counts),
        }
    )

    primary_path = output_dir / SCIBERT_PRIMARY_FILENAME
    supplement_path = output_dir / SCIBERT_SUPPLEMENT_FILENAME
    drop_path = output_dir / SCIBERT_DROP_FILENAME
    rule_drop_path = output_dir / SCIBERT_RULE_DROP_FILENAME
    stats_path = output_dir / SCIBERT_STATS_FILENAME

    atomic_write_jsonl(primary_path, primary_rows)
    atomic_write_jsonl(supplement_path, supplement_rows)
    atomic_write_csv_rows(drop_path, drop_rows, SCIBERT_DROP_FIELDS)
    atomic_write_jsonl(rule_drop_path, rule_drop_rows)
    atomic_write_json(stats_path, stats)

    return {
        "primary": primary_path,
        "supplement": supplement_path,
        "drop": drop_path,
        "rule_drop": rule_drop_path,
        "stats": stats_path,
    }


def _normalize_candidate_row(raw_row: dict[str, str]) -> dict[str, str]:
    title = _clean_text(raw_row.get("title", ""), strip_tags=True)
    abstract = _clean_text(raw_row.get("abstract", ""), strip_tags=True)
    journal = _clean_text(raw_row.get("journal", ""), strip_tags=False)
    authors = _clean_text(raw_row.get("authors", ""), strip_tags=False)
    url = normalize_whitespace(raw_row.get("url", ""))
    return {
        "species": _join_semicolon_field(raw_row.get("species", "")),
        "query_term": _join_semicolon_field(raw_row.get("query_term", "")),
        "query_term_details": _normalize_query_term_details(raw_row.get("query_term_details", "")),
        "source": _join_semicolon_field(raw_row.get("source", "")),
        "source_record_id": _join_semicolon_field(raw_row.get("source_record_id", "")),
        "pmid": normalize_pmid(raw_row.get("pmid", "")),
        "pmcid": normalize_pmcid(raw_row.get("pmcid", "")),
        "doi": normalize_doi(raw_row.get("doi", "")),
        "title": title,
        "abstract": abstract,
        "journal": journal,
        "year": normalize_whitespace(raw_row.get("year", "")),
        "authors": authors,
        "url": url,
        "retrieved_at": normalize_whitespace(raw_row.get("retrieved_at", "")),
        "openalex_match_strength": normalize_whitespace(raw_row.get("openalex_match_strength", "")),
    }


def _clean_text(value: object, *, strip_tags: bool) -> str:
    text = str(value or "")
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_tags:
        text = TAG_RE.sub(" ", text)
    return normalize_whitespace(text)


def _split_semicolon_field(value: str) -> list[str]:
    return dedupe_preserve_order([normalize_whitespace(part) for part in str(value or "").split(";") if normalize_whitespace(part)])


def _join_semicolon_field(value: str) -> str:
    return ";".join(_split_semicolon_field(value))


def _build_dedupe_key(row: dict[str, str]) -> str:
    if row["doi"]:
        return f"doi:{row['doi']}"
    if row["pmid"]:
        return f"pmid:{row['pmid']}"
    if row["pmcid"]:
        return f"pmcid:{row['pmcid']}"
    return f"title_year:{normalize_title(row['title'])}|{row['year']}"


def _identity_keys(row: dict[str, str]) -> list[str]:
    keys: list[str] = []
    if row["doi"]:
        keys.append(f"doi:{row['doi']}")
    if row["pmid"]:
        keys.append(f"pmid:{row['pmid']}")
    if row["pmcid"]:
        keys.append(f"pmcid:{row['pmcid']}")
    normalized_row_title = normalize_title(row["title"])
    if normalized_row_title:
        keys.append(f"title_year:{normalized_row_title}|{row['year']}")
    return dedupe_preserve_order(keys)


def _row_rank(row: dict[str, str]) -> tuple[int, int, int, int]:
    completeness = sum(1 for field in COMPLETENESS_FIELDS if row.get(field))
    return (
        completeness,
        len(row.get("abstract", "")),
        len(row.get("title", "")),
        len(row.get("source", "")),
    )


def _merge_missing_fields(target: dict[str, str], candidate: dict[str, str]) -> None:
    for field in METADATA_FIELDS:
        if field in {"species", "query_term", "query_term_details", "source", "source_record_id"}:
            continue
        if not target.get(field) and candidate.get(field):
            target[field] = candidate[field]


def _deduplicate_rows(rows: list[dict[str, str]]) -> tuple[list[tuple[str, dict[str, str]]], list[dict[str, str]]]:
    parent: list[int] = []
    grouped_rows: list[list[dict[str, str]]] = []
    key_to_group: dict[str, int] = {}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> int:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return left_root
        parent[right_root] = left_root
        grouped_rows[left_root].extend(grouped_rows[right_root])
        grouped_rows[right_root] = []
        return left_root

    for row in rows:
        group_index = len(parent)
        parent.append(group_index)
        grouped_rows.append([row])
        matching_groups = [find(key_to_group[key]) for key in _identity_keys(row) if key in key_to_group]
        if matching_groups:
            root = matching_groups[0]
            for other in matching_groups[1:]:
                root = union(root, other)
            root = union(root, group_index)
        else:
            root = group_index
        for key in _identity_keys(row):
            key_to_group[key] = find(root)

    deduped_rows: list[tuple[str, dict[str, str]]] = []
    duplicate_drop_rows: list[dict[str, str]] = []
    seen_roots: set[int] = set()
    for index in range(len(parent)):
        root = find(index)
        if root in seen_roots:
            continue
        seen_roots.add(root)
        rows_in_group = grouped_rows[root]
        if not rows_in_group:
            continue
        merged_row, best_index = _merge_row_group(rows_in_group)
        group_reference = _group_reference(merged_row, root)
        deduped_rows.append((group_reference, merged_row))
        for row_index, row in enumerate(rows_in_group):
            if row_index == best_index:
                continue
            dropped = row.copy()
            dropped["drop_reason"] = "duplicate"
            dropped["duplicate_of"] = group_reference
            duplicate_drop_rows.append(dropped)
    return deduped_rows, duplicate_drop_rows


def _merge_row_group(rows: list[dict[str, str]]) -> tuple[dict[str, str], int]:
    best_index = max(range(len(rows)), key=lambda index: _row_rank(rows[index]))
    merged_row = rows[best_index].copy()
    species: list[str] = []
    query_terms: list[str] = []
    query_term_details: list[dict[str, Any]] = []
    sources: list[str] = []
    source_record_ids: list[str] = []
    for row in rows:
        species = dedupe_preserve_order(species + _split_semicolon_field(row.get("species", "")))
        query_terms = dedupe_preserve_order(query_terms + _split_semicolon_field(row.get("query_term", "")))
        query_term_details = dedupe_query_term_details(query_term_details + row.get("query_term_details", []))
        sources = dedupe_preserve_order(sources + _split_semicolon_field(row.get("source", "")))
        source_record_ids = dedupe_preserve_order(source_record_ids + _split_semicolon_field(row.get("source_record_id", "")))
        _merge_missing_fields(merged_row, row)
    merged_row["species"] = ";".join(species)
    merged_row["query_term"] = ";".join(query_terms)
    merged_row["query_term_details"] = query_term_details
    merged_row["source"] = ";".join(sources)
    merged_row["source_record_id"] = ";".join(source_record_ids)
    return merged_row, best_index


def _group_reference(row: dict[str, str], root_index: int) -> str:
    identity_keys = _identity_keys(row)
    if identity_keys:
        return identity_keys[0]
    return f"group:{root_index}"


def _build_jsonl_row(row: dict[str, str]) -> dict[str, Any]:
    has_abstract = bool(row["title"] and row["abstract"])
    text = row["title"]
    if has_abstract:
        text = f"{row['title']}\n\n{row['abstract']}"
    return {
        "text": text,
        "metadata": {
            "species": row["species"],
            "query_term": row["query_term"],
            "query_term_details": row["query_term_details"],
            "sources": _split_semicolon_field(row["source"]),
            "source_record_id": row["source_record_id"],
            "doi": row["doi"],
            "pmid": row["pmid"],
            "pmcid": row["pmcid"],
            "title": row["title"],
            "abstract": row["abstract"],
            "journal": row["journal"],
            "year": row["year"],
            "authors": row["authors"],
            "url": row["url"],
            "retrieved_at": row["retrieved_at"],
            "openalex_match_strength": row["openalex_match_strength"],
        },
        "quality_tier": "primary" if has_abstract else "supplement",
    }


def _select_drop_row_fields(row: dict[str, str]) -> dict[str, str]:
    return {field: row.get(field, "") for field in SCIBERT_DROP_FIELDS}


def _normalize_query_term_details(value: object) -> list[dict[str, Any]]:
    if isinstance(value, list):
        raw_details = value
    else:
        text = normalize_whitespace(value)
        if not text:
            return []
        try:
            raw_details = json.loads(text)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_details, list):
        return []
    normalized = [normalize_query_term_detail(detail) for detail in raw_details if isinstance(detail, dict)]
    return dedupe_query_term_details(normalized)


def _load_species_profiles(rows: list[dict[str, str]], *, warning_logger: WarningLogger) -> dict[str, dict[str, Any]]:
    species_names = sorted({species for row in rows for species in _split_semicolon_field(row.get("species", ""))})
    local_alias_data = load_local_alias_data(
        explicit_alias_path=None,
        taxid_path=ROOT / "fish_taxid_dict.json",
        warning_logger=warning_logger,
    )
    profiles: dict[str, dict[str, Any]] = {}
    for species_name in species_names:
        alias_bundle = build_alias_bundle(species_name, local_alias_data)
        search_terms = build_search_terms(alias_bundle)
        reliable_names = {
            normalize_whitespace(term.term).casefold()
            for term in search_terms
            if term.enabled and term.alias_type in STRICT_ALIAS_TYPES and normalize_whitespace(term.term)
        }
        accepted_names = {
            normalize_whitespace(term.term).casefold()
            for term in search_terms
            if term.alias_type == "accepted_scientific_name" and normalize_whitespace(term.term)
        }
        high_risk_terms = {
            normalize_whitespace(term.term).casefold()
            for term in search_terms
            if (not term.enabled or term.risk_level == "high") and normalize_whitespace(term.term)
        }
        profiles[species_name] = {
            "accepted_names": accepted_names,
            "reliable_names": reliable_names,
            "high_risk_terms": high_risk_terms,
        }
    return profiles


def _evaluate_rule_filter(
    row: dict[str, str],
    species_profiles: dict[str, dict[str, Any]],
) -> tuple[bool, str, list[dict[str, Any]]]:
    title_abstract_text = normalize_whitespace(f"{row.get('title', '')}\n{row.get('abstract', '')}").casefold()
    species_names = _split_semicolon_field(row.get("species", ""))
    for species_name in species_names:
        profile = species_profiles.get(species_name, {})
        if _matches_any(title_abstract_text, profile.get("accepted_names", set())):
            return True, KEEP_EXACT_SCIENTIFIC_NAME, []
    for species_name in species_names:
        profile = species_profiles.get(species_name, {})
        reliable_names = set(profile.get("reliable_names", set())) - set(profile.get("accepted_names", set()))
        if _matches_any(title_abstract_text, reliable_names):
            return True, KEEP_RELIABLE_SYNONYM, []

    dropped_evaluations = [
        _build_rule_drop_row(row, detail, species_profiles)
        for detail in _iter_evaluation_details(row)
    ]
    return False, "", dropped_evaluations


def _iter_evaluation_details(row: dict[str, str]) -> list[dict[str, Any]]:
    parsed_details = row.get("query_term_details", [])
    if parsed_details:
        return parsed_details
    species_names = _split_semicolon_field(row.get("species", ""))
    source_names = _split_semicolon_field(row.get("source", ""))
    source_record_ids = _split_semicolon_field(row.get("source_record_id", ""))
    details: list[dict[str, Any]] = []
    for index, query_term in enumerate(_split_semicolon_field(row.get("query_term", ""))):
        details.append(
            {
                "species": species_names[min(index, len(species_names) - 1)] if species_names else "",
                "query_term": query_term,
                "alias_type": "",
                "enabled": True,
                "disabled_reason": "",
                "risk_level": "",
                "source": source_names[min(index, len(source_names) - 1)] if source_names else row.get("source", ""),
                "source_record_id": source_record_ids[min(index, len(source_record_ids) - 1)] if source_record_ids else row.get("source_record_id", ""),
            }
        )
    return details


def _build_rule_drop_row(
    row: dict[str, str],
    detail: dict[str, Any],
    species_profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    normalized_detail = normalize_query_term_detail(detail)
    species_name = normalized_detail.get("species", "")
    query_term = normalized_detail.get("query_term", "")
    alias_type = normalized_detail.get("alias_type", "")
    disabled_reason = normalized_detail.get("disabled_reason", "")
    risk_level = normalized_detail.get("risk_level", "")
    profile = species_profiles.get(species_name, {})
    title_abstract_text = normalize_whitespace(f"{row.get('title', '')}\n{row.get('abstract', '')}").casefold()
    scientific_evidence_present = _matches_any(title_abstract_text, profile.get("reliable_names", set()))
    drop_reason = DROP_NO_SPECIES_NAME_IN_TITLE_ABSTRACT
    if alias_type == "abbreviation":
        drop_reason = DROP_ABBREVIATION_ONLY
    elif alias_type == "common_name":
        drop_reason = DROP_AMBIGUOUS_ALIAS if "ambiguous" in disabled_reason or risk_level == "high" else DROP_HIGH_RISK_COMMON_NAME_ONLY
    elif alias_type == "spelling_variant" and risk_level == "high":
        drop_reason = DROP_AMBIGUOUS_ALIAS
    elif (not normalized_detail.get("enabled", False) or risk_level == "high") and not scientific_evidence_present:
        drop_reason = DROP_AMBIGUOUS_ALIAS
    return {
        "species": species_name,
        "query_term": query_term,
        "alias_type": alias_type,
        "title": row.get("title", ""),
        "abstract": row.get("abstract", ""),
        "source": normalized_detail.get("source", "") or row.get("source", ""),
        "source_record_id": normalized_detail.get("source_record_id", "") or row.get("source_record_id", ""),
        "drop_reason": drop_reason,
    }


def _matches_any(text: str, candidates: set[str]) -> bool:
    for candidate in candidates:
        if candidate and candidate in text:
            return True
    return False


def main() -> int:
    args = parse_args()
    outputs = export_scibert_inputs(Path(args.input), Path(args.output_dir))
    for key, value in outputs.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
