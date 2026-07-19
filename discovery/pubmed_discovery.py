from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .config import (
    DEFAULT_BY_SPECIES_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_DISCOVERY_ROOT_DIR,
    DEFAULT_SOURCE_NAMES,
    DEFAULT_WARNING_LOG_PATH,
    EUROPEPMC_RAW_FILENAME,
    EUROPE_PMC_SOURCE_NAME,
    GLOBAL_DISCOVERY_SUMMARY_PATH,
    GLOBAL_METADATA_CANDIDATES_CSV_PATH,
    GLOBAL_METADATA_CANDIDATES_JSONL_PATH,
    LEGACY_BY_SPECIES_FILENAMES,
    LEGACY_GLOBAL_PATHS,
    METADATA_CANDIDATES_CSV_FILENAME,
    METADATA_CANDIDATES_JSONL_FILENAME,
    METADATA_FIELDS,
    OPENALEX_RAW_FILENAME,
    OPENALEX_SOURCE_NAME,
    OPENALEX_EXCLUDED_TITLE_PATTERNS,
    PUBMED_RAW_FILENAME,
    PUBMED_SOURCE_NAME,
    SEARCH_TERMS_FILENAME,
    SUMMARY_FILENAME,
)
try:
    from .deepseek_aliases import deepseek_config_available, generate_species_aliases
except ImportError:
    def deepseek_config_available(path: Path | None = None) -> bool:
        return False

    def generate_species_aliases(*args, **kwargs):
        raise FileNotFoundError("deepseek_aliases.py is not available")
from .load_species import load_local_alias_data, load_species_names, resolve_fishname_file
from .query_builder import build_alias_bundle, build_search_terms
from .record_models import SearchTerm, SourceRecord, dedupe_query_term_details
from .sources import EuropePMCSource, OpenAlexSource, PubMedSource
from .sources.base import DiscoverySource, DiscoverySourceTimeoutError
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
    read_json_if_exists,
    slugify_species,
    utc_timestamp,
)

SourceFactory = Callable[[], DiscoverySource]

RAW_FILENAME_BY_SOURCE = {
    PUBMED_SOURCE_NAME: PUBMED_RAW_FILENAME,
    EUROPE_PMC_SOURCE_NAME: EUROPEPMC_RAW_FILENAME,
    OPENALEX_SOURCE_NAME: OPENALEX_RAW_FILENAME,
}


def run_metadata_candidate_discovery(
    *,
    species_names: Sequence[str] | None = None,
    fishname_file: Path | None = None,
    aliases_path: Path | None = None,
    taxid_path: Path | None = None,
    email: str = "",
    api_key: str = "",
    deepseek_config_path: Path | None = None,
    source_names: Sequence[str] | None = None,
    force: bool = False,
    source_factories: dict[str, SourceFactory] | None = None,
) -> dict[str, Path]:
    warning_logger = WarningLogger(DEFAULT_WARNING_LOG_PATH, reset=False)
    species_list = list(species_names or load_species_names(resolve_fishname_file(fishname_file)))
    selected_source_names = _normalize_source_names(source_names)
    ensure_directory(DEFAULT_DISCOVERY_ROOT_DIR)
    ensure_directory(DEFAULT_BY_SPECIES_DIR)
    _generate_aliases_if_available(
        species_names=species_list,
        deepseek_config_path=deepseek_config_path,
        force=force,
        warning_logger=warning_logger,
    )
    local_alias_data = load_local_alias_data(
        explicit_alias_path=aliases_path,
        taxid_path=taxid_path,
        warning_logger=warning_logger,
    )
    sources = _build_sources(
        selected_source_names,
        email=email,
        api_key=api_key,
        source_factories=source_factories,
    )

    total_species = len(species_list)
    for index, species_name in enumerate(species_list, start=1):
        species_slug = slugify_species(species_name)
        species_dir = ensure_directory(DEFAULT_BY_SPECIES_DIR / species_slug)
        summary_path = species_dir / SUMMARY_FILENAME
        existing_summary = read_json_if_exists(summary_path)
        if not force and _species_outputs_are_complete(
            existing_summary=existing_summary,
            species_dir=species_dir,
            selected_source_names=selected_source_names,
        ):
            print(f"[{index}/{total_species}] species={species_name} status=skipped_completed")
            continue

        print(f"[{index}/{total_species}] species={species_name}")
        started_at = utc_timestamp()
        _remove_legacy_species_outputs(species_dir)
        source_errors: dict[str, str] = {}
        raw_counts: dict[str, int] = {}
        try:
            alias_bundle = build_alias_bundle(species_name, local_alias_data)
            search_terms = build_search_terms(alias_bundle)
            atomic_write_json(species_dir / SEARCH_TERMS_FILENAME, [term.to_row() for term in search_terms])
            enabled_search_terms = [term for term in search_terms if term.enabled]

            raw_records_by_source: dict[str, list[SourceRecord]] = {}
            candidate_records_by_source: dict[str, list[SourceRecord]] = {}
            for source_name in selected_source_names:
                source = sources[source_name]
                try:
                    raw_records = source.discover_species(species_name, search_terms, warning_logger)
                    raw_records_by_source[source_name] = raw_records
                    raw_counts[source_name] = len(raw_records)
                    if source_name == OPENALEX_SOURCE_NAME:
                        candidate_records_by_source[source_name] = filter_openalex_records(
                            species_name=species_name,
                            search_terms=search_terms,
                            records=raw_records,
                        )
                    else:
                        candidate_records_by_source[source_name] = list(raw_records)
                except DiscoverySourceTimeoutError as exc:
                    warning_logger.warn(f"Discovery source timed out for {species_name} source={source_name}: {exc}")
                    partial_records = list(exc.partial_records)
                    raw_records_by_source[source_name] = partial_records
                    raw_counts[source_name] = len(partial_records)
                    if source_name == OPENALEX_SOURCE_NAME:
                        candidate_records_by_source[source_name] = filter_openalex_records(
                            species_name=species_name,
                            search_terms=search_terms,
                            records=partial_records,
                        )
                    else:
                        candidate_records_by_source[source_name] = list(partial_records)
                    source_errors[source_name] = normalize_whitespace(str(exc))
                except Exception as exc:
                    warning_logger.warn(f"Discovery source failed for {species_name} source={source_name}: {exc}")
                    raw_records_by_source[source_name] = []
                    candidate_records_by_source[source_name] = []
                    raw_counts[source_name] = 0
                    source_errors[source_name] = normalize_whitespace(str(exc))
                atomic_write_jsonl(
                    species_dir / RAW_FILENAME_BY_SOURCE[source_name],
                    [record.to_row() for record in raw_records_by_source[source_name]],
                )

            all_raw_records = [
                record for source_name in selected_source_names for record in candidate_records_by_source[source_name]
            ]
            dedup_records = deduplicate_records(all_raw_records)
            manifest_rows = [record.to_row() for record in dedup_records]
            atomic_write_jsonl(species_dir / METADATA_CANDIDATES_JSONL_FILENAME, manifest_rows)
            atomic_write_csv_rows(species_dir / METADATA_CANDIDATES_CSV_FILENAME, manifest_rows, METADATA_FIELDS)

            summary = {
                "status": "completed_with_errors" if source_errors else "completed",
                "species": species_name,
                "species_slug": species_slug,
                "search_term_count": len(search_terms),
                "enabled_search_term_count": len(enabled_search_terms),
                "sources_requested": list(selected_source_names),
                "raw_count_by_source": raw_counts,
                "dedup_record_count": len(dedup_records),
                "started_at": started_at,
                "completed_at": utc_timestamp(),
                "source_errors": source_errors,
            }
            atomic_write_json(summary_path, summary)
        except Exception as exc:
            warning_logger.warn(f"Failed discovery for {species_name}: {exc}")
            atomic_write_json(
                summary_path,
                {
                    "status": "error",
                    "species": species_name,
                    "species_slug": species_slug,
                    "search_term_count": 0,
                    "enabled_search_term_count": 0,
                    "sources_requested": list(selected_source_names),
                    "raw_count_by_source": raw_counts,
                    "dedup_record_count": 0,
                    "started_at": started_at,
                    "completed_at": utc_timestamp(),
                    "source_errors": source_errors,
                    "error": normalize_whitespace(str(exc)),
                },
            )
        rebuild_global_outputs()

    rebuild_global_outputs()
    return {
        "by_species_root": DEFAULT_BY_SPECIES_DIR,
        "global_metadata_jsonl": GLOBAL_METADATA_CANDIDATES_JSONL_PATH,
        "global_metadata_csv": GLOBAL_METADATA_CANDIDATES_CSV_PATH,
        "global_summary": GLOBAL_DISCOVERY_SUMMARY_PATH,
        "warnings": DEFAULT_WARNING_LOG_PATH,
    }


def deduplicate_records(records: Sequence[SourceRecord]) -> list[SourceRecord]:
    parent: list[int] = []
    grouped_records: list[list[SourceRecord]] = []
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
        grouped_records[left_root].extend(grouped_records[right_root])
        grouped_records[right_root] = []
        return left_root

    for record in records:
        group_index = len(parent)
        parent.append(group_index)
        grouped_records.append([record])
        matching_groups = [find(key_to_group[key]) for key in _record_identity_keys(record) if key in key_to_group]
        if matching_groups:
            root = matching_groups[0]
            for other in matching_groups[1:]:
                root = union(root, other)
            root = union(root, group_index)
        else:
            root = group_index
        for key in _record_identity_keys(record):
            key_to_group[key] = find(root)

    merged_records: list[SourceRecord] = []
    seen_roots: set[int] = set()
    for index in range(len(parent)):
        root = find(index)
        if root in seen_roots:
            continue
        seen_roots.add(root)
        records_in_group = grouped_records[root]
        if records_in_group:
            merged_records.append(_merge_group(records_in_group))
    return sorted(merged_records, key=lambda item: (item.species.casefold(), normalize_title(item.title), item.year))


def rebuild_global_outputs() -> None:
    ensure_directory(DEFAULT_DISCOVERY_ROOT_DIR)
    _remove_legacy_global_outputs()
    manifest_rows: list[dict[str, str]] = []
    species_summaries: list[dict[str, object]] = []
    completed_species = 0
    total_dedup_count = 0
    total_raw_by_source: Counter[str] = Counter()
    total_source_errors: Counter[str] = Counter()

    for species_dir in sorted(DEFAULT_BY_SPECIES_DIR.glob("*")):
        if not species_dir.is_dir():
            continue
        summary = read_json_if_exists(species_dir / SUMMARY_FILENAME)
        if not isinstance(summary, dict):
            continue
        status = normalize_whitespace(summary.get("status", ""))
        if not status.startswith("completed"):
            continue
        completed_species += 1
        species_summaries.append(summary)
        total_dedup_count += int(summary.get("dedup_record_count", 0) or 0)
        total_raw_by_source.update(summary.get("raw_count_by_source", {}))
        total_source_errors.update({key: 1 for key in summary.get("source_errors", {}).keys()})
        manifest_rows.extend(_read_csv_rows(species_dir / METADATA_CANDIDATES_CSV_FILENAME))

    atomic_write_jsonl(GLOBAL_METADATA_CANDIDATES_JSONL_PATH, manifest_rows)
    atomic_write_csv_rows(GLOBAL_METADATA_CANDIDATES_CSV_PATH, manifest_rows, METADATA_FIELDS)
    atomic_write_json(
        GLOBAL_DISCOVERY_SUMMARY_PATH,
        {
            "species_count": completed_species,
            "dedup_record_count": total_dedup_count,
            "raw_count_by_source": dict(total_raw_by_source),
            "species_with_source_errors": dict(total_source_errors),
            "species_summaries": species_summaries,
        },
    )


def _generate_aliases_if_available(
    *,
    species_names: Sequence[str],
    deepseek_config_path: Path | None,
    force: bool,
    warning_logger: WarningLogger,
) -> None:
    if deepseek_config_path is None and not deepseek_config_available(None):
        return
    if deepseek_config_path is not None and not deepseek_config_available(deepseek_config_path):
        warning_logger.warn(f"DeepSeek config path not found; continuing without generated aliases: {deepseek_config_path}")
        return
    try:
        generate_species_aliases(
            species_names=species_names,
            config_path=deepseek_config_path,
            output_path=None,
            force=force,
            warning_logger=warning_logger,
        )
    except FileNotFoundError:
        return
    except Exception as exc:
        warning_logger.warn(f"DeepSeek alias generation skipped after failure: {exc}")


def _normalize_source_names(source_names: Sequence[str] | None) -> list[str]:
    names = list(source_names or DEFAULT_SOURCE_NAMES)
    normalized: list[str] = []
    for source_name in names:
        value = normalize_whitespace(source_name).lower()
        if value and value not in normalized:
            normalized.append(value)
    unsupported = [name for name in normalized if name not in DEFAULT_SOURCE_NAMES]
    if unsupported:
        raise ValueError(f"Unsupported discovery source(s): {', '.join(unsupported)}")
    return normalized


def _build_sources(
    source_names: Sequence[str],
    *,
    email: str,
    api_key: str,
    source_factories: dict[str, SourceFactory] | None,
) -> dict[str, DiscoverySource]:
    registry = dict(source_factories or {})
    for source_name in source_names:
        if source_name in registry:
            continue
        if source_name == PUBMED_SOURCE_NAME:
            registry[source_name] = lambda email=email, api_key=api_key: PubMedSource(
                email=email,
                api_key=api_key,
                cache_dir=DEFAULT_CACHE_DIR,
            )
        elif source_name == EUROPE_PMC_SOURCE_NAME:
            registry[source_name] = lambda: EuropePMCSource(cache_dir=DEFAULT_CACHE_DIR)
        elif source_name == OPENALEX_SOURCE_NAME:
            registry[source_name] = lambda: OpenAlexSource(cache_dir=DEFAULT_CACHE_DIR)
    return {source_name: registry[source_name]() for source_name in source_names}


def _merge_group(records: Sequence[SourceRecord]) -> SourceRecord:
    base = _clone_record(records[0])
    for record in records[1:]:
        for query_term in record.query_terms:
            base.add_provenance(query_term=query_term, source="", source_record_id="")
        for source in record.sources:
            base.add_provenance(query_term="", source=source, source_record_id="")
        for source_record_id in record.source_record_ids:
            base.add_provenance(query_term="", source="", source_record_id=source_record_id)
        for query_term_detail in record.query_term_details:
            base.add_provenance(
                query_term="",
                source="",
                source_record_id="",
                query_term_detail=query_term_detail,
            )
        for field_name in ("pmid", "pmcid", "doi", "title", "abstract", "year", "journal", "authors", "url"):
            if not getattr(base, field_name) and getattr(record, field_name):
                setattr(base, field_name, getattr(record, field_name))
        if not base.openalex_match_strength and record.openalex_match_strength:
            base.openalex_match_strength = record.openalex_match_strength
        if normalize_whitespace(record.retrieved_at):
            timestamps = [base.retrieved_at] if normalize_whitespace(base.retrieved_at) else []
            timestamps.append(record.retrieved_at)
            base.retrieved_at = max(normalize_whitespace(item) for item in timestamps if normalize_whitespace(item))
    return base


def _clone_record(record: SourceRecord) -> SourceRecord:
    return SourceRecord(
        species=record.species,
        query_terms=list(record.query_terms),
        sources=list(record.sources),
        source_record_ids=list(record.source_record_ids),
        pmid=record.pmid,
        pmcid=record.pmcid,
        doi=record.doi,
        title=record.title,
        abstract=record.abstract,
        year=record.year,
        journal=record.journal,
        authors=record.authors,
        url=record.url,
        retrieved_at=record.retrieved_at,
        openalex_match_strength=record.openalex_match_strength,
        query_term_details=dedupe_query_term_details(list(record.query_term_details)),
    )


def _record_identity_keys(record: SourceRecord) -> list[str]:
    keys: list[str] = []
    doi = normalize_doi(record.doi)
    if doi:
        keys.append(f"doi:{doi}")
    pmid = normalize_pmid(record.pmid)
    if pmid:
        keys.append(f"pmid:{pmid}")
    pmcid = normalize_pmcid(record.pmcid)
    if pmcid:
        keys.append(f"pmcid:{pmcid}")
    normalized_title = normalize_title(record.title)
    year = normalize_whitespace(record.year)
    if normalized_title and year:
        keys.append(f"title_year:{normalized_title}|{year}")
    return keys


def _remove_legacy_species_outputs(species_dir: Path) -> None:
    for filename in LEGACY_BY_SPECIES_FILENAMES:
        path = species_dir / filename
        if path.exists():
            path.unlink()


def _remove_legacy_global_outputs() -> None:
    for path in LEGACY_GLOBAL_PATHS:
        if path.exists():
            path.unlink()


def _species_outputs_are_complete(
    *,
    existing_summary: object,
    species_dir: Path,
    selected_source_names: Sequence[str],
) -> bool:
    if not isinstance(existing_summary, dict):
        return False
    if normalize_whitespace(existing_summary.get("status", "")) != "completed":
        return False
    source_errors = existing_summary.get("source_errors")
    if isinstance(source_errors, dict) and source_errors:
        return False
    raw_count_by_source = existing_summary.get("raw_count_by_source")
    if not isinstance(raw_count_by_source, dict):
        return False
    required_paths = [
        species_dir / SEARCH_TERMS_FILENAME,
        species_dir / METADATA_CANDIDATES_JSONL_FILENAME,
        species_dir / METADATA_CANDIDATES_CSV_FILENAME,
        species_dir / SUMMARY_FILENAME,
    ]
    for source_name in selected_source_names:
        if source_name not in raw_count_by_source:
            return False
        raw_filename = RAW_FILENAME_BY_SOURCE.get(source_name)
        if not raw_filename:
            return False
        required_paths.append(species_dir / raw_filename)
    return all(path.exists() for path in required_paths)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def filter_openalex_records(
    *,
    species_name: str,
    search_terms: Sequence[SearchTerm],
    records: Sequence[SourceRecord],
) -> list[SourceRecord]:
    enabled_terms = [term for term in search_terms if term.enabled]
    normalized_terms = [_normalize_search_term(term) for term in enabled_terms if _normalize_search_term(term)]
    common_name_terms = {
        _normalize_search_term(term)
        for term in enabled_terms
        if normalize_whitespace(term.term_type) == "common_name" and _normalize_search_term(term)
    }
    output: list[SourceRecord] = []
    for record in records:
        if not _passes_openalex_title_rules(record.title):
            continue
        title_text = normalize_whitespace(record.title).casefold()
        abstract_text = normalize_whitespace(record.abstract).casefold()
        matched_term = _first_matching_term(title_text, abstract_text, normalized_terms)
        if not matched_term:
            continue
        record_query_term = normalize_whitespace(record.query_terms[0]).casefold() if record.query_terms else ""
        if (
            record_query_term in common_name_terms
            and record_query_term not in title_text
            and record_query_term in abstract_text
        ):
            record.openalex_match_strength = "weak"
        output.append(record)
    return output


def _passes_openalex_title_rules(title: str) -> bool:
    normalized_title = normalize_whitespace(title)
    if not normalized_title:
        return False
    lowered = normalized_title.casefold()
    return not any(pattern in lowered for pattern in OPENALEX_EXCLUDED_TITLE_PATTERNS)


def _first_matching_term(title_text: str, abstract_text: str, normalized_terms: Sequence[str]) -> str:
    for term in normalized_terms:
        if term in title_text or term in abstract_text:
            return term
    return ""


def _normalize_search_term(term: SearchTerm) -> str:
    return normalize_whitespace(term.term).casefold()
