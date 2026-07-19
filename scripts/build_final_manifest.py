from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_ALL_MANIFEST = DOWNLOAD_ROOT / "data" / "ALL_manifest.csv"
DEFAULT_FINAL_MANIFEST = DOWNLOAD_ROOT / "data" / "final_manifest.csv"
DEFAULT_DISCOVERY_SUMMARY = DOWNLOAD_ROOT / "discovery_output" / "discovery_summary.json"
DEFAULT_SCREENED_CSV = DOWNLOAD_ROOT / "outputs" / "scibert_screened.cleaned.csv"
DEFAULT_SCREENING_STATS = DOWNLOAD_ROOT / "outputs" / "scibert_screening_stats.cleaned.json"
DEFAULT_DOI_DIR = DOWNLOAD_ROOT / "data" / "doi"
DEFAULT_DOI_CSV = DEFAULT_DOI_DIR / "doi.csv"
DEFAULT_ZOTERO_SUMMARY = (
    DOWNLOAD_ROOT / "data" / "raw" / "external_oa" / "zotero_storage_export" / "zotero_left_refresh_summary.json"
)
DEFAULT_ZOTERO_MATCHES = (
    DOWNLOAD_ROOT / "data" / "raw" / "external_oa" / "zotero_storage_export" / "left_zotero_pdf_matches_latest.csv"
)
DEFAULT_EXTERNAL_OA_PDF_DIR = DOWNLOAD_ROOT / "data" / "raw" / "external_oa" / "pdf"
DEFAULT_PMC_PDF_DIR = DOWNLOAD_ROOT / "data" / "raw" / "pmc" / "pdf"
DEFAULT_PMC_XML_DIR = DOWNLOAD_ROOT / "data" / "raw" / "pmc" / "xml"
DEFAULT_SKILLS_DIR = DOWNLOAD_ROOT / "data" / "raw" / "skills"
DEFAULT_REPORTS_DIR = DOWNLOAD_ROOT / "outputs" / "reports"
DEFAULT_FINAL_SUMMARY_MD = DEFAULT_REPORTS_DIR / "final_manifest_summary.md"
DEFAULT_FINAL_SUMMARY_JSON = DEFAULT_REPORTS_DIR / "final_manifest_summary.json"
DEFAULT_DISCOVERY_SUMMARY_MD = DEFAULT_REPORTS_DIR / "discovery_screening_summary.md"
DEFAULT_DOWNLOAD_STATUS_MD = DEFAULT_REPORTS_DIR / "final_manifest_download_status.md"
DEFAULT_DOWNLOAD_STATUS_JSON = DEFAULT_REPORTS_DIR / "final_manifest_download_status.json"
DEFAULT_MISSING_DOWNLOADS_CSV = DEFAULT_REPORTS_DIR / "final_manifest_missing_downloads.csv"
DEFAULT_SCANSCI_STATE_CSV = DEFAULT_REPORTS_DIR / "scansci_materialization_state.csv"

DISCOVERY_FIELDS = [
    "discovery_source_record_id",
    "discovery_species",
    "discovery_query_term",
    "discovery_source",
    "discovery_relevant_score",
    "discovery_screening_decision",
    "discovery_decision_source",
]
FINAL_FIELDS = [
    "final_included",
    "final_reason",
    "final_source_path",
    "final_updated_at",
]
BASE_REQUIRED_FIELDS = [
    "pmid",
    "pmcid",
    "doi",
    "title",
    "year",
    "journal",
    "has_local_fulltext",
    "resolved_pdf_paths",
    "coverage_bucket",
    "priority_level",
    "impact_factor",
    "journal_quartile",
    "xr_zone",
]
DOWNLOAD_STATUS_FIELDS = [
    "doi",
    "pmid",
    "pmcid",
    "title",
    "journal",
    "year",
    "discovery_species",
    "discovery_source",
    "discovery_query_term",
    "final_reason",
]
SKILLS_MATCH_DETAIL_FIELDS = [
    "skills_relpath",
    "file_name",
    "match_source",
    "match_status",
    "matched_doi",
    "matched_pmid",
    "matched_title",
    "matched_year",
    "matched_journal",
]
ALL_MANIFEST_ONLY_REASON = "all_manifest_pmid_corpus"
MERGED_REASON = "merged_all_and_discovery_keep"
DISCOVERY_ONLY_REASON = "discovery_keep_only"
VERIFIED_SKILLS_STATUSES = {"verified_by_pdf_doi", "verified_by_filename_doi", "verified_by_title_fallback", "duplicate_of_verified"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build project-wide fish final_manifest.csv and final-manifest summaries.")
    parser.add_argument("--all-manifest", default=str(DEFAULT_ALL_MANIFEST))
    parser.add_argument("--final-manifest", default=str(DEFAULT_FINAL_MANIFEST))
    parser.add_argument("--doi-csv", default=str(DEFAULT_DOI_CSV))
    parser.add_argument("--discovery-summary", default=str(DEFAULT_DISCOVERY_SUMMARY))
    parser.add_argument("--screened-csv", default=str(DEFAULT_SCREENED_CSV))
    parser.add_argument("--screening-stats", default=str(DEFAULT_SCREENING_STATS))
    parser.add_argument("--zotero-matches", default=str(DEFAULT_ZOTERO_MATCHES))
    parser.add_argument("--final-summary-md", default=str(DEFAULT_FINAL_SUMMARY_MD))
    parser.add_argument("--final-summary-json", default=str(DEFAULT_FINAL_SUMMARY_JSON))
    parser.add_argument("--discovery-summary-md", default=str(DEFAULT_DISCOVERY_SUMMARY_MD))
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_single_column_csv(path: Path, header: str, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([header])
        for value in values:
            writer.writerow([value])


def normalize_doi(value: str) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text)
    text = re.sub(r"^doi:\s*", "", text)
    return text.strip()


def collect_unique_dois(rows: list[dict[str, str]]) -> list[str]:
    values = {normalize_doi(row.get("doi", "")) for row in rows}
    values.discard("")
    return sorted(values)


def normalize_title(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = re.sub(r"[^0-9a-z]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def title_tokens(value: str) -> list[str]:
    text = normalize_title(value)
    return [token for token in text.split(" ") if token]


def boolish(value: str) -> bool:
    return str(value or "").strip().lower() == "true"


def normalize_pmcid(value: str) -> str:
    text = str(value or "").strip().upper()
    if not text:
        return ""
    match = re.search(r"(PMC\d+)", text)
    if match:
        return match.group(1)
    digits = re.sub(r"\D+", "", text)
    return f"PMC{digits}" if digits else ""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def split_semicolon(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def build_key_variants(doi: str, pmid: str, title: str) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    doi_norm = normalize_doi(doi)
    pmid_norm = str(pmid or "").strip()
    title_norm = normalize_title(title)
    if doi_norm:
        keys.append(("doi", doi_norm))
    if pmid_norm:
        keys.append(("pmid", pmid_norm))
    if title_norm:
        keys.append(("title", title_norm))
    return keys


def build_final_row_indexes(
    final_rows: list[dict[str, str]],
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]], dict[str, list[tuple[int, list[str]]]], dict[str, list[int]]]:
    pmid_index: dict[str, list[int]] = {}
    pmcid_index: dict[str, list[int]] = {}
    title_index: dict[str, list[int]] = {}
    title_token_index: dict[str, list[tuple[int, list[str]]]] = {}
    doi_index: dict[str, list[int]] = {}
    for idx, row in enumerate(final_rows):
        pmid = str(row.get("pmid", "") or "").strip()
        pmcid = normalize_pmcid(row.get("pmcid", ""))
        doi = normalize_doi(row.get("doi", ""))
        title_norm = normalize_title(row.get("title", ""))
        tokens = title_tokens(row.get("title", ""))
        if pmid:
            pmid_index.setdefault(pmid, []).append(idx)
        if pmcid:
            pmcid_index.setdefault(pmcid, []).append(idx)
        if doi:
            doi_index.setdefault(doi, []).append(idx)
        if title_norm:
            title_index.setdefault(title_norm, []).append(idx)
        if tokens:
            title_token_index.setdefault(tokens[0], []).append((idx, tokens))
    return pmid_index, pmcid_index, title_index, title_token_index, doi_index


def find_files_with_suffix(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        return []
    suffix_set = {suffix.lower() for suffix in suffixes}
    return [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffix_set]


def path_to_relpath(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def path_is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_pmcid_from_path(path: Path) -> str:
    match = re.search(r"(PMC\d+)", str(path).upper())
    return match.group(1) if match else ""


def extract_pmid_from_path(path: Path) -> str:
    stem = path.stem.strip()
    if stem.isdigit():
        return stem
    match = re.search(r"(?<!\d)(\d{6,9})(?!\d)", stem)
    return match.group(1) if match else ""


def build_coverage_rows(final_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    return [
        {
            "has_pdf": False,
            "has_xml": False,
            "pmc_pdf": False,
            "pmc_xml": False,
            "zotero_pdf": False,
            "skills_pdf": False,
        }
        for _ in final_rows
    ]


def mark_coverage(coverage_rows: list[dict[str, object]], indices: list[int], *, pdf: bool = False, xml: bool = False, pmc_pdf: bool = False, pmc_xml: bool = False, zotero_pdf: bool = False, skills_pdf: bool = False) -> None:
    for idx in indices:
        state = coverage_rows[idx]
        if pdf:
            state["has_pdf"] = True
        if xml:
            state["has_xml"] = True
        if pmc_pdf:
            state["pmc_pdf"] = True
        if pmc_xml:
            state["pmc_xml"] = True
        if zotero_pdf:
            state["zotero_pdf"] = True
        if skills_pdf:
            state["skills_pdf"] = True


def extract_skills_title_candidates(path: Path) -> list[str]:
    stem = path.stem
    candidates = [stem]
    parts = stem.split("_")
    if len(parts) >= 4 and parts[1].isdigit() and len(parts[1]) == 4:
        candidates.append("_".join(parts[3:]))
    if len(parts) >= 3 and parts[1].isdigit() and len(parts[1]) == 4:
        candidates.append("_".join(parts[2:]))
    seen: list[str] = []
    for candidate in candidates:
        candidate = candidate.strip("_ ").replace("_", " ")
        if candidate and candidate not in seen:
            seen.append(candidate)
    return seen


def extract_skills_metadata(path: Path) -> dict[str, str]:
    stem = path.stem.strip()
    parts = [part for part in stem.split("_") if part]
    if len(parts) >= 4 and parts[1].isdigit() and len(parts[1]) == 4:
        return {
            "author_hint": parts[0],
            "year_hint": parts[1],
            "journal_hint": parts[2],
            "title_hint": "_".join(parts[3:]),
        }
    return {
        "author_hint": "",
        "year_hint": "",
        "journal_hint": "",
        "title_hint": "",
    }


def tokens_prefix_match(candidate_tokens: list[str], title_tokens_value: list[str]) -> bool:
    if not candidate_tokens or len(candidate_tokens) > len(title_tokens_value):
        return False
    last_index = len(candidate_tokens) - 1
    for idx, (candidate, target) in enumerate(zip(candidate_tokens, title_tokens_value)):
        if len(candidate) <= 2 and idx != last_index:
            if candidate != target:
                return False
        elif not target.startswith(candidate):
            return False
    return True


def filter_skills_candidate_indices(
    indices: list[int],
    final_rows: list[dict[str, str]],
    *,
    year_hint: str,
    journal_hint: str,
) -> list[int]:
    filtered = sorted(set(indices))
    if year_hint:
        year_filtered = [idx for idx in filtered if str(final_rows[idx].get("year", "") or "").strip() == year_hint]
        if year_filtered:
            filtered = year_filtered
    if journal_hint:
        journal_hint_norm = normalize_title(journal_hint).replace(" ", "")
        if journal_hint_norm:
            journal_filtered = []
            for idx in filtered:
                journal_norm = normalize_title(
                    str(final_rows[idx].get("journal_norm", "") or final_rows[idx].get("journal", "") or "")
                ).replace(" ", "")
                if journal_norm and (journal_hint_norm in journal_norm or journal_norm.startswith(journal_hint_norm)):
                    journal_filtered.append(idx)
            if journal_filtered:
                filtered = journal_filtered
    return filtered


def match_skills_file_indices(
    path: Path,
    final_rows: list[dict[str, str]],
    title_index: dict[str, list[int]],
    title_token_index: dict[str, list[tuple[int, list[str]]]],
) -> tuple[str, list[int]]:
    metadata = extract_skills_metadata(path)
    for candidate in extract_skills_title_candidates(path):
        normalized = normalize_title(candidate)
        if normalized in title_index:
            indices = filter_skills_candidate_indices(
                title_index[normalized],
                final_rows,
                year_hint=metadata["year_hint"],
                journal_hint=metadata["journal_hint"],
            )
            if len(indices) == 1:
                return "matched", indices
            if len(indices) > 1:
                return "ambiguous", indices

    matched: list[int] = []
    for candidate in extract_skills_title_candidates(path):
        candidate_tokens = title_tokens(candidate)
        if not candidate_tokens:
            continue
        first_token = candidate_tokens[0]
        for idx, target_tokens in title_token_index.get(first_token, []):
            if tokens_prefix_match(candidate_tokens, target_tokens):
                matched.append(idx)
        if matched:
            break
    filtered = filter_skills_candidate_indices(
        matched,
        final_rows,
        year_hint=metadata["year_hint"],
        journal_hint=metadata["journal_hint"],
    )
    if len(filtered) == 1:
        return "matched", filtered
    if len(filtered) > 1:
        return "ambiguous", filtered
    return "unmatched", []


def load_scansci_state_index(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    index: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            canonical_relpath = str(row.get("canonical_relpath", "") or "").strip().replace("\\", "/")
            matched_doi = normalize_doi(row.get("matched_doi", ""))
            verification_status = str(row.get("verification_status", "") or "").strip()
            if not canonical_relpath or not matched_doi or verification_status not in VERIFIED_SKILLS_STATUSES:
                continue
            existing = index.get(canonical_relpath)
            if existing and existing.get("verification_status", "").startswith("verified"):
                continue
            index[canonical_relpath] = {
                "matched_doi": matched_doi,
                "verification_status": verification_status,
                "content_sha256": str(row.get("content_sha256", "") or "").strip().lower(),
                "file_size_bytes": str(row.get("file_size_bytes", "") or "").strip(),
            }
    return index


def load_scansci_verified_pdf_index(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    doi_to_paths: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            matched_doi = normalize_doi(row.get("matched_doi", ""))
            canonical_relpath = str(row.get("canonical_relpath", "") or "").strip().replace("\\", "/")
            verification_status = str(row.get("verification_status", "") or "").strip()
            if not matched_doi or not canonical_relpath or verification_status not in VERIFIED_SKILLS_STATUSES:
                continue
            canonical_path = DOWNLOAD_ROOT / canonical_relpath
            if not canonical_path.exists() or not canonical_path.is_file():
                continue
            bucket = doi_to_paths.setdefault(matched_doi, [])
            if canonical_relpath not in bucket:
                bucket.append(canonical_relpath)
    return doi_to_paths


def analyze_skills_coverage(
    final_rows: list[dict[str, str]],
    skills_dir: Path,
    scansci_state_csv_path: Path | None = None,
) -> tuple[dict[str, object], list[dict[str, str]]]:
    _pmid_index, _pmcid_index, title_index, title_token_index, doi_index = build_final_row_indexes(final_rows)
    scansci_state_index = load_scansci_state_index(scansci_state_csv_path or DEFAULT_SCANSCI_STATE_CSV)
    scansci_pdf_index = load_scansci_verified_pdf_index(scansci_state_csv_path or DEFAULT_SCANSCI_STATE_CSV)
    skills_files = sorted(find_files_with_suffix(skills_dir, (".pdf",)))

    detail_rows: list[dict[str, str]] = []
    file_matched_doi_set: set[str] = set()
    matched_row_index_set: set[int] = set()
    state_verified_doi_set: set[str] = set()
    state_verified_target_files = 0

    matched_files = 0
    ambiguous_files = 0
    unmatched_files = 0

    for doi, relpaths in scansci_pdf_index.items():
        in_scope = False
        for relpath in relpaths:
            canonical_path = DOWNLOAD_ROOT / relpath
            if canonical_path.exists() and canonical_path.is_file() and path_is_within(canonical_path, skills_dir):
                state_verified_target_files += 1
                in_scope = True
        if in_scope:
            state_verified_doi_set.add(doi)

    for path in skills_files:
        skills_relpath = path_to_relpath(path, skills_dir)
        match_status, indices, match_source = match_skills_file_to_final_indices(
            path,
            final_rows,
            title_index,
            title_token_index,
            doi_index,
            scansci_state_index,
        )
        detail_row = {
            "skills_relpath": skills_relpath,
            "file_name": path.name,
            "match_source": match_source,
            "match_status": match_status,
            "matched_doi": "",
            "matched_pmid": "",
            "matched_title": "",
            "matched_year": "",
            "matched_journal": "",
        }

        if match_status == "matched" and indices:
            matched_files += 1
            row = final_rows[indices[0]]
            doi = normalize_doi(row.get("doi", ""))
            if doi:
                file_matched_doi_set.add(doi)
            matched_row_index_set.update(indices)
            detail_row.update(
                {
                    "matched_doi": doi,
                    "matched_pmid": str(row.get("pmid", "") or ""),
                    "matched_title": str(row.get("title", "") or ""),
                    "matched_year": str(row.get("year", "") or ""),
                    "matched_journal": str(row.get("journal", "") or ""),
                }
            )
        elif match_status == "ambiguous":
            ambiguous_files += 1
        else:
            unmatched_files += 1

        detail_rows.append(detail_row)

    union_doi_set = file_matched_doi_set | state_verified_doi_set
    payload: dict[str, object] = {
        "scanned_skills_pdf_files": len(skills_files),
        "skills_matched_files": matched_files,
        "skills_matched_row_count": len(matched_row_index_set),
        "skills_file_matched_unique_doi_rows": len(file_matched_doi_set),
        "skills_matched_via_scansci_state_files": sum(
            1 for row in detail_rows if row["match_source"] == "scansci_state" and row["match_status"] == "matched"
        ),
        "skills_matched_via_filename_files": sum(
            1 for row in detail_rows if row["match_source"] == "filename" and row["match_status"] == "matched"
        ),
        "skills_unmatched_files": unmatched_files,
        "skills_ambiguous_files": ambiguous_files,
        "skills_duplicate_file_hits": max(0, matched_files - len(file_matched_doi_set)),
        "skills_nonmatching_files": unmatched_files + ambiguous_files,
        "scansci_verified_effective_doi_rows": len(state_verified_doi_set),
        "scansci_verified_target_files": state_verified_target_files,
        "skills_state_only_effective_doi_rows": len(state_verified_doi_set - file_matched_doi_set),
        "skills_effective_doi_rows": len(union_doi_set),
        "skills_union_effective_doi_rows": len(union_doi_set),
        "skills_file_matched_doi_values": sorted(file_matched_doi_set),
        "skills_state_verified_doi_values": sorted(state_verified_doi_set),
        "skills_union_doi_values": sorted(union_doi_set),
    }
    return payload, detail_rows


def match_skills_file_to_final_indices(
    path: Path,
    final_rows: list[dict[str, str]],
    title_index: dict[str, list[int]],
    title_token_index: dict[str, list[tuple[int, list[str]]]],
    doi_index: dict[str, list[int]],
    scansci_state_index: dict[str, dict[str, str]] | None = None,
) -> tuple[str, list[int], str]:
    download_relpath = path_to_relpath(path, DOWNLOAD_ROOT)
    if scansci_state_index:
        state_match = scansci_state_index.get(download_relpath)
        if state_match is not None:
            expected_size = str(state_match.get("file_size_bytes", "") or "").strip()
            actual_size = str(path.stat().st_size)
            size_ok = not expected_size or expected_size == actual_size
            hash_ok = True
            expected_hash = str(state_match.get("content_sha256", "") or "").strip().lower()
            if size_ok and expected_hash:
                hash_ok = sha256_file(path).lower() == expected_hash
            if size_ok and hash_ok:
                state_doi = normalize_doi(state_match.get("matched_doi", ""))
                indices = sorted(set(doi_index.get(state_doi, []))) if state_doi else []
                if indices:
                    return "matched", indices, "scansci_state"

    match_status, indices = match_skills_file_indices(path, final_rows, title_index, title_token_index)
    return match_status, indices, "filename"


def collect_final_manifest_unique_dois(final_rows: list[dict[str, str]]) -> set[str]:
    return {normalize_doi(row.get("doi", "")) for row in final_rows if normalize_doi(row.get("doi", ""))}


def add_indices_to_doi_set(final_rows: list[dict[str, str]], indices: list[int], target: set[str]) -> None:
    for idx in indices:
        doi = normalize_doi(final_rows[idx].get("doi", ""))
        if doi:
            target.add(doi)


def ensure_fieldnames(base_fields: list[str]) -> list[str]:
    fieldnames = list(base_fields)
    for field in BASE_REQUIRED_FIELDS + DISCOVERY_FIELDS + FINAL_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)
    return fieldnames


def append_unique_value(row: dict[str, str], field: str, value: str, sep: str = " | ") -> None:
    value = str(value or "").strip()
    if not value:
        return
    existing = [part.strip() for part in str(row.get(field, "") or "").split(sep) if part.strip()]
    if value not in existing:
        existing.append(value)
        row[field] = sep.join(existing)


def append_unique_path(row: dict[str, str], field: str, value: str) -> None:
    value = str(value or "").strip()
    if not value:
        return
    existing = split_semicolon(row.get(field, ""))
    if value not in existing:
        existing.append(value)
        row[field] = ";".join(existing)


def overlay_if_missing(target: dict[str, str], source: dict[str, str], fields: list[str]) -> None:
    for field in fields:
        if not str(target.get(field, "") or "").strip():
            target[field] = str(source.get(field, "") or "")


def build_zotero_index(matches_rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in matches_rows:
        if str(row.get("matched_pdf", "") or "").strip().lower() != "true":
            continue
        project_pdf = str(row.get("project_pdf", "") or "").strip()
        if not project_pdf:
            continue
        for key in build_key_variants(row.get("doi", ""), row.get("pmid", ""), row.get("title", "")):
            index.setdefault(key, row)
    return index


def enrich_all_manifest_rows(
    all_rows: list[dict[str, str]],
    zotero_index: dict[tuple[str, str], dict[str, str]],
    scansci_pdf_index: dict[str, list[str]],
) -> tuple[list[dict[str, str]], dict[tuple[str, str], int], list[str]]:
    fieldnames = ensure_fieldnames(list(all_rows[0].keys()) if all_rows else [])
    enriched_rows: list[dict[str, str]] = []
    key_to_index: dict[tuple[str, str], int] = {}
    doi_to_index: dict[str, int] = {}

    for raw_row in all_rows:
        row = {field: str(raw_row.get(field, "") or "") for field in fieldnames}
        doi = normalize_doi(row.get("doi", ""))
        if not doi:
            continue
        if row.get("pmc_pdf_path", "").strip():
            append_unique_path(row, "resolved_pdf_paths", row["pmc_pdf_path"])
        zotero_row = None
        for key in build_key_variants(doi, row.get("pmid", ""), row.get("title", "")):
            if key in zotero_index:
                zotero_row = zotero_index[key]
                break
        if zotero_row:
            append_unique_path(row, "resolved_pdf_paths", zotero_row.get("project_pdf", ""))
        supplement_fulltext_from_scansci(row, doi, scansci_pdf_index)
        if row.get("resolved_pdf_paths", "").strip() or boolish(row.get("local_pdf_present", "")) or boolish(row.get("downloaded_pdf", "")):
            row["has_local_fulltext"] = "true"

        existing_index = doi_to_index.get(doi)
        if existing_index is not None:
            existing_row = enriched_rows[existing_index]
            overlay_if_missing(existing_row, row, fieldnames)
            append_unique_path(existing_row, "resolved_pdf_paths", row.get("resolved_pdf_paths", ""))
            if (
                row.get("resolved_pdf_paths", "").strip()
                or boolish(row.get("local_pdf_present", ""))
                or boolish(row.get("downloaded_pdf", ""))
            ):
                existing_row["has_local_fulltext"] = "true"
            for key in build_key_variants(doi, row.get("pmid", ""), row.get("title", "")):
                key_to_index.setdefault(key, existing_index)
            continue

        row["final_included"] = "true"
        row["final_reason"] = ALL_MANIFEST_ONLY_REASON
        row["final_source_path"] = "all_manifest"
        row["final_updated_at"] = ""
        row_index = len(enriched_rows)
        enriched_rows.append(row)
        doi_to_index[doi] = row_index
        for key in build_key_variants(doi, row.get("pmid", ""), row.get("title", "")):
            key_to_index.setdefault(key, row_index)

    return enriched_rows, key_to_index, fieldnames


def supplement_fulltext_from_zotero(
    row: dict[str, str],
    doi: str,
    pmid: str,
    title: str,
    zotero_index: dict[tuple[str, str], dict[str, str]],
) -> None:
    for key in build_key_variants(doi, pmid, title):
        zotero_row = zotero_index.get(key)
        if zotero_row:
            append_unique_path(row, "resolved_pdf_paths", zotero_row.get("project_pdf", ""))
            break
    if row.get("resolved_pdf_paths", "").strip():
        row["has_local_fulltext"] = "true"


def supplement_fulltext_from_scansci(
    row: dict[str, str],
    doi: str,
    scansci_pdf_index: dict[str, list[str]],
) -> None:
    for canonical_relpath in scansci_pdf_index.get(normalize_doi(doi), []):
        append_unique_path(row, "resolved_pdf_paths", canonical_relpath)
    if row.get("resolved_pdf_paths", "").strip():
        row["has_local_fulltext"] = "true"


def merge_discovery_keep_into_final(
    final_rows: list[dict[str, str]],
    final_key_to_index: dict[tuple[str, str], int],
    screened_rows: list[dict[str, str]],
    zotero_index: dict[tuple[str, str], dict[str, str]],
    scansci_pdf_index: dict[str, list[str]],
    fieldnames: list[str],
    generated_at: str,
) -> Counter:
    counts = Counter()

    for screened_row in screened_rows:
        if str(screened_row.get("decision", "")).strip() != "keep":
            continue

        counts["discovery_keep_rows_total"] += 1
        doi = normalize_doi(screened_row.get("doi", ""))
        pmid = str(screened_row.get("pmid", "") or "").strip()
        title = str(screened_row.get("title", "") or "")

        if not doi:
            counts["discovery_keep_rows_without_doi"] += 1
            continue

        counts["discovery_keep_rows_with_doi"] += 1
        keys = build_key_variants(doi, pmid, title)
        target_index = None
        for key in keys:
            if key in final_key_to_index:
                target_index = final_key_to_index[key]
                break

        if target_index is not None:
            row = final_rows[target_index]
            append_unique_value(row, "discovery_source_record_id", screened_row.get("source_record_id", ""))
            append_unique_value(row, "discovery_species", screened_row.get("species", ""))
            append_unique_value(row, "discovery_query_term", screened_row.get("query_term", ""))
            append_unique_value(row, "discovery_source", screened_row.get("source", ""))
            append_unique_value(row, "discovery_relevant_score", screened_row.get("relevant_score", ""))
            append_unique_value(row, "discovery_screening_decision", screened_row.get("decision", ""))
            append_unique_value(row, "discovery_decision_source", screened_row.get("decision_source", ""))
            append_unique_value(row, "final_source_path", "scibert_keep", sep=";")
            row["final_updated_at"] = generated_at
            current_reason = str(row.get("final_reason", "") or "")
            if current_reason == ALL_MANIFEST_ONLY_REASON:
                row["final_reason"] = MERGED_REASON
                counts["discovery_keep_matched_all_manifest_rows"] += 1
            else:
                counts["discovery_keep_collapsed_into_existing_final_rows"] += 1
            continue

        row = {field: "" for field in fieldnames}
        row["doi"] = doi
        row["pmid"] = pmid
        row["pmcid"] = ""
        row["title"] = title
        row["year"] = str(screened_row.get("year", "") or "")
        row["journal"] = str(screened_row.get("journal", "") or "")
        row["has_local_fulltext"] = "false"
        row["resolved_pdf_paths"] = ""
        row["coverage_bucket"] = ""
        row["priority_level"] = ""
        row["impact_factor"] = ""
        row["journal_quartile"] = ""
        row["xr_zone"] = ""
        supplement_fulltext_from_zotero(row, doi, pmid, title, zotero_index)
        supplement_fulltext_from_scansci(row, doi, scansci_pdf_index)
        row["discovery_source_record_id"] = str(screened_row.get("source_record_id", "") or "")
        row["discovery_species"] = str(screened_row.get("species", "") or "")
        row["discovery_query_term"] = str(screened_row.get("query_term", "") or "")
        row["discovery_source"] = str(screened_row.get("source", "") or "")
        row["discovery_relevant_score"] = str(screened_row.get("relevant_score", "") or "")
        row["discovery_screening_decision"] = str(screened_row.get("decision", "") or "")
        row["discovery_decision_source"] = str(screened_row.get("decision_source", "") or "")
        row["final_included"] = "true"
        row["final_reason"] = DISCOVERY_ONLY_REASON
        row["final_source_path"] = "scibert_keep"
        row["final_updated_at"] = generated_at
        final_index = len(final_rows)
        final_rows.append(row)
        for key in keys:
            final_key_to_index.setdefault(key, final_index)
        counts["discovery_keep_only_rows"] += 1

    counts["final_manifest_rows"] = len(final_rows)
    return counts


def build_discovery_summary_markdown(discovery_summary: dict, screening_stats: dict, final_counts: Counter) -> str:
    raw_counts = discovery_summary.get("raw_count_by_source", {})
    species_count = discovery_summary.get("species_count", len(discovery_summary.get("species_summaries", [])))
    dedup_count = discovery_summary.get("dedup_record_count", 0)
    input_count = screening_stats.get("input_count", 0)
    keep_count = screening_stats.get("keep_count", 0)
    review_count = screening_stats.get("review_count", 0)
    drop_count = screening_stats.get("drop_count", 0)
    hard_drop_count = screening_stats.get("hard_drop_count", 0)
    model_drop_count = max(0, drop_count - hard_drop_count)

    lines = [
        "# Discovery Screening Summary",
        "",
        "## Overview",
        f"- Species searched: {species_count}",
        f"- Raw PubMed hits: {raw_counts.get('pubmed', 0)}",
        f"- Raw Europe PMC hits: {raw_counts.get('europepmc', 0)}",
        f"- Raw OpenAlex hits: {raw_counts.get('openalex', 0)}",
        f"- Discovery deduplicated records: {dedup_count}",
        f"- SciBERT screened input rows: {input_count}",
        "",
        "## Decision Buckets",
        f"- Keep: {keep_count}",
        f"- Review: {review_count}",
        f"- Drop: {drop_count}",
        "",
        "## Drop Breakdown",
        f"- Rule-based hard_drop within drop: {hard_drop_count}",
        f"- Model drop within drop: {model_drop_count}",
        "",
        "## Project Final Candidates",
        f"- Keep rows with DOI: {final_counts.get('discovery_keep_rows_with_doi', 0)}",
        f"- Keep rows without DOI (excluded from final_manifest): {final_counts.get('discovery_keep_rows_without_doi', 0)}",
        f"- Discovery keep rows already covered by ALL_manifest DOI corpus: {final_counts.get('discovery_keep_matched_all_manifest_rows', 0)}",
        f"- Discovery keep DOI rows added as new project records: {final_counts.get('discovery_keep_only_rows', 0)}",
        f"- Final project union rows after DOI merge: {final_counts.get('final_manifest_rows', 0)}",
        "",
        "## Conclusion",
        f"- Discovery found {dedup_count} deduplicated records across {species_count} species.",
        f"- SciBERT retained {keep_count} records in the keep bucket and {keep_count + review_count} records in keep/review combined.",
        f"- Project final_manifest now represents the DOI-bearing union of the earlier PMID corpus (ALL_manifest) and discovery keep.",
        "",
    ]
    return "\n".join(lines)


def build_final_summary_payload(final_rows: list[dict[str, str]], all_manifest_doi_rows: int, final_counts: Counter) -> dict:
    final_reason_counts = Counter(row.get("final_reason", "") for row in final_rows)
    final_source_counts = Counter(row.get("final_source_path", "") for row in final_rows)
    doi_count = sum(1 for row in final_rows if str(row.get("doi", "")).strip())
    pmid_count = sum(1 for row in final_rows if str(row.get("pmid", "")).strip())

    return {
        "generated_at": now_iso(),
        "all_manifest_doi_rows": all_manifest_doi_rows,
        "discovery_keep_rows_total": final_counts.get("discovery_keep_rows_total", 0),
        "discovery_keep_rows_with_doi": final_counts.get("discovery_keep_rows_with_doi", 0),
        "discovery_keep_rows_without_doi": final_counts.get("discovery_keep_rows_without_doi", 0),
        "discovery_keep_matched_all_manifest_rows": final_counts.get("discovery_keep_matched_all_manifest_rows", 0),
        "discovery_keep_only_rows": final_counts.get("discovery_keep_only_rows", 0),
        "discovery_keep_collapsed_into_existing_final_rows": final_counts.get("discovery_keep_collapsed_into_existing_final_rows", 0),
        "final_manifest_rows": len(final_rows),
        "final_reason_counts": dict(final_reason_counts),
        "final_source_path_counts": dict(final_source_counts),
        "doi_present_count": doi_count,
        "pmid_present_count": pmid_count,
    }


def build_final_summary_markdown(summary: dict) -> str:
    lines = [
        "# Final Manifest Summary",
        "",
        "## Overview",
        f"- ALL_manifest DOI rows: {summary['all_manifest_doi_rows']}",
        f"- Discovery keep rows total: {summary['discovery_keep_rows_total']}",
        f"- Discovery keep rows with DOI: {summary['discovery_keep_rows_with_doi']}",
        f"- Discovery keep rows without DOI: {summary['discovery_keep_rows_without_doi']}",
        f"- Discovery keep rows already covered by ALL_manifest DOI corpus: {summary['discovery_keep_matched_all_manifest_rows']}",
        f"- Discovery keep DOI rows added as new project records: {summary['discovery_keep_only_rows']}",
        f"- Discovery keep rows collapsed during final dedup: {summary['discovery_keep_collapsed_into_existing_final_rows']}",
        f"- Final manifest rows: {summary['final_manifest_rows']}",
        "",
        "## Final Keys",
        f"- DOI present: {summary['doi_present_count']}",
        f"- PMID present: {summary['pmid_present_count']}",
        "",
        "## Final Reasons",
    ]
    for key, value in sorted(summary["final_reason_counts"].items()):
        lines.append(f"- {key or 'blank'}: {value}")
    lines.extend(["", "## Source Paths"])
    for key, value in sorted(summary["final_source_path_counts"].items()):
        lines.append(f"- {key or 'blank'}: {value}")
    lines.append("")
    return "\n".join(lines)


def build_download_status_payload(
    final_rows: list[dict[str, str]],
    external_oa_pdf_dir: Path,
    pmc_pdf_dir: Path,
    pmc_xml_dir: Path,
    skills_dir: Path,
    scansci_state_csv_path: Path | None = None,
) -> tuple[dict, list[dict[str, str]]]:
    pmid_index, pmcid_index, _title_index, _title_token_index, _doi_index = build_final_row_indexes(final_rows)
    coverage_rows = build_coverage_rows(final_rows)
    counts = Counter()
    missing_rows: list[dict[str, str]] = []
    final_manifest_unique_doi_set = collect_final_manifest_unique_dois(final_rows)
    external_oa_doi_set: set[str] = set()
    pmc_pdf_doi_set: set[str] = set()
    pmc_xml_doi_set: set[str] = set()
    skills_analysis, _skills_detail_rows = analyze_skills_coverage(
        final_rows=final_rows,
        skills_dir=skills_dir,
        scansci_state_csv_path=scansci_state_csv_path,
    )
    skills_doi_set = {
        normalize_doi(str(value or ""))
        for value in skills_analysis.get("skills_union_doi_values", [])
        if normalize_doi(str(value or ""))
    }

    external_oa_files = find_files_with_suffix(external_oa_pdf_dir, (".pdf",))
    pmc_pdf_files = find_files_with_suffix(pmc_pdf_dir, (".pdf",))
    pmc_xml_files = find_files_with_suffix(pmc_xml_dir, (".xml", ".nxml"))

    for path in external_oa_files:
        pmid = extract_pmid_from_path(path)
        if pmid and pmid in pmid_index:
            indices = pmid_index[pmid]
            mark_coverage(coverage_rows, indices, pdf=True, zotero_pdf=True)
            add_indices_to_doi_set(final_rows, indices, external_oa_doi_set)
            counts["external_oa_matched_files"] += 1
        else:
            counts["external_oa_unmatched_files"] += 1

    for path in pmc_pdf_files:
        pmcid = extract_pmcid_from_path(path)
        pmid = extract_pmid_from_path(path)
        indices: list[int] = []
        if pmcid and pmcid in pmcid_index:
            indices = pmcid_index[pmcid]
        elif pmid and pmid in pmid_index:
            indices = pmid_index[pmid]
        if indices:
            mark_coverage(coverage_rows, indices, pdf=True, pmc_pdf=True)
            add_indices_to_doi_set(final_rows, indices, pmc_pdf_doi_set)
            counts["pmc_pdf_matched_files"] += 1
        else:
            counts["pmc_pdf_unmatched_files"] += 1

    for path in pmc_xml_files:
        pmcid = extract_pmcid_from_path(path)
        pmid = extract_pmid_from_path(path)
        indices: list[int] = []
        if pmcid and pmcid in pmcid_index:
            indices = pmcid_index[pmcid]
        elif pmid and pmid in pmid_index:
            indices = pmid_index[pmid]
        if indices:
            mark_coverage(coverage_rows, indices, xml=True, pmc_xml=True)
            add_indices_to_doi_set(final_rows, indices, pmc_xml_doi_set)
            counts["pmc_xml_matched_files"] += 1
        else:
            counts["pmc_xml_unmatched_files"] += 1

    for idx, row in enumerate(final_rows):
        doi = normalize_doi(row.get("doi", ""))
        if doi and doi in skills_doi_set:
            mark_coverage(coverage_rows, [idx], pdf=True, skills_pdf=True)

    pmc_union_doi_set = pmc_pdf_doi_set | pmc_xml_doi_set
    pmc_overlap_doi_set = pmc_pdf_doi_set & pmc_xml_doi_set
    downloaded_unique_doi_set = external_oa_doi_set | pmc_pdf_doi_set | pmc_xml_doi_set | skills_doi_set
    missing_unique_doi_set = final_manifest_unique_doi_set - downloaded_unique_doi_set

    for row, state in zip(final_rows, coverage_rows):
        downloaded = bool(state["has_pdf"] or state["has_xml"])
        if downloaded:
            counts["downloaded_rows"] += 1
            if state["pmc_pdf"]:
                counts["pmc_pdf_rows"] += 1
            if state["pmc_xml"]:
                counts["pmc_xml_rows"] += 1
            if state["zotero_pdf"]:
                counts["zotero_pdf_rows"] += 1
            if state["skills_pdf"]:
                counts["skills_pdf_rows"] += 1
            if state["has_pdf"] and state["has_xml"]:
                counts["pdf_and_xml_rows"] += 1
            elif state["has_pdf"]:
                counts["pdf_only_rows"] += 1
            elif state["has_xml"]:
                counts["xml_only_rows"] += 1
        else:
            counts["missing_rows"] += 1
            missing_rows.append({field: str(row.get(field, "") or "") for field in DOWNLOAD_STATUS_FIELDS})

    payload = {
        "generated_at": now_iso(),
        "final_manifest_rows": len(final_rows),
        "final_manifest_unique_doi_rows": len(final_manifest_unique_doi_set),
        "downloaded_rows": counts.get("downloaded_rows", 0),
        "missing_rows": counts.get("missing_rows", 0),
        "downloaded_unique_doi_rows": len(downloaded_unique_doi_set),
        "missing_unique_doi_rows": len(missing_unique_doi_set),
        "pmc_pdf_rows": counts.get("pmc_pdf_rows", 0),
        "pmc_xml_rows": counts.get("pmc_xml_rows", 0),
        "zotero_pdf_rows": counts.get("zotero_pdf_rows", 0),
        "skills_pdf_rows": counts.get("skills_pdf_rows", 0),
        "external_oa_effective_doi_rows": len(external_oa_doi_set),
        "pmc_pdf_effective_doi_rows": len(pmc_pdf_doi_set),
        "pmc_xml_effective_doi_rows": len(pmc_xml_doi_set),
        "pmc_union_effective_doi_rows": len(pmc_union_doi_set),
        "skills_effective_doi_rows": len(skills_doi_set),
        "skills_union_effective_doi_rows": len(skills_doi_set),
        "scansci_verified_effective_doi_rows": int(skills_analysis["scansci_verified_effective_doi_rows"]),
        "scansci_verified_target_files": int(skills_analysis["scansci_verified_target_files"]),
        "pmc_overlap_doi_rows": len(pmc_overlap_doi_set),
        "pdf_only_rows": counts.get("pdf_only_rows", 0),
        "xml_only_rows": counts.get("xml_only_rows", 0),
        "pdf_and_xml_rows": counts.get("pdf_and_xml_rows", 0),
        "scanned_external_oa_pdf_files": len(external_oa_files),
        "scanned_pmc_pdf_files": len(pmc_pdf_files),
        "scanned_pmc_xml_files": len(pmc_xml_files),
        "scanned_skills_pdf_files": int(skills_analysis["scanned_skills_pdf_files"]),
        "external_oa_matched_files": counts.get("external_oa_matched_files", 0),
        "external_oa_unmatched_files": counts.get("external_oa_unmatched_files", 0),
        "pmc_pdf_matched_files": counts.get("pmc_pdf_matched_files", 0),
        "pmc_pdf_unmatched_files": counts.get("pmc_pdf_unmatched_files", 0),
        "pmc_xml_matched_files": counts.get("pmc_xml_matched_files", 0),
        "pmc_xml_unmatched_files": counts.get("pmc_xml_unmatched_files", 0),
        "skills_matched_files": int(skills_analysis["skills_matched_files"]),
        "skills_matched_row_count": int(skills_analysis["skills_matched_row_count"]),
        "skills_file_matched_unique_doi_rows": int(skills_analysis["skills_file_matched_unique_doi_rows"]),
        "skills_matched_via_scansci_state_files": int(skills_analysis["skills_matched_via_scansci_state_files"]),
        "skills_matched_via_filename_files": int(skills_analysis["skills_matched_via_filename_files"]),
        "skills_unmatched_files": int(skills_analysis["skills_unmatched_files"]),
        "skills_ambiguous_files": int(skills_analysis["skills_ambiguous_files"]),
        "skills_duplicate_file_hits": int(skills_analysis["skills_duplicate_file_hits"]),
        "skills_nonmatching_files": int(skills_analysis["skills_nonmatching_files"]),
        "skills_state_only_effective_doi_rows": int(skills_analysis["skills_state_only_effective_doi_rows"]),
        "downloaded_unique_doi_values": sorted(downloaded_unique_doi_set),
    }
    return payload, missing_rows


def build_download_status_markdown(summary: dict) -> str:
    final_manifest_unique_doi_rows = summary["final_manifest_unique_doi_rows"]
    downloaded_unique_doi_rows = summary["downloaded_unique_doi_rows"]
    missing_unique_doi_rows = summary["missing_unique_doi_rows"]
    total = summary["final_manifest_rows"]
    downloaded = summary["downloaded_rows"]
    missing = summary["missing_rows"]
    lines = [
        "# Final Manifest Download Status",
        "",
        "## DOI-Level Overview",
        f"- Final manifest unique DOI rows: {final_manifest_unique_doi_rows}",
        f"- Downloaded unique DOI rows: {downloaded_unique_doi_rows}",
        f"- Missing unique DOI rows: {missing_unique_doi_rows}",
        f"- DOI-level coverage: {downloaded_unique_doi_rows}/{final_manifest_unique_doi_rows}",
        "",
        "## DOI-Level Source Breakdown",
        f"- external_oa effective DOI rows: {summary['external_oa_effective_doi_rows']}",
        f"- PMC PDF effective DOI rows: {summary['pmc_pdf_effective_doi_rows']}",
        f"- PMC XML effective DOI rows: {summary['pmc_xml_effective_doi_rows']}",
        f"- PMC union effective DOI rows: {summary['pmc_union_effective_doi_rows']}",
        f"- PMC overlap DOI rows: {summary['pmc_overlap_doi_rows']}",
        f"- skills effective DOI rows (file match OR verified state): {summary['skills_effective_doi_rows']}",
        f"- skills file-matched unique DOI rows: {summary['skills_file_matched_unique_doi_rows']}",
        f"- skills state-only effective DOI rows: {summary['skills_state_only_effective_doi_rows']}",
        f"- scansci verified effective DOI rows: {summary['scansci_verified_effective_doi_rows']}",
        "",
        "## Compatibility Overview",
        "- DOI-level is the primary metric. Row-level values below are kept for compatibility.",
        f"- Final manifest rows: {total}",
        f"- Downloaded locally: {downloaded}",
        f"- Missing local fulltext: {missing}",
        "",
        "## Scanned Local Files",
        f"- external_oa/pdf files scanned: {summary['scanned_external_oa_pdf_files']}",
        f"- pmc/pdf files scanned: {summary['scanned_pmc_pdf_files']}",
        f"- pmc/xml files scanned: {summary['scanned_pmc_xml_files']}",
        f"- skills pdf files scanned: {summary['scanned_skills_pdf_files']}",
        f"- scansci verified target files from state: {summary['scansci_verified_target_files']}",
        "",
        "## Source Breakdown",
        f"- PMC PDF rows: {summary['pmc_pdf_rows']}",
        f"- PMC XML rows: {summary['pmc_xml_rows']}",
        f"- Zotero PDF rows: {summary['zotero_pdf_rows']}",
        f"- Skills PDF rows: {summary['skills_pdf_rows']}",
        "",
        "## Matching Diagnostics",
        f"- external_oa matched files: {summary['external_oa_matched_files']}",
        f"- external_oa unmatched files: {summary['external_oa_unmatched_files']}",
        f"- pmc/pdf matched files: {summary['pmc_pdf_matched_files']}",
        f"- pmc/pdf unmatched files: {summary['pmc_pdf_unmatched_files']}",
        f"- pmc/xml matched files: {summary['pmc_xml_matched_files']}",
        f"- pmc/xml unmatched files: {summary['pmc_xml_unmatched_files']}",
        f"- skills matched files: {summary['skills_matched_files']}",
        f"- skills matched row count: {summary['skills_matched_row_count']}",
        f"- skills unmatched files: {summary['skills_unmatched_files']}",
        f"- skills ambiguous files: {summary['skills_ambiguous_files']}",
        f"- skills duplicate matched file hits: {summary['skills_duplicate_file_hits']}",
        f"- skills nonmatching files: {summary['skills_nonmatching_files']}",
        "",
        "## Format Breakdown",
        f"- PDF only rows: {summary['pdf_only_rows']}",
        f"- XML only rows: {summary['xml_only_rows']}",
        f"- Rows with both PDF and XML: {summary['pdf_and_xml_rows']}",
        "",
        "## Coverage Reading",
        f"- Downloaded ratio: {downloaded}/{total}",
        f"- Missing ratio: {missing}/{total}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    all_manifest_path = Path(args.all_manifest)
    final_manifest_path = Path(args.final_manifest)
    doi_csv_path = Path(args.doi_csv)
    discovery_summary_path = Path(args.discovery_summary)
    screened_csv_path = Path(args.screened_csv)
    screening_stats_path = Path(args.screening_stats)
    zotero_matches_path = Path(args.zotero_matches)
    final_summary_md_path = Path(args.final_summary_md)
    final_summary_json_path = Path(args.final_summary_json)
    discovery_summary_md_path = Path(args.discovery_summary_md)

    generated_at = now_iso()
    all_rows = read_csv(all_manifest_path)
    discovery_summary = read_json(discovery_summary_path)
    screened_rows = read_csv(screened_csv_path)
    screening_stats = read_json(screening_stats_path)
    zotero_matches_rows = read_csv(zotero_matches_path)
    scansci_pdf_index = load_scansci_verified_pdf_index(DEFAULT_SCANSCI_STATE_CSV)

    zotero_index = build_zotero_index(zotero_matches_rows)
    final_rows, final_key_to_index, fieldnames = enrich_all_manifest_rows(all_rows, zotero_index, scansci_pdf_index)
    all_manifest_doi_rows = len(final_rows)
    final_counts = merge_discovery_keep_into_final(
        final_rows=final_rows,
        final_key_to_index=final_key_to_index,
        screened_rows=screened_rows,
        zotero_index=zotero_index,
        scansci_pdf_index=scansci_pdf_index,
        fieldnames=fieldnames,
        generated_at=generated_at,
    )

    write_csv(final_manifest_path, final_rows, fieldnames)
    doi_rows = collect_unique_dois(final_rows)
    write_single_column_csv(doi_csv_path, "doi", doi_rows)
    write_text(discovery_summary_md_path, build_discovery_summary_markdown(discovery_summary, screening_stats, final_counts))

    final_summary_payload = build_final_summary_payload(
        final_rows=final_rows,
        all_manifest_doi_rows=all_manifest_doi_rows,
        final_counts=final_counts,
    )
    write_json(final_summary_json_path, final_summary_payload)
    write_text(final_summary_md_path, build_final_summary_markdown(final_summary_payload))

    print(
        json.dumps(
            {
                "final_manifest": str(final_manifest_path),
                "doi_csv": str(doi_csv_path),
                "final_manifest_summary_md": str(final_summary_md_path),
                "final_manifest_summary_json": str(final_summary_json_path),
                "discovery_screening_summary_md": str(discovery_summary_md_path),
                "final_manifest_rows": len(final_rows),
                "doi_rows": len(doi_rows),
                "all_manifest_doi_rows": all_manifest_doi_rows,
                "discovery_keep_rows_total": final_counts.get("discovery_keep_rows_total", 0),
                "discovery_keep_rows_with_doi": final_counts.get("discovery_keep_rows_with_doi", 0),
                "discovery_keep_rows_without_doi": final_counts.get("discovery_keep_rows_without_doi", 0),
                "discovery_keep_matched_all_manifest_rows": final_counts.get("discovery_keep_matched_all_manifest_rows", 0),
                "discovery_keep_only_rows": final_counts.get("discovery_keep_only_rows", 0),
                "discovery_keep_collapsed_into_existing_final_rows": final_counts.get("discovery_keep_collapsed_into_existing_final_rows", 0),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
