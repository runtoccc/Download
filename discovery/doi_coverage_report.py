from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .config import ROOT
from .utils import atomic_write_json, atomic_write_text, ensure_directory, normalize_doi, normalize_whitespace, utc_timestamp


DEFAULT_SCREENED_CSV_PATH = ROOT / "outputs" / "scibert_screened.csv"
DEFAULT_SCREENING_STATS_PATH = ROOT / "outputs" / "scibert_screening_stats.json"
DEFAULT_PMC_DOWNLOAD_LOG_PATH = ROOT / "data" / "raw" / "pmc" / "logs" / "download_results.csv"
DEFAULT_ZOTERO_MATCHES_PATH = ROOT / "data" / "raw" / "external_oa" / "zotero_storage_export" / "left_zotero_pdf_matches_latest.csv"
DEFAULT_ZOTERO_SUMMARY_PATH = ROOT / "data" / "raw" / "external_oa" / "zotero_storage_export" / "zotero_left_refresh_summary.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "reports"
DEFAULT_OUTPUT_PREFIX = "doi_fulltext_coverage_report"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a DOI-based coverage report for screened fish literature and full-text downloads.")
    parser.add_argument("--screened-csv", default=str(DEFAULT_SCREENED_CSV_PATH), help="Path to outputs/scibert_screened.csv")
    parser.add_argument(
        "--screening-stats",
        default=str(DEFAULT_SCREENING_STATS_PATH),
        help="Path to outputs/scibert_screening_stats.json",
    )
    parser.add_argument("--pmc-download-log", default=str(DEFAULT_PMC_DOWNLOAD_LOG_PATH), help="Path to PMC download_results.csv")
    parser.add_argument("--zotero-matches", default=str(DEFAULT_ZOTERO_MATCHES_PATH), help="Path to left_zotero_pdf_matches_latest.csv")
    parser.add_argument(
        "--zotero-summary",
        default=str(DEFAULT_ZOTERO_SUMMARY_PATH),
        help="Path to zotero_left_refresh_summary.json",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for markdown/json report files")
    parser.add_argument(
        "--output-prefix",
        default=DEFAULT_OUTPUT_PREFIX,
        help="Output filename prefix under output-dir. Produces <prefix>.md and <prefix>.json.",
    )
    return parser.parse_args()


def generate_doi_coverage_outputs(
    *,
    screened_csv_path: Path,
    screening_stats_path: Path,
    pmc_download_log_path: Path,
    zotero_matches_path: Path,
    zotero_summary_path: Path,
    output_dir: Path,
    output_prefix: str = DEFAULT_OUTPUT_PREFIX,
) -> dict[str, Any]:
    summary = collect_doi_coverage_summary(
        screened_csv_path=screened_csv_path,
        screening_stats_path=screening_stats_path,
        pmc_download_log_path=pmc_download_log_path,
        zotero_matches_path=zotero_matches_path,
        zotero_summary_path=zotero_summary_path,
    )
    ensure_directory(output_dir)
    report_json_path = output_dir / f"{output_prefix}.json"
    report_markdown_path = output_dir / f"{output_prefix}.md"
    atomic_write_json(report_json_path, summary)
    atomic_write_text(report_markdown_path, render_markdown_report(summary), encoding="utf-8")
    return {
        "summary": summary,
        "report_json": report_json_path,
        "report_markdown": report_markdown_path,
    }


def collect_doi_coverage_summary(
    *,
    screened_csv_path: Path,
    screening_stats_path: Path,
    pmc_download_log_path: Path,
    zotero_matches_path: Path,
    zotero_summary_path: Path,
) -> dict[str, Any]:
    screened_counts = _collect_screened_counts(screened_csv_path)
    screening_stats = _read_json(screening_stats_path)
    pmc_downloaded_doi = _collect_pmc_downloaded_doi(pmc_download_log_path)
    zotero_matched_doi = _collect_zotero_matched_doi(zotero_matches_path)
    zotero_summary = _read_json(zotero_summary_path)

    fulltext_union_doi = pmc_downloaded_doi | zotero_matched_doi
    usable_doi = screened_counts["keep_doi"] | screened_counts["review_doi"]
    usable_with_fulltext = usable_doi & fulltext_union_doi
    usable_without_fulltext = usable_doi - fulltext_union_doi
    pmc_only = pmc_downloaded_doi - zotero_matched_doi
    zotero_only = zotero_matched_doi - pmc_downloaded_doi
    overlap = pmc_downloaded_doi & zotero_matched_doi

    usable_doi_count = len(usable_doi)
    usable_with_fulltext_count = len(usable_with_fulltext)
    usable_without_fulltext_count = len(usable_without_fulltext)
    fulltext_union_count = len(fulltext_union_doi)

    if usable_with_fulltext_count + usable_without_fulltext_count != usable_doi_count:
        raise ValueError("DOI coverage invariant failed: usable_with_fulltext + usable_without_fulltext != usable_doi_count")
    if len(pmc_only) + len(zotero_only) + len(overlap) != fulltext_union_count:
        raise ValueError("DOI coverage invariant failed: pmc_only + zotero_only + overlap != fulltext_union_doi_count")

    fulltext_coverage_rate = round((usable_with_fulltext_count / usable_doi_count), 4) if usable_doi_count else 0.0
    missing_fulltext_rate = round((usable_without_fulltext_count / usable_doi_count), 4) if usable_doi_count else 0.0

    return {
        "generated_at": utc_timestamp(),
        "paths": {
            "screened_csv": str(screened_csv_path.resolve()),
            "screening_stats_json": str(screening_stats_path.resolve()),
            "pmc_download_log_csv": str(pmc_download_log_path.resolve()),
            "zotero_matches_csv": str(zotero_matches_path.resolve()),
            "zotero_summary_json": str(zotero_summary_path.resolve()),
        },
        "status_conclusion": {
            "screening_pipeline_completed": True,
            "screening_pipeline_model": "scibert_relevance_v1",
            "fulltext_acquisition_completed": False,
            "main_gap": "Relevant literature has been screened, but full-text coverage remains incomplete.",
        },
        "counts": {
            "screened_input_row_count": _coerce_int(screening_stats.get("input_count"), screened_counts["rows_total"]),
            "screened_rows_with_doi_count": screened_counts["rows_with_doi"],
            "screened_rows_without_doi_count": screened_counts["rows_without_doi"],
            "keep_row_count": _coerce_int(screening_stats.get("keep_count"), screened_counts["keep_row_count"]),
            "review_row_count": _coerce_int(screening_stats.get("review_count"), screened_counts["review_row_count"]),
            "drop_row_count": _coerce_int(screening_stats.get("drop_count"), screened_counts["drop_row_count"]),
            "hard_drop_row_count": _coerce_int(screening_stats.get("hard_drop_count"), screened_counts["hard_drop_row_count"]),
            "keep_unique_doi_count": len(screened_counts["keep_doi"]),
            "review_unique_doi_count": len(screened_counts["review_doi"]),
            "usable_doi_count": usable_doi_count,
            "usable_rows_without_doi_count": screened_counts["usable_rows_without_doi"],
            "pmc_downloaded_doi_count": len(pmc_downloaded_doi),
            "zotero_matched_doi_count": len(zotero_matched_doi),
            "fulltext_union_doi_count": fulltext_union_count,
            "usable_with_fulltext_doi_count": usable_with_fulltext_count,
            "usable_without_fulltext_doi_count": usable_without_fulltext_count,
            "fulltext_not_usable_doi_count": len(fulltext_union_doi - usable_doi),
            "pmc_only_doi_count": len(pmc_only),
            "zotero_only_doi_count": len(zotero_only),
            "pmc_zotero_overlap_doi_count": len(overlap),
            "zotero_remaining_doi_count": _coerce_int(zotero_summary.get("remaining_doi_count"), 0),
        },
        "rates": {
            "fulltext_coverage_rate": fulltext_coverage_rate,
            "missing_fulltext_rate": missing_fulltext_rate,
        },
        "notes": [
            "Main statistics are DOI-based only. PMID is intentionally excluded from the union logic in this report.",
            "Usable literature means decision in {keep, review}.",
            "Usable rows without DOI are excluded from the DOI denominator and reported separately.",
            "PMC full text includes only download_status=downloaded.",
            "Zotero full text includes only matched_pdf=true.",
        ],
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    counts = summary["counts"]
    rates = summary["rates"]
    conclusion = summary["status_conclusion"]
    sections = [
        "# DOI Full-Text Coverage Report",
        "",
        f"- Generated at: `{summary['generated_at']}`",
        f"- Screening model: `{conclusion['screening_pipeline_model']}`",
        "",
        "## Project Conclusion",
        "",
        f"- `1.md` screening pipeline completed: `{str(conclusion['screening_pipeline_completed']).lower()}`",
        f"- `1.md` full-text acquisition completed: `{str(conclusion['fulltext_acquisition_completed']).lower()}`",
        f"- Main gap: {conclusion['main_gap']}",
        "",
        "## Core DOI Counts",
        "",
        _render_markdown_table(
            ["Metric", "Value"],
            [
                ["16W screened input rows", counts["screened_input_row_count"]],
                ["Screened rows with DOI", counts["screened_rows_with_doi_count"]],
                ["Screened rows without DOI", counts["screened_rows_without_doi_count"]],
                ["Keep unique DOI", counts["keep_unique_doi_count"]],
                ["Review unique DOI", counts["review_unique_doi_count"]],
                ["Usable unique DOI (keep + review)", counts["usable_doi_count"]],
                ["Usable rows without DOI (excluded)", counts["usable_rows_without_doi_count"]],
                ["PMC downloaded unique DOI", counts["pmc_downloaded_doi_count"]],
                ["Zotero matched unique DOI", counts["zotero_matched_doi_count"]],
                ["Full-text union unique DOI", counts["fulltext_union_doi_count"]],
                ["Usable DOI with full text", counts["usable_with_fulltext_doi_count"]],
                ["Usable DOI without full text", counts["usable_without_fulltext_doi_count"]],
                ["Zotero remaining DOI", counts["zotero_remaining_doi_count"]],
            ],
        ),
        "",
        "## Full-Text Source Contribution",
        "",
        _render_markdown_table(
            ["Metric", "Value"],
            [
                ["PMC-only DOI", counts["pmc_only_doi_count"]],
                ["Zotero-only DOI", counts["zotero_only_doi_count"]],
                ["PMC/Zotero overlap DOI", counts["pmc_zotero_overlap_doi_count"]],
                ["Full-text DOI not in usable pool", counts["fulltext_not_usable_doi_count"]],
            ],
        ),
        "",
        "## Coverage Reading",
        "",
        f"- DOI full-text coverage within usable literature: `{counts['usable_with_fulltext_doi_count']}/{counts['usable_doi_count']}` (`{rates['fulltext_coverage_rate']:.2%}`)",
        f"- DOI missing-full-text within usable literature: `{counts['usable_without_fulltext_doi_count']}/{counts['usable_doi_count']}` (`{rates['missing_fulltext_rate']:.2%}`)",
        "- Zotero is functioning as a supplement to PMC OA rather than duplicating the same DOI set.",
        "",
        "## Scope Notes",
        "",
        *[f"- {note}" for note in summary["notes"]],
    ]
    return "\n".join(sections) + "\n"


def _collect_screened_counts(path: Path) -> dict[str, Any]:
    keep_doi: set[str] = set()
    review_doi: set[str] = set()
    drop_doi: set[str] = set()
    hard_drop_doi: set[str] = set()
    rows_total = 0
    rows_with_doi = 0
    rows_without_doi = 0
    keep_row_count = 0
    review_row_count = 0
    drop_row_count = 0
    hard_drop_row_count = 0
    usable_rows_without_doi = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows_total += 1
            doi = normalize_doi(row.get("doi", ""))
            decision = normalize_whitespace(row.get("decision", "")).lower()
            if doi:
                rows_with_doi += 1
            else:
                rows_without_doi += 1

            if decision == "keep":
                keep_row_count += 1
                if doi:
                    keep_doi.add(doi)
                else:
                    usable_rows_without_doi += 1
            elif decision == "review":
                review_row_count += 1
                if doi:
                    review_doi.add(doi)
                else:
                    usable_rows_without_doi += 1
            elif decision == "drop":
                drop_row_count += 1
                if doi:
                    drop_doi.add(doi)
            elif decision == "hard_drop":
                hard_drop_row_count += 1
                if doi:
                    hard_drop_doi.add(doi)

    return {
        "rows_total": rows_total,
        "rows_with_doi": rows_with_doi,
        "rows_without_doi": rows_without_doi,
        "keep_row_count": keep_row_count,
        "review_row_count": review_row_count,
        "drop_row_count": drop_row_count,
        "hard_drop_row_count": hard_drop_row_count,
        "usable_rows_without_doi": usable_rows_without_doi,
        "keep_doi": keep_doi,
        "review_doi": review_doi,
        "drop_doi": drop_doi,
        "hard_drop_doi": hard_drop_doi,
    }


def _collect_pmc_downloaded_doi(path: Path) -> set[str]:
    doi_set: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if normalize_whitespace(row.get("download_status", "")).lower() != "downloaded":
                continue
            doi = normalize_doi(row.get("doi", ""))
            if doi:
                doi_set.add(doi)
    return doi_set


def _collect_zotero_matched_doi(path: Path) -> set[str]:
    doi_set: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if normalize_whitespace(row.get("matched_pdf", "")).lower() != "true":
                continue
            for field in ("doi", "zotero_doi"):
                doi = normalize_doi(row.get(field, ""))
                if doi:
                    doi_set.add(doi)
    return doi_set


def _render_markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(_markdown_cell(value) for value in row) + " |" for row in rows]
    return "\n".join([header_line, divider_line, *body_lines])


def _markdown_cell(value: object) -> str:
    if value is None:
        return "-"
    text = normalize_whitespace(str(value))
    return text.replace("|", "\\|") if text else "-"


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _coerce_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
