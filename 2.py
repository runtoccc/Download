from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
import uuid
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
SUCCESS_DOWNLOAD_STATUSES = {"downloaded", "already_exists"}
PRIORITY_ORDER = ["p1_xr_q1_q2", "p2_if_ge_threshold", "p3_safe_remaining", "pending_other"]
XR_TOP2_ZONES = {"1区", "2区"}

DERIVED_FIELDS = [
    "journal_norm",
    "pmc_matched_xml",
    "pmc_matched_pdf",
    "has_fulltext_target",
    "downloaded_xml",
    "downloaded_pdf",
    "local_xml_present",
    "local_pdf_present",
    "has_local_fulltext",
    "resolved_xml_paths",
    "resolved_pdf_paths",
    "needs_fulltext_retry",
    "retry_reason",
    "needs_metadata_enrichment",
    "ingest_tier",
    "coverage_bucket",
    "xr_zone",
    "under_review",
    "metric_source",
    "metric_year",
]

ENRICHED_FIELDS = [
    "abstract",
    "issn_print",
    "issn_electronic",
    "publisher",
    "oa_status_external",
    "license_external",
    "best_oa_url",
    "citation_count",
    "impact_factor",
    "journal_quartile",
    "topic_score",
    "priority_score",
    "priority_level",
]


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    tmp.replace(path)


def ensure_rows(rows: list[dict[str, str]], fieldnames: list[str]) -> list[dict[str, str]]:
    return [{key: str(row.get(key, "") or "") for key in fieldnames} for row in rows]


def as_bool_text(value: bool) -> str:
    return "true" if value else "false"


def boolish(value: str) -> bool:
    return str(value or "").strip().lower() == "true"


def unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        clean = str(value or "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
    return out


def split_paths(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def normalize_journal(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.strip().lower().replace("&", " and ")
    text = re.sub(r"[^0-9a-z]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def to_project_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def build_name_index(root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    if not root.exists():
        return index
    for path in root.iterdir():
        if path.is_file():
            index[path.name].append(path)
    return index


def maybe_existing_path(raw_value: str) -> list[Path]:
    raw = str(raw_value or "").strip()
    if not raw:
        return []
    candidate = Path(raw)
    if candidate.exists():
        return [candidate.resolve()]
    return []


def resolve_from_index(raw_value: str, name_index: dict[str, list[Path]]) -> list[Path]:
    resolved = maybe_existing_path(raw_value)
    if resolved:
        return resolved
    name = Path(str(raw_value or "").strip()).name
    if not name:
        return []
    return [path.resolve() for path in name_index.get(name, [])]


def success_xml_target(target: dict[str, str]) -> bool:
    return (
        target.get("format") == "xml_tgz"
        and target.get("download_status") in SUCCESS_DOWNLOAD_STATUSES
        and bool(target.get("file_path") or target.get("extracted_files"))
    )


def success_pdf_target(target: dict[str, str]) -> bool:
    return (
        target.get("format") == "pdf"
        and target.get("download_status") in SUCCESS_DOWNLOAD_STATUSES
        and bool(target.get("file_path"))
    )


def resolve_xml_paths(targets: list[dict[str, str]], xml_index: dict[str, list[Path]]) -> list[str]:
    resolved: list[str] = []
    for target in targets:
        if target.get("format") != "xml_tgz":
            continue
        for raw_path in split_paths(target.get("extracted_files", "")):
            for path in resolve_from_index(raw_path, xml_index):
                resolved.append(to_project_path(path))
    return unique_keep_order(resolved)


def resolve_pdf_paths(targets: list[dict[str, str]], pdf_index: dict[str, list[Path]]) -> list[str]:
    resolved: list[str] = []
    for target in targets:
        if target.get("format") != "pdf":
            continue
        for path in resolve_from_index(target.get("file_path", ""), pdf_index):
            resolved.append(to_project_path(path))
    return unique_keep_order(resolved)


def target_groups(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        record_id = row.get("record_id", "")
        if record_id:
            grouped[record_id].append(row)
    return grouped


def fallback_index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        record_id = row.get("record_id", "")
        if record_id and record_id not in indexed:
            indexed[record_id] = row
    return indexed


def metrics_index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        norm = normalize_journal(row.get("journal_norm") or row.get("journal"))
        if norm and norm not in indexed:
            indexed[norm] = {key: str(value or "") for key, value in row.items()}
    return indexed


def determine_retry_reason(
    has_local_fulltext: bool,
    has_fulltext_target: bool,
    has_download_failure: bool,
    uncovered_status: str,
) -> tuple[str, str]:
    if has_local_fulltext:
        return "false", "none"
    if has_download_failure:
        return "true", "download_failed"
    if uncovered_status == "no_pmcid":
        return "true", "no_pmcid"
    if uncovered_status == "not_in_pmc_oa":
        return "true", "not_in_pmc_oa"
    if has_fulltext_target:
        return "true", "target_exists_not_local"
    return "false", "none"


def coverage_bucket(
    has_local_fulltext: bool,
    downloaded_xml: bool,
    downloaded_pdf: bool,
    has_fulltext_target: bool,
) -> str:
    if has_local_fulltext:
        return "local_fulltext"
    if downloaded_xml or downloaded_pdf:
        return "download_record_only"
    if has_fulltext_target:
        return "target_only"
    return "uncovered"


def ingest_tier(row: dict[str, str], has_local_fulltext: bool) -> str:
    if has_local_fulltext:
        return "fulltext"
    if row.get("abstract", "").strip():
        return "abstract_only"
    return "metadata_only"


def parse_float(value: str) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def matched_metrics(row: dict[str, str]) -> bool:
    return any(
        row.get(field, "").strip()
        for field in ("impact_factor", "journal_quartile", "xr_zone", "under_review", "metric_source")
    )


def priority_level(row: dict[str, str], if_threshold: float) -> str:
    if boolish(row.get("has_local_fulltext", "")):
        return "covered"
    xr_zone = row.get("xr_zone", "").strip()
    if xr_zone in XR_TOP2_ZONES:
        return "p1_xr_q1_q2"
    impact = parse_float(row.get("impact_factor", ""))
    if impact is not None and impact >= if_threshold:
        return "p2_if_ge_threshold"
    if row.get("under_review", "").strip() == "false" and matched_metrics(row):
        return "p3_safe_remaining"
    return "pending_other"


def priority_sort_key(row: dict[str, str]) -> tuple[int, float, int, str]:
    level = row.get("priority_level", "")
    try:
        order = PRIORITY_ORDER.index(level)
    except ValueError:
        order = len(PRIORITY_ORDER)
    impact = parse_float(row.get("impact_factor", "")) or -1.0
    year_text = str(row.get("year", "")).strip()
    year = int(year_text) if year_text.isdigit() else -1
    return (order, -impact, -year, row.get("journal", ""))


def left_bucket(row: dict[str, str], if_threshold: float) -> str:
    if boolish(row.get("has_local_fulltext", "")):
        return ""
    xr_top2 = row.get("xr_zone", "").strip() in XR_TOP2_ZONES
    impact = parse_float(row.get("impact_factor", ""))
    if_ge_threshold = impact is not None and impact >= if_threshold
    if xr_top2 and if_ge_threshold:
        return "xr_top2_and_if_ge_threshold"
    if xr_top2:
        return "xr_top2_only"
    if if_ge_threshold:
        return "if_ge_threshold_only"
    return ""


def left_sort_key(row: dict[str, str]) -> tuple[int, float, int, str]:
    bucket = row.get("left_bucket", "")
    bucket_order = {
        "xr_top2_and_if_ge_threshold": 0,
        "xr_top2_only": 1,
        "if_ge_threshold_only": 2,
    }
    impact = parse_float(row.get("impact_factor", "")) or -1.0
    year_text = str(row.get("year", "")).strip()
    year = int(year_text) if year_text.isdigit() else -1
    return (bucket_order.get(bucket, 99), -impact, -year, row.get("journal", ""))


def build_all_manifest(args: argparse.Namespace) -> Path:
    manifest_rows = read_csv(args.manifest_path)
    if not manifest_rows:
        raise SystemExit(f"Manifest not found or empty: {args.manifest_path}")
    metrics_rows = read_csv(args.journal_metrics_path)
    if not metrics_rows:
        raise SystemExit(f"Journal metrics not found or empty: {args.journal_metrics_path}")

    manifest_fields = list(manifest_rows[0].keys())
    manifest_rows = ensure_rows(manifest_rows, manifest_fields)
    seen_ids: set[str] = set()
    duplicate_ids: set[str] = set()
    for row in manifest_rows:
        record_id = row.get("record_id", "")
        if not record_id:
            continue
        if record_id in seen_ids:
            duplicate_ids.add(record_id)
        else:
            seen_ids.add(record_id)
    if duplicate_ids:
        sample = ", ".join(sorted(list(duplicate_ids))[:10])
        raise SystemExit(f"Duplicate record_id values found in manifest: {sample}")

    target_rows_raw = read_csv(args.targets_path)
    target_fields = list(target_rows_raw[0].keys()) if target_rows_raw else []
    target_rows = ensure_rows(target_rows_raw, target_fields) if target_fields else []
    targets_by_record = target_groups(target_rows)

    fallback_rows_raw = read_csv(args.fallback_path)
    fallback_fields = list(fallback_rows_raw[0].keys()) if fallback_rows_raw else []
    fallback_rows = ensure_rows(fallback_rows_raw, fallback_fields) if fallback_fields else []
    fallback_by_record = fallback_index(fallback_rows)

    metrics_by_norm = metrics_index(metrics_rows)
    xml_index = build_name_index(args.xml_dir_path)
    pdf_index = build_name_index(args.pdf_dir_path)

    all_fields = manifest_fields + [field for field in DERIVED_FIELDS + ENRICHED_FIELDS if field not in manifest_fields]
    output_rows: list[dict[str, str]] = []

    for manifest_row in manifest_rows:
        row = dict(manifest_row)
        record_id = row.get("record_id", "")
        targets = targets_by_record.get(record_id, [])
        fallback_row = fallback_by_record.get(record_id, {})

        matched_xml = bool(row.get("pmc_oa_package_path")) or any(target.get("format") == "xml_tgz" for target in targets)
        matched_pdf = bool(row.get("pmc_pdf_path")) or any(target.get("format") == "pdf" for target in targets)
        has_target = matched_xml or matched_pdf

        downloaded_xml = any(success_xml_target(target) for target in targets)
        downloaded_pdf = any(success_pdf_target(target) for target in targets)

        resolved_xml = resolve_xml_paths(targets, xml_index)
        resolved_pdf = resolve_pdf_paths(targets, pdf_index)
        local_xml = bool(resolved_xml)
        local_pdf = bool(resolved_pdf)
        has_local = local_xml or local_pdf

        uncovered_status = fallback_row.get("pmc_oa_status", "") or row.get("pmc_oa_status", "")
        has_download_failure = any(target.get("download_status") == "download_failed" for target in targets)
        needs_retry, retry_reason = determine_retry_reason(has_local, has_target, has_download_failure, uncovered_status)

        journal_norm = normalize_journal(row.get("journal", ""))
        metrics = metrics_by_norm.get(journal_norm, {})

        row["journal_norm"] = journal_norm
        row["pmc_matched_xml"] = as_bool_text(matched_xml)
        row["pmc_matched_pdf"] = as_bool_text(matched_pdf)
        row["has_fulltext_target"] = as_bool_text(has_target)
        row["downloaded_xml"] = as_bool_text(downloaded_xml)
        row["downloaded_pdf"] = as_bool_text(downloaded_pdf)
        row["local_xml_present"] = as_bool_text(local_xml)
        row["local_pdf_present"] = as_bool_text(local_pdf)
        row["has_local_fulltext"] = as_bool_text(has_local)
        row["resolved_xml_paths"] = ";".join(resolved_xml)
        row["resolved_pdf_paths"] = ";".join(resolved_pdf)
        row["needs_fulltext_retry"] = needs_retry
        row["retry_reason"] = retry_reason
        row["needs_metadata_enrichment"] = as_bool_text(not has_local)
        row["ingest_tier"] = ingest_tier(row, has_local)
        row["coverage_bucket"] = coverage_bucket(has_local, downloaded_xml, downloaded_pdf, has_target)
        row["impact_factor"] = metrics.get("impact_factor", "")
        row["journal_quartile"] = metrics.get("if_quartile", "")
        row["xr_zone"] = metrics.get("xr_zone", "")
        row["under_review"] = metrics.get("under_review", "")
        row["metric_source"] = metrics.get("metric_source", "")
        row["metric_year"] = metrics.get("metric_year", "")

        for field in ENRICHED_FIELDS:
            row.setdefault(field, "")
        row["priority_level"] = priority_level(row, args.if_threshold)
        row["updated_at"] = iso_now()
        output_rows.append(row)

    write_csv(args.output_path, output_rows, all_fields)

    print(f"ALL_manifest: {args.output_path}")
    print(f"rows: {len(output_rows)}")
    return args.output_path


def top_counts(rows: list[dict[str, str]], field: str, limit: int) -> list[dict[str, Any]]:
    counter = Counter()
    for row in rows:
        value = str(row.get(field, "") or "").strip()
        if value:
            counter[value] += 1
    return [{"value": key, "count": value} for key, value in counter.most_common(limit)]


def summarize_all_manifest(rows: list[dict[str, str]], if_threshold: float, top_n: int) -> dict[str, Any]:
    total = len(rows)
    local_fulltext_rows = [row for row in rows if boolish(row.get("has_local_fulltext", ""))]
    missing_fulltext_rows = [row for row in rows if not boolish(row.get("has_local_fulltext", ""))]
    target_but_not_local_rows = [
        row for row in rows
        if boolish(row.get("has_fulltext_target", "")) and not boolish(row.get("has_local_fulltext", ""))
    ]
    uncovered_rows = [row for row in rows if row.get("coverage_bucket") == "uncovered"]

    priority_groups = {
        level: [row for row in rows if row.get("priority_level") == level]
        for level in PRIORITY_ORDER + ["covered"]
    }

    matched_if_rows = [row for row in rows if row.get("impact_factor", "").strip()]
    matched_xr_rows = [row for row in rows if row.get("xr_zone", "").strip()]
    matched_review_rows = [row for row in rows if row.get("under_review", "").strip()]
    unmatched_journal_rows = [
        row for row in rows
        if row.get("journal", "").strip() and not row.get("metric_source", "").strip()
    ]

    summary: dict[str, Any] = {
        "generated_at": iso_now(),
        "if_threshold": if_threshold,
        "overview": {
            "total_records": total,
            "local_fulltext_records": len(local_fulltext_rows),
            "missing_local_fulltext_records": len(missing_fulltext_rows),
            "local_fulltext_coverage": round(len(local_fulltext_rows) / total, 6) if total else 0,
            "target_but_not_local_records": len(target_but_not_local_rows),
            "uncovered_records": len(uncovered_rows),
        },
        "priority_overview": {},
        "priority_details": {},
        "match_quality": {
            "impact_factor_matched_records": len(matched_if_rows),
            "xr_zone_matched_records": len(matched_xr_rows),
            "under_review_matched_records": len(matched_review_rows),
            "impact_factor_missing_records": total - len(matched_if_rows),
            "xr_zone_missing_records": total - len(matched_xr_rows),
            "under_review_missing_records": total - len(matched_review_rows),
            "impact_factor_match_rate": round(len(matched_if_rows) / total, 6) if total else 0,
            "xr_zone_match_rate": round(len(matched_xr_rows) / total, 6) if total else 0,
            "under_review_match_rate": round(len(matched_review_rows) / total, 6) if total else 0,
            "unmatched_manifest_journals": len({row.get("journal", "").strip() for row in unmatched_journal_rows if row.get("journal", "").strip()}),
        },
        "issues": {
            "retry_reason": dict(Counter(row.get("retry_reason", "") for row in rows if row.get("retry_reason", "").strip())),
            "coverage_bucket": dict(Counter(row.get("coverage_bucket", "") for row in rows if row.get("coverage_bucket", "").strip())),
        },
    }

    for level in PRIORITY_ORDER:
        group = priority_groups[level]
        summary["priority_overview"][level] = {
            "records": len(group),
            "ratio_of_missing_local_fulltext": round(len(group) / len(missing_fulltext_rows), 6) if missing_fulltext_rows else 0,
        }
        summary["priority_details"][level] = {
            "records": len(group),
            "journals": len({row.get("journal", "").strip() for row in group if row.get("journal", "").strip()}),
            "top_journals": top_counts(group, "journal", top_n),
            "top_years": top_counts(group, "year", top_n),
        }

    high_if_rows = [
        row for row in missing_fulltext_rows
        if (parse_float(row.get("impact_factor", "")) or -1.0) >= if_threshold
    ]
    xr_top2_rows = [row for row in missing_fulltext_rows if row.get("xr_zone", "").strip() in XR_TOP2_ZONES]
    xr_top2_and_high_if_rows = [
        row
        for row in xr_top2_rows
        if (parse_float(row.get("impact_factor", "")) or -1.0) >= if_threshold
    ]
    left_rows = []
    for row in missing_fulltext_rows:
        bucket = left_bucket(row, if_threshold)
        if not bucket:
            continue
        left_row = dict(row)
        left_row["left_bucket"] = bucket
        left_rows.append(left_row)
    summary["high_if_gap"] = {
        "records": len(high_if_rows),
        "ratio_of_missing_local_fulltext": round(len(high_if_rows) / len(missing_fulltext_rows), 6) if missing_fulltext_rows else 0,
        "top_journals": top_counts(high_if_rows, "journal", top_n),
        "top_years": top_counts(high_if_rows, "year", top_n),
    }
    summary["left_focus"] = {
        "remaining_records": len(missing_fulltext_rows),
        "xr_top2_records": len(xr_top2_rows),
        "if_ge_threshold_records": len(high_if_rows),
        "xr_top2_and_if_ge_threshold_records": len(xr_top2_and_high_if_rows),
        "left_candidates_records": len(left_rows),
        "left_candidates_top_journals": top_counts(left_rows, "journal", top_n),
        "left_candidates_top_years": top_counts(left_rows, "year", top_n),
    }
    return summary


def print_report(summary: dict[str, Any]) -> None:
    print("== Coverage Overview ==")
    print(f"Total records: {summary['overview']['total_records']}")
    print(f"Local fulltext: {summary['overview']['local_fulltext_records']}")
    print(f"Missing local fulltext: {summary['overview']['missing_local_fulltext_records']}")
    print(f"Local fulltext coverage: {summary['overview']['local_fulltext_coverage']:.2%}")
    print(f"Target but not local: {summary['overview']['target_but_not_local_records']}")
    print(f"Uncovered: {summary['overview']['uncovered_records']}")
    print()
    print("== Priority Overview ==")
    for level in PRIORITY_ORDER:
        item = summary["priority_overview"][level]
        print(f"{level}: {item['records']} ({item['ratio_of_missing_local_fulltext']:.2%} of missing local fulltext)")
    print()
    print("== Left Focus ==")
    left_focus = summary["left_focus"]
    print(f"Remaining without local fulltext: {left_focus['remaining_records']}")
    print(f"XR top2 remaining: {left_focus['xr_top2_records']}")
    print(f"IF >= {summary['if_threshold']:.2f} remaining: {left_focus['if_ge_threshold_records']}")
    print(f"XR top2 and IF >= {summary['if_threshold']:.2f}: {left_focus['xr_top2_and_if_ge_threshold_records']}")
    print(f"left.csv candidates: {left_focus['left_candidates_records']}")
    print()
    print("== Match Quality ==")
    quality = summary["match_quality"]
    print(f"Impact factor matched: {quality['impact_factor_matched_records']} ({quality['impact_factor_match_rate']:.2%})")
    print(f"XR zone matched: {quality['xr_zone_matched_records']} ({quality['xr_zone_match_rate']:.2%})")
    print(f"Under review matched: {quality['under_review_matched_records']} ({quality['under_review_match_rate']:.2%})")
    print(f"Unmatched manifest journals: {quality['unmatched_manifest_journals']}")


def summary_csv_rows(summary: dict[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    def add(section: str, metric: str, value: Any) -> None:
        rows.append({"section": section, "metric": metric, "value": str(value)})

    for metric, value in summary["overview"].items():
        add("overview", metric, value)
    for metric, value in summary["left_focus"].items():
        if isinstance(value, list):
            for item in value:
                add(f"left_focus.{metric}", item["value"], item["count"])
        else:
            add("left_focus", metric, value)
    for level, item in summary["priority_overview"].items():
        add("priority_overview", f"{level}.records", item["records"])
        add("priority_overview", f"{level}.ratio_of_missing_local_fulltext", item["ratio_of_missing_local_fulltext"])
    for level, detail in summary["priority_details"].items():
        add(f"{level}", "journals", detail["journals"])
        for item in detail["top_journals"]:
            add(f"{level}.top_journals", item["value"], item["count"])
        for item in detail["top_years"]:
            add(f"{level}.top_years", item["value"], item["count"])
    for metric, value in summary["match_quality"].items():
        add("match_quality", metric, value)
    for section_name, distribution in summary["issues"].items():
        for key, value in distribution.items():
            add(f"issues.{section_name}", key, value)
    for metric, value in summary["high_if_gap"].items():
        if isinstance(value, list):
            for item in value:
                add(f"high_if_gap.{metric}", item["value"], item["count"])
        else:
            add("high_if_gap", metric, value)
    return rows


def write_report_files(
    summary: dict[str, Any],
    priority_candidates: list[dict[str, str]],
    left_candidates: list[dict[str, str]],
    unmatched_rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Path]:
    stamp = now_stamp()
    args.report_dir_path.mkdir(parents=True, exist_ok=True)

    json_path = args.report_dir_path / f"{args.report_prefix}_{stamp}.json"
    csv_path = args.report_dir_path / f"{args.report_prefix}_{stamp}.csv"
    priority_path = args.report_dir_path / f"priority_candidates_{stamp}.csv"
    left_report_path = args.report_dir_path / f"left_candidates_{stamp}.csv"
    unmatched_path = args.report_dir_path / f"unmatched_manifest_journals_{stamp}.csv"

    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, summary_csv_rows(summary), ["section", "metric", "value"])
    write_csv(
        priority_path,
        priority_candidates,
        [
            "record_id",
            "pmid",
            "pmcid",
            "doi",
            "title",
            "year",
            "journal",
            "has_local_fulltext",
            "impact_factor",
            "journal_quartile",
            "xr_zone",
            "under_review",
            "priority_level",
            "retry_reason",
        ],
    )
    write_csv(
        args.left_output_path,
        left_candidates,
        [
            "record_id",
            "pmid",
            "pmcid",
            "doi",
            "title",
            "year",
            "journal",
            "impact_factor",
            "journal_quartile",
            "xr_zone",
            "under_review",
            "priority_level",
            "retry_reason",
            "left_bucket",
        ],
    )
    write_csv(
        left_report_path,
        left_candidates,
        [
            "record_id",
            "pmid",
            "pmcid",
            "doi",
            "title",
            "year",
            "journal",
            "impact_factor",
            "journal_quartile",
            "xr_zone",
            "under_review",
            "priority_level",
            "retry_reason",
            "left_bucket",
        ],
    )
    write_csv(unmatched_path, unmatched_rows, ["journal", "count"])
    return {
        "json": json_path,
        "csv": csv_path,
        "priority": priority_path,
        "left": args.left_output_path,
        "left_report": left_report_path,
        "unmatched": unmatched_path,
    }


def build_report(args: argparse.Namespace) -> dict[str, Path]:
    rows_raw = read_csv(args.output_path)
    if not rows_raw:
        raise SystemExit(f"ALL_manifest not found or empty: {args.output_path}")
    fieldnames = list(rows_raw[0].keys())
    rows = ensure_rows(rows_raw, fieldnames)
    summary = summarize_all_manifest(rows, args.if_threshold, args.top_n)
    print_report(summary)

    priority_candidates = [row for row in rows if row.get("priority_level") in PRIORITY_ORDER]
    priority_candidates.sort(key=priority_sort_key)
    left_candidates = []
    for row in rows:
        bucket = left_bucket(row, args.if_threshold)
        if not bucket:
            continue
        left_row = dict(row)
        left_row["left_bucket"] = bucket
        left_candidates.append(left_row)
    left_candidates.sort(key=left_sort_key)

    unmatched_counter = Counter(
        row.get("journal", "").strip()
        for row in rows
        if row.get("journal", "").strip() and not row.get("metric_source", "").strip()
    )
    unmatched_rows = [
        {"journal": journal, "count": str(count)}
        for journal, count in unmatched_counter.most_common(args.top_n)
    ]

    paths = write_report_files(summary, priority_candidates, left_candidates, unmatched_rows, args)
    print(f"report_json: {paths['json']}")
    print(f"report_csv: {paths['csv']}")
    print(f"priority_candidates: {paths['priority']}")
    print(f"left_csv: {paths['left']}")
    print(f"left_report_csv: {paths['left_report']}")
    print(f"unmatched_manifest_journals: {paths['unmatched']}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only ALL_manifest builder and reporter.")
    parser.add_argument("--stage", choices=["build-all-manifest", "report"], default="build-all-manifest")
    parser.add_argument("--manifest", default="data/pmc_manifest.csv")
    parser.add_argument("--targets", default="data/pmc_targets.csv")
    parser.add_argument("--fallback", default="data/exports/fallback_uncovered.csv")
    parser.add_argument("--journal-metrics", default="data/journal_metrics.csv")
    parser.add_argument("--output", default="data/ALL_manifest.csv")
    parser.add_argument("--left-output", default="data/left.csv")
    parser.add_argument("--xml-dir", default="data/raw/pmc/xml")
    parser.add_argument("--pdf-dir", default="data/raw/pmc/pdf")
    parser.add_argument("--if-threshold", type=float, default=5.0)
    parser.add_argument("--report-dir", default="outputs/reports")
    parser.add_argument("--report-prefix", default="all_manifest_summary")
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    args.manifest_path = Path(args.manifest)
    args.targets_path = Path(args.targets)
    args.fallback_path = Path(args.fallback)
    args.journal_metrics_path = Path(args.journal_metrics)
    args.output_path = Path(args.output)
    args.left_output_path = Path(args.left_output)
    args.xml_dir_path = Path(args.xml_dir)
    args.pdf_dir_path = Path(args.pdf_dir)
    args.report_dir_path = Path(args.report_dir)

    for attr in (
        "manifest_path",
        "targets_path",
        "fallback_path",
        "journal_metrics_path",
        "output_path",
        "left_output_path",
        "xml_dir_path",
        "pdf_dir_path",
        "report_dir_path",
    ):
        path = getattr(args, attr)
        if not path.is_absolute():
            setattr(args, attr, ROOT / path)
    return args


def main() -> None:
    args = parse_args()
    if args.stage == "build-all-manifest":
        build_all_manifest(args)
        return
    if args.stage == "report":
        build_report(args)
        return
    raise SystemExit(f"Unsupported stage: {args.stage}")


if __name__ == "__main__":
    main()
