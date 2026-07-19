from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
if str(DOWNLOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(DOWNLOAD_ROOT))

from discovery.scibert_screened_cleanup import (
    apply_cleanup,
    build_cleaned_stats,
    load_primary_metadata,
    read_screened_csv,
    write_json,
    write_jsonl,
    write_screened_csv,
    write_summary_markdown,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run second-pass rule cleanup on scibert_screened.csv.")
    parser.add_argument("--screened-csv", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screened.csv"))
    parser.add_argument("--primary-jsonl", default=str(DOWNLOAD_ROOT / "discovery_output" / "scibert_primary.jsonl"))
    parser.add_argument("--screening-stats", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screening_stats.json"))
    parser.add_argument("--output-csv", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screened.cleaned.csv"))
    parser.add_argument("--output-stats", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screening_stats.cleaned.json"))
    parser.add_argument("--audit-jsonl", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screened.cleanup_audit.jsonl"))
    parser.add_argument("--summary-json", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screened.cleanup_summary.json"))
    parser.add_argument("--summary-md", default=str(DOWNLOAD_ROOT / "outputs" / "scibert_screened.cleanup_summary.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    screened_csv_path = Path(args.screened_csv)
    primary_jsonl_path = Path(args.primary_jsonl)
    screening_stats_path = Path(args.screening_stats)
    output_csv_path = Path(args.output_csv)
    output_stats_path = Path(args.output_stats)
    audit_jsonl_path = Path(args.audit_jsonl)
    summary_json_path = Path(args.summary_json)
    summary_md_path = Path(args.summary_md)

    screened_rows = read_screened_csv(screened_csv_path)
    primary_index = load_primary_metadata(primary_jsonl_path)
    cleaned_rows, audit_rows, summary = apply_cleanup(screened_rows, primary_index)
    original_stats = json.loads(screening_stats_path.read_text(encoding="utf-8"))
    cleaned_stats = build_cleaned_stats(original_stats, cleaned_rows, audit_rows)

    write_screened_csv(output_csv_path, cleaned_rows)
    write_json(output_stats_path, cleaned_stats)
    write_jsonl(audit_jsonl_path, audit_rows)
    write_json(summary_json_path, summary)
    write_summary_markdown(summary_md_path, summary)

    print(
        json.dumps(
            {
                "screened_csv": str(screened_csv_path),
                "output_csv": str(output_csv_path),
                "output_stats": str(output_stats_path),
                "audit_jsonl": str(audit_jsonl_path),
                "summary_json": str(summary_json_path),
                "summary_md": str(summary_md_path),
                "demoted_row_count": summary["demoted_row_count"],
                "cleanup_reason_counts": summary["cleanup_reason_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
