from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_final_manifest import (
    DEFAULT_DOWNLOAD_STATUS_JSON,
    DEFAULT_DOWNLOAD_STATUS_MD,
    DEFAULT_DOI_CSV,
    DEFAULT_DOI_DIR,
    DEFAULT_EXTERNAL_OA_PDF_DIR,
    DEFAULT_FINAL_MANIFEST,
    DEFAULT_MISSING_DOWNLOADS_CSV,
    DEFAULT_PMC_PDF_DIR,
    DEFAULT_PMC_XML_DIR,
    DEFAULT_SCANSCI_STATE_CSV,
    DEFAULT_SKILLS_DIR,
    DOWNLOAD_STATUS_FIELDS,
    build_download_status_markdown,
    build_download_status_payload,
    collect_unique_dois,
    normalize_doi,
    read_csv,
    write_single_column_csv,
    write_csv,
    write_json,
    write_text,
)

DEFAULT_DOI_LEFT_CSV = DEFAULT_DOI_DIR / "doi_left.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan local data/raw files and report how many final_manifest papers are downloaded."
    )
    parser.add_argument("--final-manifest", default=str(DEFAULT_FINAL_MANIFEST))
    parser.add_argument("--doi-csv", default=str(DEFAULT_DOI_CSV))
    parser.add_argument("--doi-left-csv", default=str(DEFAULT_DOI_LEFT_CSV))
    parser.add_argument("--raw-external-oa-pdf-dir", default=str(DEFAULT_EXTERNAL_OA_PDF_DIR))
    parser.add_argument("--raw-pmc-pdf-dir", default=str(DEFAULT_PMC_PDF_DIR))
    parser.add_argument("--raw-pmc-xml-dir", default=str(DEFAULT_PMC_XML_DIR))
    parser.add_argument("--raw-skills-dir", default=str(DEFAULT_SKILLS_DIR))
    parser.add_argument("--scansci-state-csv", default=str(DEFAULT_SCANSCI_STATE_CSV))
    parser.add_argument("--download-status-md", default=str(DEFAULT_DOWNLOAD_STATUS_MD))
    parser.add_argument("--download-status-json", default=str(DEFAULT_DOWNLOAD_STATUS_JSON))
    parser.add_argument("--missing-downloads-csv", default=str(DEFAULT_MISSING_DOWNLOADS_CSV))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    final_manifest_path = Path(args.final_manifest)
    doi_csv_path = Path(args.doi_csv)
    doi_left_csv_path = Path(args.doi_left_csv)
    external_oa_pdf_dir = Path(args.raw_external_oa_pdf_dir)
    pmc_pdf_dir = Path(args.raw_pmc_pdf_dir)
    pmc_xml_dir = Path(args.raw_pmc_xml_dir)
    skills_dir = Path(args.raw_skills_dir)
    scansci_state_csv_path = Path(args.scansci_state_csv)
    download_status_md_path = Path(args.download_status_md)
    download_status_json_path = Path(args.download_status_json)
    missing_downloads_csv_path = Path(args.missing_downloads_csv)

    final_rows = read_csv(final_manifest_path)
    doi_rows = read_csv(doi_csv_path) if doi_csv_path.exists() else []
    download_status_payload, missing_rows = build_download_status_payload(
        final_rows=final_rows,
        external_oa_pdf_dir=external_oa_pdf_dir,
        pmc_pdf_dir=pmc_pdf_dir,
        pmc_xml_dir=pmc_xml_dir,
        skills_dir=skills_dir,
        scansci_state_csv_path=scansci_state_csv_path,
    )
    downloaded_doi_set = {normalize_doi(value) for value in download_status_payload.pop("downloaded_unique_doi_values", [])}
    downloaded_doi_set.discard("")
    manifest_doi_values = collect_unique_dois(final_rows)
    csv_doi_values = [normalize_doi(row.get("doi", "")) for row in doi_rows]
    all_doi_values = manifest_doi_values if manifest_doi_values else csv_doi_values
    doi_left_values = sorted({doi for doi in all_doi_values if doi and doi not in downloaded_doi_set})

    write_json(download_status_json_path, download_status_payload)
    write_text(download_status_md_path, build_download_status_markdown(download_status_payload))
    write_csv(missing_downloads_csv_path, missing_rows, DOWNLOAD_STATUS_FIELDS)
    write_single_column_csv(doi_left_csv_path, "doi", doi_left_values)

    print(
        json.dumps(
            {
                "final_manifest": str(final_manifest_path),
                "doi_csv": str(doi_csv_path),
                "doi_left_csv": str(doi_left_csv_path),
                "download_status_md": str(download_status_md_path),
                "download_status_json": str(download_status_json_path),
                "missing_downloads_csv": str(missing_downloads_csv_path),
                "final_manifest_rows": download_status_payload["final_manifest_rows"],
                "final_manifest_unique_doi_rows": download_status_payload["final_manifest_unique_doi_rows"],
                "doi_left_rows": len(doi_left_values),
                "downloaded_rows": download_status_payload["downloaded_rows"],
                "downloaded_unique_doi_rows": download_status_payload["downloaded_unique_doi_rows"],
                "missing_rows": download_status_payload["missing_rows"],
                "missing_unique_doi_rows": download_status_payload["missing_unique_doi_rows"],
                "pmc_pdf_rows": download_status_payload["pmc_pdf_rows"],
                "pmc_xml_rows": download_status_payload["pmc_xml_rows"],
                "zotero_pdf_rows": download_status_payload["zotero_pdf_rows"],
                "skills_pdf_rows": download_status_payload["skills_pdf_rows"],
                "external_oa_effective_doi_rows": download_status_payload["external_oa_effective_doi_rows"],
                "pmc_pdf_effective_doi_rows": download_status_payload["pmc_pdf_effective_doi_rows"],
                "pmc_xml_effective_doi_rows": download_status_payload["pmc_xml_effective_doi_rows"],
                "pmc_union_effective_doi_rows": download_status_payload["pmc_union_effective_doi_rows"],
                "skills_effective_doi_rows": download_status_payload["skills_effective_doi_rows"],
                "skills_union_effective_doi_rows": download_status_payload["skills_union_effective_doi_rows"],
                "skills_file_matched_unique_doi_rows": download_status_payload["skills_file_matched_unique_doi_rows"],
                "skills_state_only_effective_doi_rows": download_status_payload["skills_state_only_effective_doi_rows"],
                "scansci_verified_effective_doi_rows": download_status_payload["scansci_verified_effective_doi_rows"],
                "scansci_verified_target_files": download_status_payload["scansci_verified_target_files"],
                "scanned_skills_pdf_files": download_status_payload["scanned_skills_pdf_files"],
                "skills_matched_files": download_status_payload["skills_matched_files"],
                "skills_matched_row_count": download_status_payload["skills_matched_row_count"],
                "skills_matched_via_scansci_state_files": download_status_payload["skills_matched_via_scansci_state_files"],
                "skills_matched_via_filename_files": download_status_payload["skills_matched_via_filename_files"],
                "skills_unmatched_files": download_status_payload["skills_unmatched_files"],
                "skills_ambiguous_files": download_status_payload["skills_ambiguous_files"],
                "skills_duplicate_file_hits": download_status_payload["skills_duplicate_file_hits"],
                "skills_nonmatching_files": download_status_payload["skills_nonmatching_files"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
