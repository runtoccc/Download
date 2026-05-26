# PMC OA Pipeline

This project uses a single main script:

- `1.py`
  The current pipeline for PMID -> PMC OA lookup -> PDF/XML download.

`1.py` is designed for the current workflow:

1. Resolve `PMID -> DOI / PMCID / title / year / journal`
2. Match records against official PMC OA indexes
3. Build `pmc_targets.csv`
4. Download PMC XML/tar.gz and PMC non-commercial PDFs
5. Export uncovered records for later fallback work
6. Write a final report

It does not directly download from Europe PMC, Unpaywall, OpenAlex, or publisher sites.

## Quick Start

```powershell
cd F:\desktop\project\03_AI-ready\Download
conda activate oacess
$env:NCBI_EMAIL="839129865@qq.com"
D:\Anaconda\envs\oacess\python.exe -m pip install -r requirements.txt
```

Check CLI help:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py --help
```

## Recommended Smoke Test

This runs the full pipeline on 100 records without writing article files:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage all `
  --limit 100 `
  --manifest outputs/tmp/pmc_manifest_test.csv `
  --pmc-targets outputs/tmp/pmc_targets_test.csv `
  --cache-dir outputs/tmp/cache `
  --exports-dir outputs/tmp/exports `
  --download-dir outputs/tmp/raw_pmc `
  --email $env:NCBI_EMAIL `
  --dry-run-download
```

## Full Run

This is the normal full run:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage all `
  --clean-rebuild `
  --email $env:NCBI_EMAIL
```

If you only want XML:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage all `
  --clean-rebuild `
  --email $env:NCBI_EMAIL `
  --download-formats xml
```

## Stage By Stage

Resolve metadata:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage resolve `
  --email $env:NCBI_EMAIL
```

Build filtered PMC indexes:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage pmc-index `
  --email $env:NCBI_EMAIL
```

Build PMC targets:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage pmc-match
```

Download PMC content:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage download-pmc `
  --download-formats xml,pdf `
  --workers 4
```

Export uncovered rows:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py `
  --stage export-fallback
```

Write report:

```powershell
D:\Anaconda\envs\oacess\python.exe 1.py --stage report
```

## Main Outputs

- `data/pmc_manifest.csv`
  One row per paper. Main metadata table.
- `data/pmc_targets.csv`
  One row per PMC download target.
- `data/cache/PMC-ids.csv.gz`
  Cached raw PMC ID map.
- `data/cache/oa_file_list.csv`
  Cached raw PMC OA XML package list.
- `data/cache/oa_non_comm_use_pdf.csv`
  Cached raw PMC PDF list.
- `data/cache/filtered_pmc_id_map.csv`
  Filtered rows from `PMC-ids.csv.gz`.
- `data/cache/filtered_pmc_oa_packages.csv`
  Filtered rows from `oa_file_list.csv`.
- `data/cache/filtered_pmc_pdf_packages.csv`
  Filtered rows from `oa_non_comm_use_pdf.csv`.
- `data/raw/pmc/xml`
  Extracted XML / NXML files.
- `data/raw/pmc/pdf`
  Downloaded PMC PDFs.
- `data/raw/pmc/oa_tgz`
  Downloaded PMC tar.gz packages.
- `data/raw/pmc/logs/download_results.csv`
  Download log.
- `data/exports/fallback_uncovered.csv`
  Records not covered by the PMC OA path.
- `data/exports/pmcids_oa.txt`
  Matched OA PMCIDs.
- `data/exports/dois_uncovered.txt`
  DOIs still uncovered.

## Common Status Values

Manifest:

- `id_status=resolved`
- `id_status=not_resolved`
- `pmc_oa_status=matched_xml`
- `pmc_oa_status=matched_xml_pdf`
- `pmc_oa_status=matched_pdf_only`
- `pmc_oa_status=not_in_pmc_oa`
- `pmc_oa_status=no_pmcid`
- `pmc_oa_retracted=true`

Targets:

- `download_status=downloaded`
- `download_status=already_exists`
- `download_status=dry_run`
- `download_status=skipped_retracted`
- `download_status=invalid_content`
- `download_status=download_failed`

## Resume Behavior

- `resolve` writes back to the manifest as it runs
- `download-pmc` keeps writing target states and logs
- existing `downloaded` and `already_exists` targets are skipped by default
- use `--overwrite` to force re-download
- use `--refresh-pmc-index` to rebuild filtered PMC index caches

## Important Notes

- Current backend: `--pmc-backend ftp-deprecated`
- This backend is only a compatibility path for now
- PMC legacy FTP files were moved under `deprecated/`
- A future version should support a newer PMC cloud/AWS backend
- The first `pmc-index` run is still heavy because PMC official indexes are large
- Later reruns are faster because raw PMC index files are cached under `data/cache/`
- PDF targets come only from `oa_non_comm_use_pdf.csv`
- XML/tar.gz is the main target for RAG pipelines

## Main CLI Options

- `--input`
- `--manifest`
- `--pmc-targets`
- `--cache-dir`
- `--exports-dir`
- `--download-dir`
- `--download-formats`
- `--email`
- `--ncbi-api-key`
- `--workers`
- `--save-every`
- `--refresh-pmc-index`
- `--include-retracted`
- `--dry-run-download`
- `--clean-rebuild`
- `--limit`
- `--overwrite`

## Install Requirements

```powershell
D:\Anaconda\envs\oacess\python.exe -m pip install -r requirements.txt
```

## Shell Helpers

`1.sh` is a minimal wrapper that recreates required runtime directories and then runs `1.py`.

`monitor_pmc.sh` tails `nohup.out`.

`monitor_pmc_color.sh` tails `nohup.out` with simple color highlighting for common statuses.
