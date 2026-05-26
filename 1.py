from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parent
NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PMC_IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"

DOI_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
PMID_RE = re.compile(r"^\d+$")
PMCID_RE = re.compile(r"^PMC\d+$", re.I)

MANIFEST_FIELDS = [
    "record_id",
    "input_id",
    "input_type",
    "pmid",
    "pmcid",
    "doi",
    "title",
    "year",
    "journal",
    "id_status",
    "id_error",
    "id_sources",
    "pmc_oa_status",
    "pmc_oa_retracted",
    "pmc_oa_license",
    "pmc_oa_license_group",
    "pmc_oa_commercial_use_allowed",
    "pmc_oa_package_path",
    "pmc_pdf_path",
    "updated_at",
]

TARGET_FIELDS = [
    "target_id",
    "record_id",
    "pmid",
    "pmcid",
    "doi",
    "format",
    "source",
    "path",
    "url",
    "license",
    "license_group",
    "commercial_use_allowed",
    "retracted",
    "download_status",
    "file_path",
    "file_size_bytes",
    "sha256",
    "extracted_files",
    "created_at",
    "updated_at",
]

DOWNLOAD_LOG_FIELDS = [
    "timestamp",
    "target_id",
    "record_id",
    "pmid",
    "pmcid",
    "doi",
    "format",
    "source",
    "url",
    "download_status",
    "file_path",
    "file_size_bytes",
    "sha256",
    "extracted_files",
    "error",
]

FILTERED_ID_MAP_FIELDS = ["pmid", "pmcid", "doi"]
FILTERED_OA_PACKAGE_FIELDS = ["path", "pmcid", "pmid", "license", "retracted"]
FILTERED_PDF_PACKAGE_FIELDS = ["path", "pmcid", "pmid", "license", "retracted"]

DOWNLOAD_SUCCESS_STATUSES = {"downloaded", "already_exists", "dry_run"}


class PmcBackend:
    def oa_file_list_url(self) -> str:
        raise NotImplementedError

    def pdf_file_list_url(self) -> str:
        raise NotImplementedError

    def pmc_ids_url(self) -> str:
        raise NotImplementedError

    def build_download_url(self, path: str) -> str:
        raise NotImplementedError


class FtpDeprecatedBackend(PmcBackend):
    def __init__(self) -> None:
        self.base = "https://ftp.ncbi.nlm.nih.gov/pub/pmc"

    def oa_file_list_url(self) -> str:
        return f"{self.base}/deprecated/oa_file_list.csv"

    def pdf_file_list_url(self) -> str:
        return f"{self.base}/deprecated/oa_non_comm_use_pdf.csv"

    def pmc_ids_url(self) -> str:
        return f"{self.base}/PMC-ids.csv.gz"

    def build_download_url(self, path: str) -> str:
        clean = str(path or "").strip().lstrip("/")
        if clean.startswith(("oa_package/", "oa_pdf/")):
            clean = "deprecated/" + clean
        return f"{self.base}/{clean}"


def get_backend(name: str) -> PmcBackend:
    if name == "ftp-deprecated":
        return FtpDeprecatedBackend()
    raise SystemExit(f"Unsupported PMC backend: {name}")


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_doi(value: object) -> str:
    s = DOI_RE.sub("", str(value or "").strip()).strip().strip(".")
    return s.lower()


def normalize_pmid(value: object) -> str:
    s = str(value or "").strip()
    return s if PMID_RE.match(s) else ""


def normalize_pmcid(value: object) -> str:
    s = str(value or "").strip().upper()
    if s.isdigit():
        s = "PMC" + s
    return s if PMCID_RE.match(s) else ""


def safe_name(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_.-]+", "_", value)).strip("_")[:160] or "record"


def sha256_text(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_session(retries: int = 2, pool_size: int = 8) -> requests.Session:
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_size, pool_maxsize=pool_size)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "pmc-oa-pipeline/1.0"})
    return session


def read_input(path: Path) -> list[object]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("pmids", "records", "items", "data"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() in {".txt", ".list"}:
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported input file: {path}")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    tmp.replace(path)


def append_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def ensure_fields(rows: list[dict[str, str]], fieldnames: list[str]) -> list[dict[str, str]]:
    return [{key: str(row.get(key, "") or "") for key in fieldnames} for row in rows]


def archive_existing(paths: list[Path]) -> Path:
    archive_dir = ROOT / "data" / "archive" / f"pmc_pipeline_{now_stamp()}"
    moved = False
    for path in paths:
        if not path.exists():
            continue
        try:
            rel = path.relative_to(ROOT)
        except ValueError:
            rel = Path(path.name)
        target = archive_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        moved = True
    if moved:
        (archive_dir / "README.txt").write_text(
            "Archived by 1.py --clean-rebuild. This archive only contains pipeline outputs.\n",
            encoding="utf-8",
        )
    return archive_dir


def build_seed_rows(items: list[object]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        row = {key: "" for key in MANIFEST_FIELDS}
        if isinstance(item, dict):
            lowered = {str(key).lower(): value for key, value in item.items()}
            row["pmid"] = normalize_pmid(lowered.get("pmid") or lowered.get("pubmed_id"))
            row["pmcid"] = normalize_pmcid(lowered.get("pmcid") or lowered.get("pmc_id"))
            row["doi"] = normalize_doi(lowered.get("doi"))
            row["input_id"] = str(lowered.get("id") or row["pmid"] or row["pmcid"] or row["doi"]).strip()
        else:
            raw = str(item).strip()
            row["input_id"] = raw
            row["pmid"] = normalize_pmid(raw)
            row["pmcid"] = normalize_pmcid(raw) if raw.upper().startswith("PMC") else ""
            row["doi"] = normalize_doi(raw) if "10." in raw.lower() or "doi" in raw.lower() else ""
        row["input_type"] = "doi" if row["doi"] else "pmcid" if row["pmcid"] else "pmid" if row["pmid"] else "unknown"
        key = row["doi"] or row["pmcid"] or row["pmid"] or row["input_id"]
        if not key or key in seen:
            continue
        seen.add(key)
        row["record_id"] = f"rec_{len(rows) + 1:08d}"
        row["updated_at"] = iso_now()
        rows.append(row)
    return rows


def batched(values: list[Any], size: int) -> list[list[Any]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def require_email(email: str) -> None:
    if not email:
        raise SystemExit("NCBI_EMAIL is required. Set $env:NCBI_EMAIL or pass --email.")


def ncbi_delay(api_key: str) -> float:
    return 0.11 if api_key else 0.34


def row_value(row: dict[str, str], *names: str) -> str:
    for name in names:
        if name in row and row[name]:
            return str(row[name]).strip()
    lowered = {str(key).lower(): str(value).strip() for key, value in row.items()}
    for name in names:
        value = lowered.get(name.lower(), "")
        if value:
            return value
    return ""


def parse_pmc_ids_row(row: dict[str, str]) -> dict[str, str]:
    doi = normalize_doi(row_value(row, "DOI", "doi", "DOI ID", "doi id"))
    return {
        "pmid": normalize_pmid(row_value(row, "PMID", "pmid")),
        "pmcid": normalize_pmcid(row_value(row, "PMCID", "pmcid", "Accession ID")),
        "doi": doi,
    }


def normalize_retracted(value: str) -> str:
    lowered = str(value or "").strip().lower()
    if lowered in {"", "0", "false", "no", "n"}:
        return "false"
    return "true"


def parse_oa_package_row(row: dict[str, str]) -> dict[str, str]:
    return {
        "path": row_value(row, "File", "file"),
        "pmcid": normalize_pmcid(row_value(row, "Accession ID", "accession id", "PMCID", "pmcid")),
        "pmid": normalize_pmid(row_value(row, "PMID", "pmid")),
        "license": row_value(row, "License", "license"),
        "retracted": normalize_retracted(row_value(row, "Retracted", "retracted")),
    }


def parse_pdf_package_row(row: dict[str, str]) -> dict[str, str]:
    return {
        "path": row_value(row, "File", "file"),
        "pmcid": normalize_pmcid(row_value(row, "Accession ID", "accession id", "PMCID", "pmcid")),
        "pmid": normalize_pmid(row_value(row, "PMID", "pmid")),
        "license": row_value(row, "License", "license"),
        "retracted": normalize_retracted(row_value(row, "Retracted", "retracted")),
    }


def license_group_from_license(license_name: str) -> str:
    value = str(license_name or "").strip().lower()
    if not value:
        return "unknown"
    if "nc" in value or "non-commercial" in value or "noncommercial" in value:
        return "non_commercial"
    if any(token in value for token in ("cc by", "cc-by", "cc0", "public domain", "cc by-sa", "cc-by-sa", "cc by-nd", "cc-by-nd")):
        return "commercial"
    return "unknown"


def commercial_use_allowed(format_name: str, source: str, license_group: str) -> str:
    if format_name == "pdf" and source == "pmc_oa_noncomm_pdf":
        return "false"
    if license_group == "commercial":
        return "true"
    if license_group == "non_commercial":
        return "false"
    return "unknown"


def manifest_status_from_paths(has_xml: bool, has_pdf: bool, has_pmcid: bool) -> str:
    if not has_pmcid:
        return "no_pmcid"
    if has_xml and has_pdf:
        return "matched_xml_pdf"
    if has_xml:
        return "matched_xml"
    if has_pdf:
        return "matched_pdf_only"
    return "not_in_pmc_oa"


def format_aliases(spec: str) -> set[str]:
    out: set[str] = set()
    for part in str(spec or "").split(","):
        value = part.strip().lower()
        if not value:
            continue
        if value in {"xml", "xml_tgz"}:
            out.add("xml_tgz")
        elif value == "pdf":
            out.add("pdf")
        else:
            raise SystemExit(f"Unsupported download format: {value}")
    return out or {"xml_tgz", "pdf"}


def has_pubget() -> bool:
    return shutil.which("pubget") is not None


def pubmed_efetch_batch(session: requests.Session, pmids: list[str], email: str, api_key: str) -> tuple[dict[str, dict[str, str]], str]:
    if not pmids:
        return {}, ""
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": "pmc_oa_pipeline",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    try:
        response = session.get(NCBI_EFETCH_URL, params=params, timeout=60)
        if response.status_code >= 400:
            return {}, f"pubmed_efetch_http_{response.status_code}:{response.text[:300]}"
        return parse_pubmed_xml(response.text), ""
    except Exception as exc:
        return {}, f"pubmed_efetch_request_failed:{exc}"


def pubmed_efetch_resilient(
    session: requests.Session,
    pmids: list[str],
    email: str,
    api_key: str,
    split_sizes: tuple[int, ...] = (50, 10, 1),
) -> tuple[dict[str, dict[str, str]], str]:
    mapping, error = pubmed_efetch_batch(session, pmids, email, api_key)
    if mapping or not error:
        return mapping, error
    if len(pmids) <= 1:
        return {}, error

    next_size = 1
    for size in split_sizes:
        if size < len(pmids):
            next_size = size
            break

    merged: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    for subset in batched(pmids, next_size):
        sub_mapping, sub_error = pubmed_efetch_resilient(session, subset, email, api_key, split_sizes)
        merged.update(sub_mapping)
        if sub_error and not sub_mapping:
            errors.append(sub_error)
    return merged, " | ".join(errors)[:1000]


def parse_pubmed_xml(text: str) -> dict[str, dict[str, str]]:
    root = ET.fromstring(text)
    out: dict[str, dict[str, str]] = {}
    for article in root.findall(".//PubmedArticle"):
        pmid = normalize_pmid(article.findtext(".//MedlineCitation/PMID"))
        if not pmid:
            continue
        data = {
            "pmid": pmid,
            "pmcid": "",
            "doi": "",
            "title": "",
            "year": "",
            "journal": "",
        }
        title_node = article.find(".//ArticleTitle")
        if title_node is not None:
            data["title"] = re.sub(r"\s+", " ", "".join(title_node.itertext()).strip())
        data["journal"] = (article.findtext(".//Journal/Title") or article.findtext(".//Journal/ISOAbbreviation") or "").strip()
        for path in (
            ".//JournalIssue/PubDate/Year",
            ".//ArticleDate/Year",
            ".//PubMedPubDate[@PubStatus='pubmed']/Year",
        ):
            value = article.findtext(path)
            if value:
                data["year"] = value.strip()
                break
        for article_id in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (article_id.attrib.get("IdType") or "").lower()
            value = (article_id.text or "").strip()
            if id_type == "doi" and not data["doi"]:
                data["doi"] = normalize_doi(value)
            elif id_type == "pmc" and not data["pmcid"]:
                data["pmcid"] = normalize_pmcid(value)
        out[pmid] = data
    return out


def idconv_batch(session: requests.Session, ids: list[str], idtype: str, email: str) -> tuple[dict[str, dict[str, str]], str]:
    if not ids:
        return {}, ""
    params = {
        "ids": ",".join(ids),
        "idtype": idtype,
        "format": "json",
        "tool": "pmc_oa_pipeline",
        "email": email,
    }
    try:
        response = session.get(PMC_IDCONV_URL, params=params, timeout=60)
        if response.status_code >= 400:
            return {}, f"idconv_http_{response.status_code}:{response.text[:300]}"
        data = response.json()
    except Exception as exc:
        return {}, f"idconv_request_failed:{exc}"
    out: dict[str, dict[str, str]] = {}
    for record in data.get("records", []):
        key = str(record.get("requested-id") or record.get(idtype) or "").strip()
        if not key:
            continue
        out[key] = {
            "pmid": normalize_pmid(record.get("pmid")),
            "pmcid": normalize_pmcid(record.get("pmcid")),
            "doi": normalize_doi(record.get("doi")),
        }
    return out, ""


def merge_resolve_values(row: dict[str, str], patch: dict[str, str], source: str) -> None:
    changed = False
    sources = set(filter(None, row.get("id_sources", "").split(";")))
    for key in ("pmid", "pmcid", "doi", "title", "year", "journal"):
        value = str(patch.get(key, "") or "")
        if value and not row.get(key):
            row[key] = value
            changed = True
    if changed:
        sources.add(source)
        row["id_sources"] = ";".join(sorted(sources))
        row["updated_at"] = iso_now()


def merge_seed_manifest_rows(rows: list[dict[str, str]], seed_rows: list[dict[str, str]]) -> int:
    if not rows or not seed_rows:
        return 0

    def add_index(index: dict[str, dict[str, str]], key: str, row: dict[str, str]) -> None:
        value = str(row.get(key, "") or "").strip()
        if value and value not in index:
            index[value] = row

    by_record_id: dict[str, dict[str, str]] = {}
    by_input_id: dict[str, dict[str, str]] = {}
    by_pmid: dict[str, dict[str, str]] = {}
    by_doi: dict[str, dict[str, str]] = {}
    by_pmcid: dict[str, dict[str, str]] = {}
    for seed in seed_rows:
        add_index(by_record_id, "record_id", seed)
        add_index(by_input_id, "input_id", seed)
        add_index(by_pmid, "pmid", seed)
        add_index(by_doi, "doi", seed)
        add_index(by_pmcid, "pmcid", seed)

    merged_count = 0
    for row in rows:
        seed = (
            by_record_id.get(row.get("record_id", ""))
            or by_input_id.get(row.get("input_id", ""))
            or by_pmid.get(row.get("pmid", ""))
            or by_doi.get(row.get("doi", ""))
            or by_pmcid.get(row.get("pmcid", ""))
        )
        if not seed:
            continue
        before = tuple(row.get(key, "") for key in ("pmid", "pmcid", "doi", "title", "year", "journal", "id_status", "id_sources"))
        patch = {
            "pmid": normalize_pmid(seed.get("pmid")),
            "pmcid": normalize_pmcid(seed.get("pmcid")),
            "doi": normalize_doi(seed.get("doi")),
            "title": str(seed.get("title", "") or "").strip(),
            "year": str(seed.get("year", "") or "").strip(),
            "journal": str(seed.get("journal", "") or "").strip(),
        }
        merge_resolve_values(row, patch, "seed_manifest")
        if seed.get("id_status") and not row.get("id_status"):
            row["id_status"] = str(seed.get("id_status", "") or "")
        if seed.get("id_error") and not row.get("id_error"):
            row["id_error"] = str(seed.get("id_error", "") or "")
        after = tuple(row.get(key, "") for key in ("pmid", "pmcid", "doi", "title", "year", "journal", "id_status", "id_sources"))
        if after != before:
            merged_count += 1
    return merged_count


def resolve_rows(rows: list[dict[str, str]], args: argparse.Namespace, manifest_path: Path) -> None:
    require_email(args.email)
    session = make_session(retries=1)
    resolve_flush_every = max(1, min(args.save_every, 10))
    pmid_rows = [
        row for row in rows
        if row.get("pmid") and (not row.get("doi") or not row.get("title") or not row.get("year") or not row.get("journal"))
    ]
    for batch_index, batch_rows in enumerate(tqdm(batched(pmid_rows, 200), desc="resolve:pubmed"), start=1):
        pmids = [row["pmid"] for row in batch_rows]
        mapping, error = pubmed_efetch_resilient(session, pmids, args.email, args.ncbi_api_key)
        for row in batch_rows:
            data = mapping.get(row["pmid"])
            if data:
                merge_resolve_values(row, data, "pubmed_efetch")
            elif error and not row.get("id_error"):
                row["id_error"] = error
        if batch_index % resolve_flush_every == 0:
            write_csv(manifest_path, rows, MANIFEST_FIELDS)
        time.sleep(ncbi_delay(args.ncbi_api_key))
    if pmid_rows:
        write_csv(manifest_path, rows, MANIFEST_FIELDS)

    missing_core = [row for row in rows if row.get("pmid") and (not row.get("pmcid") or not row.get("doi"))]
    for batch_index, batch_rows in enumerate(tqdm(batched(missing_core, 200), desc="resolve:idconv"), start=1):
        mapping, error = idconv_batch(session, [row["pmid"] for row in batch_rows], "pmid", args.email)
        for row in batch_rows:
            data = mapping.get(row["pmid"])
            if data:
                merge_resolve_values(row, data, "pmc_idconv")
            elif error and not row.get("id_error"):
                row["id_error"] = error
        if batch_index % resolve_flush_every == 0:
            write_csv(manifest_path, rows, MANIFEST_FIELDS)
        time.sleep(ncbi_delay(args.ncbi_api_key))
    if missing_core:
        write_csv(manifest_path, rows, MANIFEST_FIELDS)

    for row in rows:
        if row.get("doi") or row.get("pmcid"):
            row["id_status"] = "resolved"
            if not row.get("id_error"):
                row["id_error"] = ""
        else:
            row["id_status"] = "not_resolved"
        row["updated_at"] = iso_now()
    write_csv(manifest_path, rows, MANIFEST_FIELDS)


def stream_remote_csv_rows(session: requests.Session, url: str, gzipped: bool = False) -> Iterable[dict[str, str]]:
    with session.get(url, timeout=(20, 120), stream=True, allow_redirects=True) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        if gzipped:
            binary_stream: io.BufferedReader | gzip.GzipFile = gzip.GzipFile(fileobj=response.raw)
        else:
            binary_stream = response.raw
        text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8", newline="")
        reader = csv.DictReader(text_stream)
        for row in reader:
            yield {str(key): str(value or "").strip() for key, value in row.items()}


def stream_local_csv_rows(path: Path, gzipped: bool = False) -> Iterable[dict[str, str]]:
    with path.open("rb") as raw_handle:
        if gzipped:
            binary_stream: io.BufferedReader | gzip.GzipFile = gzip.GzipFile(fileobj=raw_handle)
        else:
            binary_stream = raw_handle
        text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8", newline="")
        reader = csv.DictReader(text_stream)
        for row in reader:
            yield {str(key): str(value or "").strip() for key, value in row.items()}


def cache_remote_file(session: requests.Session, url: str, dest: Path, refresh: bool = False) -> Path:
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, timeout=(20, 180), stream=True, allow_redirects=True) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp.replace(dest)
    return dest


def filter_index_file(
    path: Path,
    gzipped: bool,
    parser_fn: Any,
    predicate_fn: Any,
    desc: str,
    position: int,
) -> list[dict[str, str]]:
    filtered: list[dict[str, str]] = []
    for row in tqdm(stream_local_csv_rows(path, gzipped=gzipped), desc=desc, position=position):
        parsed = parser_fn(row)
        if predicate_fn(parsed):
            filtered.append(parsed)
    return filtered


def build_filtered_indices(rows: list[dict[str, str]], args: argparse.Namespace, backend: PmcBackend) -> None:
    cache_paths = [args.filtered_id_map_path, args.filtered_oa_packages_path, args.filtered_pdf_packages_path]
    if not args.refresh_pmc_index and all(path.exists() for path in cache_paths):
        return

    wanted_pmids = {row["pmid"] for row in rows if row.get("pmid")}
    wanted_pmcids = {row["pmcid"] for row in rows if row.get("pmcid")}
    wanted_dois = {row["doi"] for row in rows if row.get("doi")}
    discovered_pmcids = set(wanted_pmcids)
    session = make_session(retries=1)
    args.cache_dir_path.mkdir(parents=True, exist_ok=True)

    pmc_ids_cache = cache_remote_file(session, backend.pmc_ids_url(), args.raw_pmc_ids_cache_path, refresh=args.refresh_pmc_index)
    oa_xml_cache = cache_remote_file(session, backend.oa_file_list_url(), args.raw_oa_file_list_cache_path, refresh=args.refresh_pmc_index)
    oa_pdf_cache = cache_remote_file(session, backend.pdf_file_list_url(), args.raw_pdf_file_list_cache_path, refresh=args.refresh_pmc_index)

    filtered_id_rows: list[dict[str, str]] = []
    for row in tqdm(stream_local_csv_rows(pmc_ids_cache, gzipped=True), desc="pmc-index:ids"):
        parsed = parse_pmc_ids_row(row)
        if not parsed["pmcid"]:
            continue
        if parsed["pmcid"] in wanted_pmcids or parsed["pmid"] in wanted_pmids or parsed["doi"] in wanted_dois:
            filtered_id_rows.append(parsed)
            discovered_pmcids.add(parsed["pmcid"])
    write_csv(args.filtered_id_map_path, filtered_id_rows, FILTERED_ID_MAP_FIELDS)

    target_pmids = wanted_pmids | {row["pmid"] for row in filtered_id_rows if row.get("pmid")}
    xml_predicate = lambda parsed: bool(parsed["path"] and parsed["pmcid"] and (parsed["pmcid"] in discovered_pmcids or parsed["pmid"] in target_pmids))
    pdf_predicate = lambda parsed: bool(parsed["path"] and parsed["pmcid"] and (parsed["pmcid"] in discovered_pmcids or parsed["pmid"] in target_pmids))

    with ThreadPoolExecutor(max_workers=2) as executor:
        xml_future = executor.submit(filter_index_file, oa_xml_cache, False, parse_oa_package_row, xml_predicate, "pmc-index:xml", 0)
        pdf_future = executor.submit(filter_index_file, oa_pdf_cache, False, parse_pdf_package_row, pdf_predicate, "pmc-index:pdf", 1)
        filtered_oa_rows = xml_future.result()
        filtered_pdf_rows = pdf_future.result()

    write_csv(args.filtered_oa_packages_path, filtered_oa_rows, FILTERED_OA_PACKAGE_FIELDS)
    write_csv(args.filtered_pdf_packages_path, filtered_pdf_rows, FILTERED_PDF_PACKAGE_FIELDS)


def index_by_key(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row.get(key, "")
        if value and value not in out:
            out[value] = row
    return out


def manifest_commercial_use_allowed(xml_license_group: str, has_pdf: bool) -> str:
    if xml_license_group == "commercial":
        return "true"
    if xml_license_group == "non_commercial":
        return "false"
    if has_pdf:
        return "false"
    return "unknown"


def make_target(row: dict[str, str], format_name: str, source: str, path: str, backend: PmcBackend) -> dict[str, str]:
    clean_path = str(path or "").strip()
    target_id = "tgt_" + sha256_text("|".join([row["record_id"], format_name, clean_path]), 16)
    license_name = row.get("pmc_oa_license", "")
    license_group = row.get("pmc_oa_license_group", "unknown")
    commercial = row.get("pmc_oa_commercial_use_allowed", "unknown")
    if format_name == "pdf":
        license_group = "non_commercial"
        commercial = "false"
    return {
        "target_id": target_id,
        "record_id": row["record_id"],
        "pmid": row.get("pmid", ""),
        "pmcid": row.get("pmcid", ""),
        "doi": row.get("doi", ""),
        "format": format_name,
        "source": source,
        "path": clean_path,
        "url": backend.build_download_url(clean_path),
        "license": license_name,
        "license_group": license_group,
        "commercial_use_allowed": commercial,
        "retracted": row.get("pmc_oa_retracted", "false"),
        "download_status": "",
        "file_path": "",
        "file_size_bytes": "",
        "sha256": "",
        "extracted_files": "",
        "created_at": iso_now(),
        "updated_at": iso_now(),
    }


def merge_existing_target_state(target: dict[str, str], existing: dict[str, str] | None) -> dict[str, str]:
    if not existing:
        return target
    for key in ("download_status", "file_path", "file_size_bytes", "sha256", "extracted_files", "created_at"):
        if existing.get(key):
            target[key] = existing[key]
    return target


def pmc_match_rows(rows: list[dict[str, str]], args: argparse.Namespace, backend: PmcBackend) -> list[dict[str, str]]:
    id_rows = ensure_fields(read_csv(args.filtered_id_map_path), FILTERED_ID_MAP_FIELDS)
    oa_rows = ensure_fields(read_csv(args.filtered_oa_packages_path), FILTERED_OA_PACKAGE_FIELDS)
    pdf_rows = ensure_fields(read_csv(args.filtered_pdf_packages_path), FILTERED_PDF_PACKAGE_FIELDS)
    existing_targets = {row["target_id"]: row for row in ensure_fields(read_csv(args.pmc_targets_path), TARGET_FIELDS)}

    id_by_pmid = index_by_key(id_rows, "pmid")
    id_by_doi = index_by_key(id_rows, "doi")
    oa_by_pmcid = index_by_key(oa_rows, "pmcid")
    pdf_by_pmcid = index_by_key(pdf_rows, "pmcid")

    targets: list[dict[str, str]] = []
    for row in rows:
        if not row.get("pmcid"):
            match = id_by_pmid.get(row.get("pmid", "")) or id_by_doi.get(row.get("doi", ""))
            if match:
                if match.get("pmcid"):
                    row["pmcid"] = match["pmcid"]
                if match.get("doi") and not row.get("doi"):
                    row["doi"] = match["doi"]
                row["updated_at"] = iso_now()

        xml_match = oa_by_pmcid.get(row.get("pmcid", ""))
        pdf_match = pdf_by_pmcid.get(row.get("pmcid", ""))
        has_pmcid = bool(row.get("pmcid"))
        has_xml = xml_match is not None
        has_pdf = pdf_match is not None

        license_name = ""
        license_group = "unknown"
        if xml_match:
            license_name = xml_match.get("license", "")
            license_group = license_group_from_license(license_name)
        elif pdf_match:
            license_name = pdf_match.get("license", "")
            license_group = "non_commercial" if license_name else "unknown"

        retracted = "true" if any((match or {}).get("retracted") == "true" for match in (xml_match, pdf_match)) else "false"
        row["pmc_oa_status"] = manifest_status_from_paths(has_xml, has_pdf, has_pmcid)
        row["pmc_oa_retracted"] = retracted
        row["pmc_oa_license"] = license_name
        row["pmc_oa_license_group"] = license_group
        row["pmc_oa_commercial_use_allowed"] = manifest_commercial_use_allowed(license_group, has_pdf)
        row["pmc_oa_package_path"] = (xml_match or {}).get("path", "")
        row["pmc_pdf_path"] = (pdf_match or {}).get("path", "")
        row["updated_at"] = iso_now()

        if has_xml:
            target = make_target(row, "xml_tgz", "pmc_oa_package", xml_match.get("path", ""), backend)
            targets.append(merge_existing_target_state(target, existing_targets.get(target["target_id"])))
        if has_pdf:
            target = make_target(row, "pdf", "pmc_oa_noncomm_pdf", pdf_match.get("path", ""), backend)
            targets.append(merge_existing_target_state(target, existing_targets.get(target["target_id"])))

    write_csv(args.manifest_path, rows, MANIFEST_FIELDS)
    write_csv(args.pmc_targets_path, targets, TARGET_FIELDS)
    return targets


def pmc_target_output_path(target: dict[str, str], download_dir: Path) -> Path:
    stem = safe_name(target.get("pmcid") or target.get("pmid") or target.get("doi") or target["record_id"])
    if target["format"] == "pdf":
        return download_dir / "pdf" / f"{stem}.pdf"
    return download_dir / "oa_tgz" / f"{stem}.tar.gz"


def looks_like_pdf(head: bytes) -> bool:
    return head.startswith(b"%PDF")


def validate_tgz(path: Path) -> tuple[bool, str]:
    try:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.lower().endswith((".xml", ".nxml")):
                    return True, ""
        return False, "tgz_without_xml"
    except Exception as exc:
        return False, f"invalid_tgz:{exc}"


def extract_xml_from_tgz(path: Path, target: dict[str, str], download_dir: Path) -> list[str]:
    xml_dir = download_dir / "xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    prefix = safe_name(target.get("pmcid") or target.get("pmid") or target["record_id"])
    extracted: list[str] = []
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.lower().endswith((".xml", ".nxml")):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            suffix = Path(member.name).suffix.lower() or ".xml"
            out_path = xml_dir / f"{prefix}__{sha256_text(member.name, 8)}{suffix}"
            with out_path.open("wb") as out_handle:
                shutil.copyfileobj(handle, out_handle)
            extracted.append(str(out_path))
    return extracted


def should_skip_download(target: dict[str, str], args: argparse.Namespace, allowed_formats: set[str]) -> tuple[bool, str]:
    if target.get("format") not in allowed_formats:
        return True, "skipped_format"
    if target.get("retracted") == "true" and not args.include_retracted:
        return True, "skipped_retracted"
    if target.get("download_status") in {"downloaded", "already_exists"} and not args.overwrite:
        return True, target["download_status"]
    return False, ""


def download_one(target: dict[str, str], args: argparse.Namespace) -> tuple[dict[str, str], dict[str, str]]:
    patch = {"target_id": target["target_id"], "updated_at": iso_now()}
    log = {key: target.get(key, "") for key in DOWNLOAD_LOG_FIELDS}
    log.update({"timestamp": iso_now(), "download_status": "", "error": ""})
    allowed_formats = format_aliases(args.download_formats)
    skip, reason = should_skip_download(target, args, allowed_formats)
    if skip:
        if reason not in {"downloaded", "already_exists"}:
            patch["download_status"] = reason
            log["download_status"] = reason
        return patch, log

    path = pmc_target_output_path(target, args.download_dir_path)
    if args.dry_run_download:
        patch.update({"download_status": "dry_run", "file_path": str(path)})
        log.update({"download_status": "dry_run", "file_path": str(path)})
        return patch, log

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0 and not args.overwrite:
        digest = file_sha256(path)
        patch.update({"download_status": "already_exists", "file_path": str(path), "file_size_bytes": str(path.stat().st_size), "sha256": digest})
        log.update({"download_status": "already_exists", "file_path": str(path), "file_size_bytes": str(path.stat().st_size), "sha256": digest})
        return patch, log

    session = make_session(retries=2)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with session.get(target["url"], timeout=(20, 180), stream=True, allow_redirects=True) as response:
            if response.status_code >= 400:
                error = f"http_{response.status_code}:{response.text[:300]}"
                patch["download_status"] = "download_failed"
                log.update({"download_status": "download_failed", "error": error})
                return patch, log
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        handle.write(chunk)
        tmp.replace(path)

        extracted: list[str] = []
        if target["format"] == "pdf":
            with path.open("rb") as handle:
                head = handle.read(8)
            if not looks_like_pdf(head):
                patch["download_status"] = "invalid_content"
                log.update({"download_status": "invalid_content", "error": "not_pdf"})
                return patch, log
        else:
            valid, error = validate_tgz(path)
            if not valid:
                patch["download_status"] = "invalid_content"
                log.update({"download_status": "invalid_content", "error": error})
                return patch, log
            extracted = extract_xml_from_tgz(path, target, args.download_dir_path)

        digest = file_sha256(path)
        patch.update({
            "download_status": "downloaded",
            "file_path": str(path),
            "file_size_bytes": str(path.stat().st_size),
            "sha256": digest,
            "extracted_files": ";".join(extracted),
        })
        log.update({
            "download_status": "downloaded",
            "file_path": str(path),
            "file_size_bytes": str(path.stat().st_size),
            "sha256": digest,
            "extracted_files": ";".join(extracted),
        })
        return patch, log
    except Exception as exc:
        patch["download_status"] = "download_failed"
        log.update({"download_status": "download_failed", "error": str(exc)})
        return patch, log
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def apply_target_patches(targets: list[dict[str, str]], patches: list[dict[str, str]]) -> None:
    by_id = {row["target_id"]: row for row in targets}
    for patch in patches:
        row = by_id.get(patch.get("target_id", ""))
        if not row:
            continue
        for key, value in patch.items():
            if key in TARGET_FIELDS:
                row[key] = str(value or "")


def download_pmc_targets(args: argparse.Namespace) -> None:
    targets = ensure_fields(read_csv(args.pmc_targets_path), TARGET_FIELDS)
    if args.limit > 0:
        targets = targets[: args.limit]
    pending = [target for target in targets if target.get("format") in format_aliases(args.download_formats)]
    patches: list[dict[str, str]] = []
    logs: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download_one, target, args) for target in pending]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"download-pmc:{args.workers}w"):
            patch, log = future.result()
            patches.append(patch)
            logs.append(log)
            if len(patches) >= args.save_every:
                apply_target_patches(targets, patches)
                write_csv(args.pmc_targets_path, targets, TARGET_FIELDS)
                append_csv(args.download_log_path, logs, DOWNLOAD_LOG_FIELDS)
                patches, logs = [], []
    if patches:
        apply_target_patches(targets, patches)
        append_csv(args.download_log_path, logs, DOWNLOAD_LOG_FIELDS)
    write_csv(args.pmc_targets_path, targets, TARGET_FIELDS)


def export_fallback(rows: list[dict[str, str]], args: argparse.Namespace) -> None:
    args.exports_dir_path.mkdir(parents=True, exist_ok=True)
    uncovered = [row for row in rows if row.get("pmc_oa_status") in {"not_in_pmc_oa", "no_pmcid"}]
    write_csv(args.fallback_uncovered_path, uncovered, MANIFEST_FIELDS)

    covered_pmcids = sorted({row["pmcid"] for row in rows if row.get("pmc_oa_status") in {"matched_xml", "matched_xml_pdf", "matched_pdf_only"} and row.get("pmcid")})
    args.pmcids_oa_export_path.write_text("\n".join(covered_pmcids) + ("\n" if covered_pmcids else ""), encoding="utf-8")

    uncovered_dois = sorted({row["doi"] for row in uncovered if row.get("doi")})
    args.dois_uncovered_export_path.write_text("\n".join(uncovered_dois) + ("\n" if uncovered_dois else ""), encoding="utf-8")


def summarize(manifest_rows: list[dict[str, str]], target_rows: list[dict[str, str]], pubget_available: bool) -> dict[str, Any]:
    return {
        "manifest_rows": len(manifest_rows),
        "with_pmid": sum(1 for row in manifest_rows if row.get("pmid")),
        "with_doi": sum(1 for row in manifest_rows if row.get("doi")),
        "with_pmcid": sum(1 for row in manifest_rows if row.get("pmcid")),
        "id_status": dict(Counter(row.get("id_status", "") for row in manifest_rows)),
        "pmc_oa_status": dict(Counter(row.get("pmc_oa_status", "") for row in manifest_rows)),
        "retracted_count": sum(1 for row in manifest_rows if row.get("pmc_oa_retracted") == "true"),
        "target_rows": len(target_rows),
        "target_format": dict(Counter(row.get("format", "") for row in target_rows)),
        "download_status": dict(Counter(row.get("download_status", "") for row in target_rows)),
        "download_success_format": dict(Counter(row.get("format", "") for row in target_rows if row.get("download_status") in DOWNLOAD_SUCCESS_STATUSES)),
        "fallback_rows": sum(1 for row in manifest_rows if row.get("pmc_oa_status") in {"not_in_pmc_oa", "no_pmcid"}),
        "pubget_available": pubget_available,
    }


def write_report(args: argparse.Namespace) -> dict[str, Any]:
    manifest_rows = ensure_fields(read_csv(args.manifest_path), MANIFEST_FIELDS)
    target_rows = ensure_fields(read_csv(args.pmc_targets_path), TARGET_FIELDS)
    summary = summarize(manifest_rows, target_rows, has_pubget())
    report_path = ROOT / "outputs" / "reports" / f"pmc_pipeline_summary_{now_stamp()}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report: {report_path}")
    return summary


def ensure_manifest(args: argparse.Namespace, create_from_input: bool) -> list[dict[str, str]]:
    if args.clean_rebuild:
        archive_existing([
            args.manifest_path,
            args.pmc_targets_path,
            args.download_log_path,
            args.filtered_id_map_path,
            args.filtered_oa_packages_path,
            args.filtered_pdf_packages_path,
            args.fallback_uncovered_path,
            args.pmcids_oa_export_path,
            args.dois_uncovered_export_path,
        ])
    if args.manifest_path.exists():
        rows = ensure_fields(read_csv(args.manifest_path), MANIFEST_FIELDS)
    elif create_from_input:
        rows = build_seed_rows(read_input(args.input_path))
    else:
        raise SystemExit(f"Manifest not found: {args.manifest_path}")
    if args.seed_manifest_path.exists() and args.seed_manifest_path != args.manifest_path:
        seed_rows = read_csv(args.seed_manifest_path)
        merged_count = merge_seed_manifest_rows(rows, seed_rows)
        if merged_count:
            print(f"seed-manifest: merged metadata into {merged_count} rows from {args.seed_manifest_path}")
    if args.limit > 0:
        rows = rows[: args.limit]
    write_csv(args.manifest_path, rows, MANIFEST_FIELDS)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PMC OA subset pipeline.")
    parser.add_argument("--input", default="data/input/all_unique_pmids.json")
    parser.add_argument("--manifest", default="data/pmc_manifest.csv")
    parser.add_argument("--seed-manifest", default="data/manifest.csv")
    parser.add_argument("--pmc-targets", default="data/pmc_targets.csv")
    parser.add_argument("--stage", choices=["resolve", "pmc-index", "pmc-match", "download-pmc", "export-fallback", "report", "all"], default="all")
    parser.add_argument("--pmc-backend", default="ftp-deprecated")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--exports-dir", default="data/exports")
    parser.add_argument("--download-dir", default="data/raw/pmc")
    parser.add_argument("--download-formats", default="xml,pdf")
    parser.add_argument("--email", default=os.getenv("NCBI_EMAIL", ""))
    parser.add_argument("--ncbi-api-key", default=os.getenv("NCBI_API_KEY", ""))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--refresh-pmc-index", action="store_true")
    parser.add_argument("--include-retracted", action="store_true")
    parser.add_argument("--dry-run-download", action="store_true")
    parser.add_argument("--clean-rebuild", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-limit-on-primary", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.input_path = Path(args.input)
    args.manifest_path = Path(args.manifest)
    args.seed_manifest_path = Path(args.seed_manifest)
    args.pmc_targets_path = Path(args.pmc_targets)
    args.cache_dir_path = Path(args.cache_dir)
    args.exports_dir_path = Path(args.exports_dir)
    args.download_dir_path = Path(args.download_dir)
    for attr in ("input_path", "manifest_path", "seed_manifest_path", "pmc_targets_path", "cache_dir_path", "exports_dir_path", "download_dir_path"):
        path = getattr(args, attr)
        if not path.is_absolute():
            setattr(args, attr, ROOT / path)

    args.filtered_id_map_path = args.cache_dir_path / "filtered_pmc_id_map.csv"
    args.filtered_oa_packages_path = args.cache_dir_path / "filtered_pmc_oa_packages.csv"
    args.filtered_pdf_packages_path = args.cache_dir_path / "filtered_pmc_pdf_packages.csv"
    args.raw_pmc_ids_cache_path = args.cache_dir_path / "PMC-ids.csv.gz"
    args.raw_oa_file_list_cache_path = args.cache_dir_path / "oa_file_list.csv"
    args.raw_pdf_file_list_cache_path = args.cache_dir_path / "oa_non_comm_use_pdf.csv"
    args.fallback_uncovered_path = args.exports_dir_path / "fallback_uncovered.csv"
    args.pmcids_oa_export_path = args.exports_dir_path / "pmcids_oa.txt"
    args.dois_uncovered_export_path = args.exports_dir_path / "dois_uncovered.txt"
    args.download_log_path = args.download_dir_path / "logs" / "download_results.csv"
    if args.limit > 0 and not args.allow_limit_on_primary:
        primary_manifest = ROOT / "data" / "pmc_manifest.csv"
        primary_targets = ROOT / "data" / "pmc_targets.csv"
        if args.manifest_path == primary_manifest or args.pmc_targets_path == primary_targets:
            raise SystemExit(
                "Refusing to use --limit with the primary PMC outputs. "
                "Use tmp paths such as outputs/tmp/... or pass --allow-limit-on-primary if you really want that."
            )
    return args


def main() -> None:
    args = parse_args()
    backend = get_backend(args.pmc_backend)

    rows: list[dict[str, str]] = []
    if args.stage in {"resolve", "all"}:
        rows = ensure_manifest(args, create_from_input=True)
        resolve_rows(rows, args, args.manifest_path)
        if args.stage == "resolve":
            return
    else:
        rows = ensure_manifest(args, create_from_input=False)

    if args.stage in {"pmc-index", "all"}:
        build_filtered_indices(rows, args, backend)
        if args.stage == "pmc-index":
            return

    if args.stage in {"pmc-match", "all"}:
        rows = ensure_fields(read_csv(args.manifest_path), MANIFEST_FIELDS)
        pmc_match_rows(rows, args, backend)
        if args.stage == "pmc-match":
            return

    if args.stage in {"download-pmc", "all"}:
        download_pmc_targets(args)
        if args.stage == "download-pmc":
            return

    if args.stage in {"export-fallback", "all"}:
        rows = ensure_fields(read_csv(args.manifest_path), MANIFEST_FIELDS)
        export_fallback(rows, args)
        if args.stage == "export-fallback":
            return

    if args.stage in {"report", "all"}:
        write_report(args)


if __name__ == "__main__":
    main()
