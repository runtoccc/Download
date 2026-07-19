from __future__ import annotations

import json
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import requests

from ..config import (
    DEFAULT_BACKOFF_SECONDS,
    DEFAULT_EFETCH_BATCH_SIZE,
    DEFAULT_ESEARCH_RETMAX,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RATE_LIMIT_SECONDS_WITH_API_KEY,
    DEFAULT_RATE_LIMIT_SECONDS_WITHOUT_API_KEY,
    DEFAULT_TIMEOUT_SECONDS,
    HTTP_USER_AGENT,
    NCBI_EUTILS_BASE_URL,
    PUBMED_ARTICLE_BASE_URL,
    PUBMED_SOURCE_NAME,
)
from ..query_builder import build_source_query, is_exact_term_type, requires_context_guard
from ..record_models import SearchTerm, SourceRecord
from ..utils import (
    WarningLogger,
    atomic_write_text,
    chunked,
    dedupe_preserve_order,
    ensure_directory,
    extract_year,
    join_values,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_whitespace,
    stable_hash,
    utc_timestamp,
)
from .base import DiscoverySource


class PubMedSource(DiscoverySource):
    name = PUBMED_SOURCE_NAME

    def __init__(
        self,
        *,
        email: str = "",
        api_key: str = "",
        cache_dir: Path,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        esearch_retmax: int = DEFAULT_ESEARCH_RETMAX,
        efetch_batch_size: int = DEFAULT_EFETCH_BATCH_SIZE,
    ) -> None:
        self.email = normalize_whitespace(email)
        self.api_key = normalize_whitespace(api_key)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.esearch_retmax = esearch_retmax
        self.efetch_batch_size = efetch_batch_size
        self.min_interval_seconds = (
            DEFAULT_RATE_LIMIT_SECONDS_WITH_API_KEY if self.api_key else DEFAULT_RATE_LIMIT_SECONDS_WITHOUT_API_KEY
        )
        self.cache_root = ensure_directory(cache_dir / self.name)
        self.esearch_cache_dir = ensure_directory(self.cache_root / "esearch")
        self.efetch_cache_dir = ensure_directory(self.cache_root / "efetch")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": HTTP_USER_AGENT})
        self._last_request_at = 0.0

    def discover_species(
        self,
        species_name: str,
        search_terms: Sequence[SearchTerm],
        warning_logger: WarningLogger,
    ) -> list[SourceRecord]:
        records: list[SourceRecord] = []
        for search_term in search_terms:
            if not search_term.enabled:
                continue
            query = self.build_query(search_term)
            pmids = self.search_query(query, warning_logger)
            metadata = self.fetch_metadata(pmids, warning_logger)
            retrieved_at = utc_timestamp()
            for pmid in pmids:
                meta = metadata.get(pmid, {})
                records.append(
                    SourceRecord.from_hit(
                        species=species_name,
                        search_term=search_term,
                        source=self.name,
                        source_record_id=pmid or stable_hash({"species": species_name, "query": query}),
                        pmid=pmid,
                        pmcid=meta.get("pmcid", ""),
                        doi=meta.get("doi", ""),
                        title=meta.get("title", ""),
                        abstract=meta.get("abstract", ""),
                        year=meta.get("year", ""),
                        journal=meta.get("journal", ""),
                        authors=meta.get("authors", ""),
                        url=self.landing_page_for_pmid(pmid),
                        retrieved_at=retrieved_at,
                    )
                )
        return records

    def build_query(self, search_term: SearchTerm) -> str:
        if is_exact_term_type(search_term.term_type):
            return self._build_title_abstract_query(search_term.term)
        style = "guarded" if requires_context_guard(search_term.term_type) else "broad"
        term = build_source_query(search_term, style=style, source_name=self.name)
        if style == "guarded":
            return term
        return self._build_title_abstract_query(term)

    def landing_page_for_pmid(self, pmid: str) -> str:
        return f"{PUBMED_ARTICLE_BASE_URL}/{pmid}/" if pmid else ""

    def fetch_metadata(self, pmids: Sequence[str], warning_logger: WarningLogger) -> dict[str, dict[str, str]]:
        wanted = [normalize_pmid(pmid) for pmid in pmids if normalize_pmid(pmid)]
        metadata: dict[str, dict[str, str]] = {}
        if not wanted:
            return metadata
        batches = list(chunked(wanted, self.efetch_batch_size))
        for batch in batches:
            metadata.update(self._fetch_metadata_chunk(batch, warning_logger))
        return metadata

    def search_query(self, query: str, warning_logger: WarningLogger) -> list[str]:
        base_params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
        }
        first_payload = self._request_json(
            "esearch.fcgi",
            {**base_params, "retstart": "0", "retmax": str(self.esearch_retmax)},
            self.esearch_cache_dir,
            warning_logger,
        )
        result = first_payload.get("esearchresult", {})
        error_message = normalize_whitespace(result.get("ERROR"))
        if error_message:
            warning_logger.warn(f"PubMed esearch error for query {query!r}: {error_message}")
            return []
        total_count = int(result.get("count", "0") or 0)
        if total_count > 9999:
            warning_logger.warn(f"PubMed query exceeded 9999 results and will be split by publication year: {query}")
            return self._search_query_by_year_windows(query, warning_logger)
        return self._collect_esearch_ids(
            base_params=base_params,
            first_payload=first_payload,
            total_count=total_count,
            warning_logger=warning_logger,
        )

    def _fetch_metadata_chunk(self, pmids: Sequence[str], warning_logger: WarningLogger) -> dict[str, dict[str, str]]:
        if not pmids:
            return {}
        try:
            xml_text = self._request_text(
                "efetch.fcgi",
                {"db": "pubmed", "retmode": "xml", "id": ",".join(pmids)},
                self.efetch_cache_dir,
                warning_logger,
            )
            return self._parse_efetch_xml(xml_text, pmids, warning_logger)
        except Exception as exc:
            if len(pmids) <= 1:
                warning_logger.warn(f"Unable to fetch PubMed metadata for PMID {pmids[0]}: {exc}")
                return {}
            midpoint = len(pmids) // 2
            merged = self._fetch_metadata_chunk(pmids[:midpoint], warning_logger)
            merged.update(self._fetch_metadata_chunk(pmids[midpoint:], warning_logger))
            return merged

    def _parse_efetch_xml(
        self,
        xml_text: str,
        expected_pmids: Sequence[str],
        warning_logger: WarningLogger,
    ) -> dict[str, dict[str, str]]:
        root = ET.fromstring(xml_text)
        metadata: dict[str, dict[str, str]] = {}
        for article in root.findall(".//PubmedArticle"):
            pmid = normalize_pmid(article.findtext("./MedlineCitation/PMID"))
            if not pmid:
                continue

            title_node = article.find("./MedlineCitation/Article/ArticleTitle")
            title = normalize_whitespace("".join(title_node.itertext())) if title_node is not None else ""

            abstract_parts: list[str] = []
            for abstract_node in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
                label = normalize_whitespace(abstract_node.attrib.get("Label", ""))
                text = normalize_whitespace("".join(abstract_node.itertext()))
                if not text:
                    continue
                abstract_parts.append(f"{label}: {text}" if label else text)

            authors: list[str] = []
            for author in article.findall("./MedlineCitation/Article/AuthorList/Author"):
                collective = normalize_whitespace(author.findtext("./CollectiveName"))
                if collective:
                    authors.append(collective)
                    continue
                last_name = normalize_whitespace(author.findtext("./LastName"))
                fore_name = normalize_whitespace(author.findtext("./ForeName"))
                initials = normalize_whitespace(author.findtext("./Initials"))
                if fore_name and last_name:
                    authors.append(f"{fore_name} {last_name}")
                elif initials and last_name:
                    authors.append(f"{initials} {last_name}")
                elif last_name:
                    authors.append(last_name)

            journal = normalize_whitespace(article.findtext("./MedlineCitation/Article/Journal/Title"))
            pmcid = ""
            doi = ""
            for article_id in article.findall("./PubmedData/ArticleIdList/ArticleId"):
                id_type = normalize_whitespace(article_id.attrib.get("IdType", "")).lower()
                text = normalize_whitespace(article_id.text)
                if id_type == "pmc" and not pmcid:
                    pmcid = normalize_pmcid(text)
                elif id_type == "doi" and not doi:
                    doi = normalize_doi(text)

            metadata[pmid] = {
                "pmid": pmid,
                "pmcid": pmcid,
                "doi": doi,
                "title": title,
                "abstract": normalize_whitespace(" ".join(abstract_parts)),
                "journal": journal,
                "year": self._extract_article_year(article),
                "authors": join_values(authors),
            }

        missing = [pmid for pmid in expected_pmids if pmid not in metadata]
        if missing:
            warning_logger.warn(f"PubMed metadata missing for {len(missing)} PMID(s) in one efetch batch.")
        return metadata

    def _search_query_by_year_windows(self, query: str, warning_logger: WarningLogger) -> list[str]:
        current_year = datetime.utcnow().year
        return self._search_query_year_range(query, 1900, current_year, warning_logger)

    def _search_query_year_range(
        self,
        query: str,
        start_year: int,
        end_year: int,
        warning_logger: WarningLogger,
    ) -> list[str]:
        if start_year > end_year:
            return []
        base_params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "datetype": "pdat",
            "mindate": str(start_year),
            "maxdate": str(end_year),
        }
        first_payload = self._request_json(
            "esearch.fcgi",
            {**base_params, "retstart": "0", "retmax": str(self.esearch_retmax)},
            self.esearch_cache_dir,
            warning_logger,
        )
        result = first_payload.get("esearchresult", {})
        error_message = normalize_whitespace(result.get("ERROR"))
        if error_message:
            warning_logger.warn(
                f"PubMed esearch year-range error for query {query!r} years {start_year}-{end_year}: {error_message}"
            )
            return []
        total_count = int(result.get("count", "0") or 0)
        if total_count == 0:
            return []
        if total_count <= 9999:
            return self._collect_esearch_ids(
                base_params=base_params,
                first_payload=first_payload,
                total_count=total_count,
                warning_logger=warning_logger,
            )
        if start_year >= end_year:
            warning_logger.warn(
                f"PubMed query still exceeded 9999 results in single-year window {start_year}; results may be truncated."
            )
            return self._collect_esearch_ids(
                base_params=base_params,
                first_payload=first_payload,
                total_count=9999,
                warning_logger=warning_logger,
            )
        midpoint = (start_year + end_year) // 2
        left = self._search_query_year_range(query, start_year, midpoint, warning_logger)
        right = self._search_query_year_range(query, midpoint + 1, end_year, warning_logger)
        return dedupe_preserve_order(left + right)

    def _collect_esearch_ids(
        self,
        *,
        base_params: dict[str, str],
        first_payload: dict[str, Any],
        total_count: int,
        warning_logger: WarningLogger,
    ) -> list[str]:
        collected: list[str] = []
        retstart = 0
        payload = first_payload
        while retstart < total_count:
            result = payload.get("esearchresult", {})
            error_message = normalize_whitespace(result.get("ERROR"))
            if error_message:
                warning_logger.warn(f"PubMed esearch paging error: {error_message}")
                break
            ids = [normalize_pmid(item) for item in result.get("idlist", []) if normalize_pmid(item)]
            collected.extend(ids)
            if not ids:
                break
            retstart += len(ids)
            if retstart >= total_count:
                break
            payload = self._request_json(
                "esearch.fcgi",
                {**base_params, "retstart": str(retstart), "retmax": str(self.esearch_retmax)},
                self.esearch_cache_dir,
                warning_logger,
            )
        return dedupe_preserve_order(collected)

    def _extract_article_year(self, article: ET.Element) -> str:
        paths = [
            "./MedlineCitation/Article/Journal/JournalIssue/PubDate/Year",
            "./MedlineCitation/Article/ArticleDate/Year",
            "./PubmedData/History/PubMedPubDate[@PubStatus='pubmed']/Year",
            "./PubmedData/History/PubMedPubDate/Year",
        ]
        for path in paths:
            year = extract_year(article.findtext(path))
            if year:
                return year
        medline_date = article.findtext("./MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate")
        return extract_year(medline_date)

    def _request_json(
        self,
        endpoint: str,
        params: dict[str, str],
        cache_dir: Path,
        warning_logger: WarningLogger,
    ) -> dict[str, Any]:
        cache_path = cache_dir / f"{self._cache_key(endpoint, params)}.json"
        if cache_path.exists():
            try:
                return self._safe_json_loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                warning_logger.warn(f"Corrupt cached JSON removed and will be refetched: {cache_path}")
                cache_path.unlink(missing_ok=True)
        text = self._perform_request(endpoint, params, warning_logger)
        atomic_write_text(cache_path, text, encoding="utf-8")
        return self._safe_json_loads(text)

    def _request_text(
        self,
        endpoint: str,
        params: dict[str, str],
        cache_dir: Path,
        warning_logger: WarningLogger,
    ) -> str:
        cache_path = cache_dir / f"{self._cache_key(endpoint, params)}.xml"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
        text = self._perform_request(endpoint, params, warning_logger)
        atomic_write_text(cache_path, text, encoding="utf-8")
        return text

    def _perform_request(self, endpoint: str, params: dict[str, str], warning_logger: WarningLogger) -> str:
        url = f"{NCBI_EUTILS_BASE_URL}/{endpoint}"
        request_params = dict(params)
        if self.email:
            request_params["email"] = self.email
        if self.api_key:
            request_params["api_key"] = self.api_key

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._respect_rate_limit()
            try:
                response = self.session.get(url, params=request_params, timeout=self.timeout_seconds)
                response.raise_for_status()
                return response.text
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                sleep_seconds = (DEFAULT_BACKOFF_SECONDS * (2 ** (attempt - 1))) + random.uniform(0, 0.25)
                warning_logger.warn(
                    f"PubMed request failed for {endpoint} attempt {attempt}/{self.max_retries}: "
                    f"{exc}; retrying in {sleep_seconds:.2f}s"
                )
                time.sleep(sleep_seconds)
            finally:
                self._last_request_at = time.monotonic()
        raise RuntimeError(f"PubMed request failed for {endpoint}: {last_error}")

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _cache_key(self, endpoint: str, params: dict[str, str]) -> str:
        cacheable = {key: value for key, value in params.items() if key not in {"email", "api_key"}}
        return stable_hash({"endpoint": endpoint, "params": cacheable})

    def _safe_json_loads(self, text: str) -> dict[str, Any]:
        sanitized = re.sub(r"[\x00-\x1f]", " ", text)
        return json.loads(sanitized)

    def _build_title_abstract_query(self, term: str) -> str:
        normalized_term = normalize_whitespace(term)
        return f'"{normalized_term}"[Title/Abstract]' if normalized_term else ""
