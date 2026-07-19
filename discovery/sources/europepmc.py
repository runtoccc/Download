from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import requests

from ..config import (
    DEFAULT_BACKOFF_SECONDS,
    DEFAULT_EUROPE_PMC_PAGE_SIZE,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RATE_LIMIT_SECONDS_EUROPEPMC,
    DEFAULT_TIMEOUT_SECONDS,
    EUROPE_PMC_ARTICLE_BASE_URL,
    EUROPE_PMC_BASE_URL,
    EUROPE_PMC_SOURCE_NAME,
    HTTP_USER_AGENT,
)
from ..query_builder import build_source_query, is_exact_term_type, requires_context_guard
from ..record_models import SearchTerm, SourceRecord
from ..utils import (
    WarningLogger,
    atomic_write_text,
    ensure_directory,
    join_values,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_whitespace,
    stable_hash,
    utc_timestamp,
)
from .base import DiscoverySource


class EuropePMCSource(DiscoverySource):
    name = EUROPE_PMC_SOURCE_NAME

    def __init__(
        self,
        *,
        cache_dir: Path,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        page_size: int = DEFAULT_EUROPE_PMC_PAGE_SIZE,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.page_size = page_size
        self.min_interval_seconds = DEFAULT_RATE_LIMIT_SECONDS_EUROPEPMC
        self.cache_root = ensure_directory(cache_dir / self.name)
        self.search_cache_dir = ensure_directory(self.cache_root / "search")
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
            payload = self.search_query(query, warning_logger)
            result_list_payload = payload.get("resultList")
            if not isinstance(result_list_payload, dict):
                result_list_payload = {}
            results = result_list_payload.get("result", [])
            retrieved_at = utc_timestamp()
            for item in results:
                record = self.record_from_result(species_name, search_term, item, retrieved_at=retrieved_at)
                if record is not None:
                    records.append(record)
        return records

    def build_query(self, search_term: SearchTerm) -> str:
        if is_exact_term_type(search_term.term_type):
            return self._build_title_abstract_query(search_term.term)
        style = "guarded" if requires_context_guard(search_term.term_type) else "broad"
        term = build_source_query(search_term, style=style, source_name=self.name)
        if style == "guarded":
            return term
        return self._build_title_abstract_query(term)

    def search_query(self, query: str, warning_logger: WarningLogger) -> dict[str, Any]:
        result_list: list[dict[str, Any]] = []
        cursor_mark = "*"
        next_cursor_mark = "*"
        while True:
            params = {
                "query": query,
                "format": "json",
                "pageSize": str(self.page_size),
                "resultType": "core",
                "cursorMark": cursor_mark,
            }
            payload = self._request_json("search", params, warning_logger)
            result_list_payload = payload.get("resultList")
            if not isinstance(result_list_payload, dict):
                result_list_payload = {}
            page_results = result_list_payload.get("result", [])
            result_list.extend(page_results)
            next_cursor_mark = normalize_whitespace(payload.get("nextCursorMark", ""))
            if not page_results:
                break
            if not next_cursor_mark or next_cursor_mark == cursor_mark:
                break
            cursor_mark = next_cursor_mark
        return {"resultList": {"result": result_list}}

    def record_from_result(
        self,
        species_name: str,
        search_term: SearchTerm,
        item: dict[str, Any],
        *,
        retrieved_at: str,
    ) -> SourceRecord | None:
        source_record_id = normalize_whitespace(item.get("id")) or normalize_whitespace(item.get("pmid"))
        if not source_record_id:
            source_record_id = stable_hash({"source": self.name, "item": item})
        pmid = normalize_pmid(item.get("pmid"))
        pmcid = normalize_pmcid(item.get("pmcid"))
        if not pmcid and normalize_whitespace(item.get("source")).upper() == "PMC":
            pmcid = normalize_pmcid(item.get("id"))
        doi = normalize_doi(item.get("doi"))
        authors = self._authors_from_result(item)
        title = normalize_whitespace(item.get("title"))
        abstract = normalize_whitespace(item.get("abstractText"))
        journal_info = item.get("journalInfo")
        if not isinstance(journal_info, dict):
            journal_info = {}
        journal_info_journal = journal_info.get("journal")
        if not isinstance(journal_info_journal, dict):
            journal_info_journal = {}
        year = normalize_whitespace(item.get("pubYear")) or normalize_whitespace(journal_info.get("yearOfPublication"))
        journal = normalize_whitespace(item.get("journalTitle")) or normalize_whitespace(journal_info_journal.get("title"))
        article_source = normalize_whitespace(item.get("source")).upper() or "MED"
        url = f"{EUROPE_PMC_ARTICLE_BASE_URL}/{article_source}/{source_record_id}"
        return SourceRecord.from_hit(
            species=species_name,
            search_term=search_term,
            source=self.name,
            source_record_id=source_record_id,
            pmid=pmid,
            pmcid=pmcid,
            doi=doi,
            title=title,
            abstract=abstract,
            year=year,
            journal=journal,
            authors=authors,
            url=url,
            retrieved_at=retrieved_at,
        )

    def _authors_from_result(self, item: dict[str, Any]) -> str:
        author_list_container = item.get("authorList")
        if not isinstance(author_list_container, dict):
            author_list_container = {}
        author_list = author_list_container.get("author", [])
        authors = []
        for author in author_list:
            full_name = normalize_whitespace(author.get("fullName"))
            if full_name:
                authors.append(full_name)
        if authors:
            return join_values(authors)
        author_string = normalize_whitespace(item.get("authorString"))
        if not author_string:
            return ""
        chunks = [normalize_whitespace(part.rstrip(".")) for part in author_string.split(",")]
        return join_values(chunks)

    def _request_json(self, endpoint: str, params: dict[str, str], warning_logger: WarningLogger) -> dict[str, Any]:
        cache_path = self.search_cache_dir / f"{self._cache_key(endpoint, params)}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        text = self._perform_request(endpoint, params, warning_logger)
        atomic_write_text(cache_path, text, encoding="utf-8")
        return json.loads(text)

    def _perform_request(self, endpoint: str, params: dict[str, str], warning_logger: WarningLogger) -> str:
        url = f"{EUROPE_PMC_BASE_URL}/{endpoint}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._respect_rate_limit()
            try:
                response = self.session.get(url, params=params, timeout=self.timeout_seconds)
                response.raise_for_status()
                return response.text
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                sleep_seconds = (DEFAULT_BACKOFF_SECONDS * (2 ** (attempt - 1))) + random.uniform(0, 0.25)
                warning_logger.warn(
                    f"Europe PMC request failed for {endpoint} attempt {attempt}/{self.max_retries}: "
                    f"{exc}; retrying in {sleep_seconds:.2f}s"
                )
                time.sleep(sleep_seconds)
            finally:
                self._last_request_at = time.monotonic()
        raise RuntimeError(f"Europe PMC request failed for {endpoint}: {last_error}")

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _cache_key(self, endpoint: str, params: dict[str, str]) -> str:
        return stable_hash({"endpoint": endpoint, "params": params})

    def _build_title_abstract_query(self, term: str) -> str:
        normalized_term = normalize_whitespace(term)
        if not normalized_term:
            return ""
        return f'(TITLE:"{normalized_term}" OR ABSTRACT:"{normalized_term}")'
