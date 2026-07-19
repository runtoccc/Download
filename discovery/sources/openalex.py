from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import requests

from ..config import (
    DEFAULT_BACKOFF_SECONDS,
    DEFAULT_MAX_ELAPSED_SECONDS_OPENALEX,
    DEFAULT_MAX_RETRIES,
    DEFAULT_OPENALEX_PAGE_SIZE,
    DEFAULT_RATE_LIMIT_SECONDS_OPENALEX,
    DEFAULT_TIMEOUT_SECONDS,
    HTTP_USER_AGENT,
    OPENALEX_ARTICLE_BASE_URL,
    OPENALEX_BASE_URL,
    OPENALEX_SOURCE_NAME,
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
from .base import DiscoverySource, DiscoverySourceTimeoutError


class OpenAlexSource(DiscoverySource):
    name = OPENALEX_SOURCE_NAME

    def __init__(
        self,
        *,
        cache_dir: Path,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        page_size: int = DEFAULT_OPENALEX_PAGE_SIZE,
        max_elapsed_seconds: int = DEFAULT_MAX_ELAPSED_SECONDS_OPENALEX,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.page_size = page_size
        self.max_elapsed_seconds = max_elapsed_seconds
        self.min_interval_seconds = DEFAULT_RATE_LIMIT_SECONDS_OPENALEX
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
        started_at = time.monotonic()
        records: list[SourceRecord] = []
        for search_term in search_terms:
            if not search_term.enabled:
                continue
            self._ensure_within_time_budget(
                started_at,
                partial_records=records,
                species_name=species_name,
            )
            query = self.build_query(search_term)
            payload = self.search_query(
                query,
                warning_logger,
                started_at=started_at,
                partial_records=records,
                species_name=species_name,
            )
            results = payload.get("results", [])
            if not isinstance(results, list):
                results = []
            retrieved_at = utc_timestamp()
            for item in results:
                record = self.record_from_result(species_name, search_term, item, retrieved_at=retrieved_at)
                if record is not None:
                    records.append(record)
        return records

    def build_query(self, search_term: SearchTerm) -> str:
        style = "exact" if is_exact_term_type(search_term.term_type) else "guarded" if requires_context_guard(search_term.term_type) else "broad"
        return build_source_query(search_term, style=style, source_name=self.name)

    def search_query(
        self,
        query: str,
        warning_logger: WarningLogger,
        *,
        started_at: float,
        partial_records: Sequence[SourceRecord],
        species_name: str,
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        cursor = "*"
        while True:
            self._ensure_within_time_budget(
                started_at,
                partial_records=partial_records,
                species_name=species_name,
            )
            params = {
                "search": query,
                "per-page": str(self.page_size),
                "cursor": cursor,
                "select": "id,doi,display_name,publication_year,ids,primary_location,authorships,abstract_inverted_index",
            }
            payload = self._request_json("works", params, warning_logger)
            page_results = payload.get("results", [])
            if not isinstance(page_results, list):
                page_results = []
            results.extend(page_results)
            meta = payload.get("meta")
            if not isinstance(meta, dict):
                meta = {}
            next_cursor = normalize_whitespace(meta.get("next_cursor"))
            if not page_results or not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
        return {"results": results}

    def record_from_result(
        self,
        species_name: str,
        search_term: SearchTerm,
        item: dict[str, Any],
        *,
        retrieved_at: str,
    ) -> SourceRecord | None:
        source_record_id = normalize_whitespace(item.get("id"))
        if not source_record_id:
            source_record_id = stable_hash({"source": self.name, "item": item})
        ids = item.get("ids")
        if not isinstance(ids, dict):
            ids = {}
        doi = normalize_doi(item.get("doi") or ids.get("doi"))
        pmid = normalize_pmid(self._extract_id_value(ids.get("pmid")))
        pmcid = normalize_pmcid(self._extract_id_value(ids.get("pmcid") or ids.get("pmc")))
        title = normalize_whitespace(item.get("display_name"))
        abstract = self._abstract_from_result(item)
        year = normalize_whitespace(item.get("publication_year"))
        primary_location = item.get("primary_location")
        if not isinstance(primary_location, dict):
            primary_location = {}
        primary_source = primary_location.get("source")
        if not isinstance(primary_source, dict):
            primary_source = {}
        journal = normalize_whitespace(primary_source.get("display_name"))
        authors = self._authors_from_result(item)
        url = normalize_whitespace(primary_location.get("landing_page_url"))
        if not url and doi:
            url = f"https://doi.org/{doi}"
        if not url and source_record_id.startswith("https://openalex.org/"):
            url = source_record_id
        if not url and source_record_id.startswith("W"):
            url = f"{OPENALEX_ARTICLE_BASE_URL}/{source_record_id}"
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
        authors: list[str] = []
        authorships = item.get("authorships", [])
        if not isinstance(authorships, list):
            authorships = []
        for authorship in authorships:
            if not isinstance(authorship, dict):
                continue
            raw_name = normalize_whitespace(authorship.get("raw_author_name"))
            author = authorship.get("author")
            if not isinstance(author, dict):
                author = {}
            display_name = normalize_whitespace(author.get("display_name"))
            if raw_name:
                authors.append(raw_name)
            elif display_name:
                authors.append(display_name)
        return join_values(authors)

    def _abstract_from_result(self, item: dict[str, Any]) -> str:
        inverted = item.get("abstract_inverted_index")
        if not isinstance(inverted, dict):
            return ""
        ordered: dict[int, str] = {}
        for token, positions in inverted.items():
            if not isinstance(positions, list):
                continue
            for position in positions:
                if isinstance(position, int):
                    ordered[position] = token
        return normalize_whitespace(" ".join(value for _, value in sorted(ordered.items())))

    def _extract_id_value(self, value: object) -> str:
        text = normalize_whitespace(value)
        if not text:
            return ""
        if text.startswith("https://"):
            return text.rstrip("/").rsplit("/", 1)[-1]
        return text

    def _request_json(self, endpoint: str, params: dict[str, str], warning_logger: WarningLogger) -> dict[str, Any]:
        cache_path = self.search_cache_dir / f"{self._cache_key(endpoint, params)}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        text = self._perform_request(endpoint, params, warning_logger)
        atomic_write_text(cache_path, text, encoding="utf-8")
        return json.loads(text)

    def _perform_request(self, endpoint: str, params: dict[str, str], warning_logger: WarningLogger) -> str:
        url = f"{OPENALEX_BASE_URL}/{endpoint}"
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
                    f"OpenAlex request failed for {endpoint} attempt {attempt}/{self.max_retries}: "
                    f"{exc}; retrying in {sleep_seconds:.2f}s"
                )
                time.sleep(sleep_seconds)
            finally:
                self._last_request_at = time.monotonic()
        raise RuntimeError(f"OpenAlex request failed for {endpoint}: {last_error}")

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _ensure_within_time_budget(
        self,
        started_at: float,
        *,
        partial_records: Sequence[SourceRecord],
        species_name: str,
    ) -> None:
        if self.max_elapsed_seconds <= 0:
            return
        elapsed = time.monotonic() - started_at
        if elapsed <= self.max_elapsed_seconds:
            return
        raise DiscoverySourceTimeoutError(
            f"OpenAlex source timed out for {species_name} after {int(elapsed)}s "
            f"(budget={self.max_elapsed_seconds}s); skipping remaining OpenAlex queries.",
            partial_records=partial_records,
        )

    def _cache_key(self, endpoint: str, params: dict[str, str]) -> str:
        return stable_hash({"endpoint": endpoint, "params": params})
