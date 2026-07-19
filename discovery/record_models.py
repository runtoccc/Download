from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .utils import dedupe_preserve_order, normalize_whitespace


@dataclass(frozen=True, slots=True)
class SearchTerm:
    term: str
    term_type: str
    origin: str
    alias_type: str
    enabled: bool
    disabled_reason: str
    risk_level: str
    context_terms: tuple[str, ...] = ()

    def to_row(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "term_type": self.term_type,
            "origin": self.origin,
            "alias_type": self.alias_type,
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason,
            "risk_level": self.risk_level,
        }


@dataclass(slots=True)
class SourceRecord:
    species: str
    query_terms: list[str]
    sources: list[str]
    source_record_ids: list[str]
    pmid: str = ""
    pmcid: str = ""
    doi: str = ""
    title: str = ""
    abstract: str = ""
    year: str = ""
    journal: str = ""
    authors: str = ""
    url: str = ""
    retrieved_at: str = ""
    openalex_match_strength: str = ""
    query_term_details: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_hit(
        cls,
        *,
        species: str,
        search_term: SearchTerm,
        source: str,
        source_record_id: str,
        pmid: str = "",
        pmcid: str = "",
        doi: str = "",
        title: str = "",
        abstract: str = "",
        year: str = "",
        journal: str = "",
        authors: str = "",
        url: str = "",
        retrieved_at: str = "",
        openalex_match_strength: str = "",
    ) -> "SourceRecord":
        normalized_query_term = normalize_whitespace(search_term.term)
        normalized_source = normalize_whitespace(source)
        normalized_source_record_id = normalize_whitespace(source_record_id)
        return cls(
            species=species,
            query_terms=[normalized_query_term] if normalized_query_term else [],
            sources=[normalized_source] if normalized_source else [],
            source_record_ids=[normalized_source_record_id] if normalized_source_record_id else [],
            pmid=normalize_whitespace(pmid),
            pmcid=normalize_whitespace(pmcid),
            doi=normalize_whitespace(doi),
            title=normalize_whitespace(title),
            abstract=normalize_whitespace(abstract),
            year=normalize_whitespace(year),
            journal=normalize_whitespace(journal),
            authors=normalize_whitespace(authors),
            url=normalize_whitespace(url),
            retrieved_at=normalize_whitespace(retrieved_at),
            openalex_match_strength=normalize_whitespace(openalex_match_strength),
            query_term_details=[
                build_query_term_detail(
                    species=species,
                    search_term=search_term,
                    source=normalized_source,
                    source_record_id=normalized_source_record_id,
                )
            ]
            if normalized_query_term
            else [],
        )

    def add_provenance(
        self,
        *,
        query_term: str,
        source: str,
        source_record_id: str,
        query_term_detail: dict[str, Any] | None = None,
    ) -> None:
        normalized_query_term = normalize_whitespace(query_term)
        normalized_source = normalize_whitespace(source)
        normalized_source_record_id = normalize_whitespace(source_record_id)
        if normalized_query_term:
            self.query_terms = dedupe_preserve_order(list(self.query_terms) + [normalized_query_term])
        if normalized_source:
            self.sources = dedupe_preserve_order(list(self.sources) + [normalized_source])
        if normalized_source_record_id:
            self.source_record_ids = dedupe_preserve_order(
                list(self.source_record_ids) + [normalized_source_record_id]
            )
        if query_term_detail:
            self.query_term_details = dedupe_query_term_details(list(self.query_term_details) + [query_term_detail])

    def to_row(self) -> dict[str, str]:
        return {
            "species": self.species,
            "query_term": ";".join(self.query_terms),
            "query_term_details": json.dumps(dedupe_query_term_details(self.query_term_details), ensure_ascii=False, sort_keys=True),
            "source": ";".join(self.sources),
            "source_record_id": ";".join(self.source_record_ids),
            "pmid": self.pmid,
            "pmcid": self.pmcid,
            "doi": self.doi,
            "title": self.title,
            "abstract": self.abstract,
            "year": self.year,
            "journal": self.journal,
            "authors": self.authors,
            "url": self.url,
            "retrieved_at": self.retrieved_at,
            "openalex_match_strength": self.openalex_match_strength,
        }


def build_query_term_detail(
    *,
    species: str,
    search_term: SearchTerm,
    source: str,
    source_record_id: str,
) -> dict[str, Any]:
    return {
        "species": normalize_whitespace(species),
        "query_term": normalize_whitespace(search_term.term),
        "alias_type": normalize_whitespace(search_term.alias_type or search_term.term_type),
        "enabled": bool(search_term.enabled),
        "disabled_reason": normalize_whitespace(search_term.disabled_reason),
        "risk_level": normalize_whitespace(search_term.risk_level),
        "source": normalize_whitespace(source),
        "source_record_id": normalize_whitespace(source_record_id),
    }


def dedupe_query_term_details(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for detail in details:
        normalized = normalize_query_term_detail(detail)
        key = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        output.append(normalized)
    return output


def normalize_query_term_detail(detail: dict[str, Any]) -> dict[str, Any]:
    return {
        "species": normalize_whitespace(detail.get("species", "")),
        "query_term": normalize_whitespace(detail.get("query_term", "")),
        "alias_type": normalize_whitespace(detail.get("alias_type", "")),
        "enabled": bool(detail.get("enabled", False)),
        "disabled_reason": normalize_whitespace(detail.get("disabled_reason", "")),
        "risk_level": normalize_whitespace(detail.get("risk_level", "")),
        "source": normalize_whitespace(detail.get("source", "")),
        "source_record_id": normalize_whitespace(detail.get("source_record_id", "")),
    }
