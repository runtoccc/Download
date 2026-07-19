from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from .config import (
    AMBIGUOUS_ALIAS_TERMS,
    BLOCKED_ALIAS_TERMS,
    EXACT_TERM_TYPES,
    GENERATED_ALIASES_PATH,
    MARKET_NAME_TOKENS,
)
from .record_models import SearchTerm
from .utils import dedupe_preserve_order, normalize_whitespace

SHORT_ABBREVIATION_RE = re.compile(r"^[A-Z]\.\s*[A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+)?$")
SCIENTIFIC_NAME_RE = re.compile(r"^[A-Z][a-z]+(?:\s+[a-z][a-z\-]+){1,2}$")
SCIENTIFIC_NAME_LOWER_RE = re.compile(r"^[a-z]+(?:\s+[a-z][a-z\-]+){1,2}$")
GENUS_ABBREVIATION_RE = re.compile(r"^[A-Z]\.$")
RISK_LEVEL_LOW = "low"
RISK_LEVEL_MEDIUM = "medium"
RISK_LEVEL_HIGH = "high"


def build_alias_bundle(species_name: str, local_alias_data: dict[str, Any] | None = None) -> dict[str, Any]:
    species_name = normalize_whitespace(species_name)
    raw_container = local_alias_data or {}
    raw = raw_container.get(species_name, raw_container) if isinstance(raw_container, dict) else {}
    model_suggested_accepted_name = normalize_whitespace(
        raw.get("model_suggested_accepted_name", "") or raw.get("accepted_name", "")
    )
    bundle = {
        "accepted_name": species_name,
        "model_suggested_accepted_name": model_suggested_accepted_name,
        "synonyms": _normalize_alias_list(raw.get("synonyms") or raw.get("aliases")),
        "historical_names": _normalize_alias_list(raw.get("historical_names")),
        "common_names": _normalize_alias_list(raw.get("common_names")),
        "spelling_variants": _normalize_alias_list(raw.get("spelling_variants")),
        "abbreviations": _normalize_alias_list(raw.get("abbreviations") or raw.get("risky_aliases")),
        "provenance": dedupe_preserve_order([normalize_whitespace(item) for item in raw.get("provenance", [])]),
        "filter_notes": [],
    }
    normalized_lists: dict[str, list[str]] = {}
    filter_notes: list[str] = []
    for key, alias_kind in (
        ("synonyms", "synonym"),
        ("historical_names", "historical_name"),
        ("common_names", "common_name"),
        ("spelling_variants", "spelling_variant"),
        ("abbreviations", "abbreviation"),
    ):
        filtered, notes = _filter_aliases(bundle[key], alias_kind=alias_kind)
        normalized_lists[key] = filtered
        filter_notes.extend(notes)
    bundle.update(normalized_lists)
    bundle["filter_notes"] = filter_notes
    return bundle


def build_search_terms(alias_bundle: dict[str, Any]) -> list[SearchTerm]:
    accepted_name = normalize_whitespace(alias_bundle.get("accepted_name", ""))
    model_suggested_accepted_name = normalize_whitespace(alias_bundle.get("model_suggested_accepted_name", ""))
    provenance = [normalize_whitespace(item) for item in alias_bundle.get("provenance", []) if normalize_whitespace(item)]
    alias_origin = _infer_alias_origin(provenance)
    context_terms = _build_context_terms(alias_bundle)
    terms: list[SearchTerm] = []
    reliable_scientific_names = _build_reliable_scientific_names(alias_bundle)

    if accepted_name:
        terms.append(
            SearchTerm(
                term=accepted_name,
                term_type="accepted_scientific_name",
                origin="input_species",
                alias_type="accepted_scientific_name",
                enabled=True,
                disabled_reason="",
                risk_level=RISK_LEVEL_LOW,
            )
        )
    if model_suggested_accepted_name and model_suggested_accepted_name.casefold() != accepted_name.casefold():
        terms.append(
            SearchTerm(
                term=model_suggested_accepted_name,
                term_type="accepted_scientific_name",
                origin=alias_origin,
                alias_type="accepted_scientific_name",
                enabled=True,
                disabled_reason="",
                risk_level=RISK_LEVEL_LOW,
            )
        )

    for key, term_type in (
        ("synonyms", "synonym"),
        ("historical_names", "historical_name"),
        ("common_names", "common_name"),
        ("spelling_variants", "spelling_variant"),
        ("abbreviations", "abbreviation"),
    ):
        for term in alias_bundle.get(key, []):
            risk_level, enabled, disabled_reason = classify_search_term(
                term=term,
                alias_type=term_type,
                accepted_name=accepted_name,
                reliable_scientific_names=reliable_scientific_names,
            )
            terms.append(
                SearchTerm(
                    term=term,
                    term_type=term_type,
                    origin=alias_origin,
                    alias_type=term_type,
                    enabled=enabled,
                    disabled_reason=disabled_reason,
                    risk_level=risk_level,
                    context_terms=tuple(context_terms) if requires_context_guard(term_type) else (),
                )
            )

    for term in _build_synthetic_abbreviations(alias_bundle):
        risk_level, enabled, disabled_reason = classify_search_term(
            term=term,
            alias_type="abbreviation",
            accepted_name=accepted_name,
            reliable_scientific_names=reliable_scientific_names,
        )
        terms.append(
            SearchTerm(
                term=term,
                term_type="abbreviation",
                origin="rule_generated",
                alias_type="abbreviation",
                enabled=enabled,
                disabled_reason=disabled_reason,
                risk_level=risk_level,
                context_terms=tuple(context_terms),
            )
        )

    return _dedupe_terms(terms)


def build_source_query(term: SearchTerm, *, style: str, source_name: str) -> str:
    if style == "exact":
        return f'"{term.term}"'
    if style == "guarded":
        return _build_guarded_query(term, source_name=source_name)
    return term.term


def is_exact_term_type(term_type: str) -> bool:
    return normalize_whitespace(term_type) in EXACT_TERM_TYPES


def requires_context_guard(term_type: str) -> bool:
    return normalize_whitespace(term_type) in {"common_name", "spelling_variant", "abbreviation"}


def _normalize_alias_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []

    seen: set[str] = set()
    normalized: list[str] = []
    for item in items:
        text = normalize_whitespace(item)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def _filter_aliases(values: list[str], *, alias_kind: str) -> tuple[list[str], list[str]]:
    filtered: list[str] = []
    notes: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = normalize_whitespace(value)
        if not normalized:
            continue
        lowered = normalized.casefold()
        if lowered in BLOCKED_ALIAS_TERMS:
            notes.append(f"filtered_{alias_kind}_blocked_term:{normalized}")
            continue
        if _is_family_only(normalized):
            notes.append(f"filtered_{alias_kind}_family_only:{normalized}")
            continue
        if _is_genus_only(normalized):
            notes.append(f"filtered_{alias_kind}_genus_only:{normalized}")
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        filtered.append(normalized)
    return filtered, notes


def _dedupe_terms(terms: list[SearchTerm]) -> list[SearchTerm]:
    output: list[SearchTerm] = []
    seen: set[str] = set()
    for term in terms:
        normalized_term = normalize_whitespace(term.term)
        if not normalized_term:
            continue
        key = normalized_term.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(
            SearchTerm(
                term=normalized_term,
                term_type=term.term_type,
                origin=term.origin,
                alias_type=term.alias_type,
                enabled=term.enabled,
                disabled_reason=term.disabled_reason,
                risk_level=term.risk_level,
                context_terms=tuple(term.context_terms),
            )
        )
    return output


def _infer_alias_origin(provenance: list[str]) -> str:
    for path in provenance:
        if normalize_whitespace(path).endswith(str(GENERATED_ALIASES_PATH.name)):
            return "deepseek_generated"
    if provenance:
        return "local_alias_data"
    return "fallback"


def _is_family_only(value: str) -> bool:
    return value.casefold().endswith("idae") and " " not in value.strip()


def _is_genus_only(value: str) -> bool:
    tokens = value.split()
    return len(tokens) == 1


def _build_context_terms(alias_bundle: dict[str, Any]) -> list[str]:
    context_terms = ["fish", "catfish", "species"]
    scientific_candidates = [
        normalize_whitespace(alias_bundle.get("accepted_name", "")),
        normalize_whitespace(alias_bundle.get("model_suggested_accepted_name", "")),
    ]
    for key in ("synonyms", "historical_names"):
        scientific_candidates.extend(
            normalize_whitespace(value) for value in alias_bundle.get(key, []) if normalize_whitespace(value)
        )
    for candidate in scientific_candidates:
        genus = _extract_genus(candidate)
        if genus:
            context_terms.append(genus)
    return dedupe_preserve_order(context_terms)


def _build_synthetic_abbreviations(alias_bundle: dict[str, Any]) -> list[str]:
    candidates = [
        normalize_whitespace(alias_bundle.get("accepted_name", "")),
        normalize_whitespace(alias_bundle.get("model_suggested_accepted_name", "")),
    ]
    for key in ("synonyms", "historical_names"):
        candidates.extend(normalize_whitespace(value) for value in alias_bundle.get(key, []) if normalize_whitespace(value))
    abbreviations = []
    for candidate in candidates:
        abbreviation = _to_scientific_abbreviation(candidate)
        if abbreviation:
            abbreviations.append(abbreviation)
    return dedupe_preserve_order(abbreviations)


def _extract_genus(value: str) -> str:
    tokens = normalize_whitespace(value).split()
    if len(tokens) >= 2 and tokens[0].isalpha():
        return tokens[0]
    return ""


def _to_scientific_abbreviation(value: str) -> str:
    normalized = normalize_whitespace(value)
    if not _looks_like_complete_scientific_name(normalized):
        return ""
    tokens = normalized.split()
    genus = tokens[0]
    if len(genus) < 2:
        return ""
    return f"{genus[0]}. {' '.join(tokens[1:])}"


def _build_guarded_query(term: SearchTerm, *, source_name: str) -> str:
    context_terms = [normalize_whitespace(value) for value in term.context_terms if normalize_whitespace(value)]
    if not context_terms:
        return term.term
    if source_name == "pubmed":
        left = f'"{term.term}"[Title/Abstract]'
        right = " OR ".join(f'"{value}"[Title/Abstract]' for value in context_terms)
        return f"({left}) AND ({right})"
    if source_name == "europepmc":
        left = f'(TITLE:"{term.term}" OR ABSTRACT:"{term.term}")'
        right = " OR ".join(f'(TITLE:"{value}" OR ABSTRACT:"{value}")' for value in context_terms)
        return f"({left}) AND ({right})"
    left = f'"{term.term}"'
    right = " OR ".join(context_terms)
    return f"({left} AND ({right}))"


def classify_search_term(
    *,
    term: str,
    alias_type: str,
    accepted_name: str,
    reliable_scientific_names: list[str],
) -> tuple[str, bool, str]:
    normalized_term = normalize_whitespace(term)
    normalized_alias_type = normalize_whitespace(alias_type)
    if normalized_alias_type in {"accepted_scientific_name", "synonym", "historical_name"}:
        if not _looks_like_complete_scientific_name(normalized_term):
            return (RISK_LEVEL_HIGH, False, "disabled_non_scientific_alias")
        if _is_short_abbreviation(normalized_term):
            return (RISK_LEVEL_HIGH, False, "disabled_short_abbreviation")
        if _is_low_risk_scientific_variant(normalized_term, accepted_name=accepted_name, reliable_scientific_names=reliable_scientific_names):
            return (RISK_LEVEL_LOW, True, "")
        return (RISK_LEVEL_MEDIUM, True, "")

    if normalized_alias_type == "spelling_variant":
        if _is_short_abbreviation(normalized_term):
            return (RISK_LEVEL_HIGH, False, "disabled_short_abbreviation")
        if _is_low_risk_scientific_variant(normalized_term, accepted_name=accepted_name, reliable_scientific_names=reliable_scientific_names):
            return (RISK_LEVEL_LOW, True, "")
        return (RISK_LEVEL_HIGH, False, "disabled_high_risk_spelling_variant")

    if normalized_alias_type == "abbreviation":
        return (RISK_LEVEL_HIGH, False, "disabled_abbreviation")

    if normalized_alias_type == "common_name":
        if _is_ambiguous_common_name(normalized_term):
            return (RISK_LEVEL_HIGH, False, "disabled_ambiguous_common_name")
        return (RISK_LEVEL_MEDIUM, False, "disabled_common_name_default")

    return (RISK_LEVEL_HIGH, False, "disabled_unknown_alias_type")


def _build_reliable_scientific_names(alias_bundle: dict[str, Any]) -> list[str]:
    scientific_names = [
        normalize_whitespace(alias_bundle.get("accepted_name", "")),
        normalize_whitespace(alias_bundle.get("model_suggested_accepted_name", "")),
    ]
    for key in ("synonyms", "historical_names"):
        scientific_names.extend(normalize_whitespace(value) for value in alias_bundle.get(key, []) if normalize_whitespace(value))
    return dedupe_preserve_order([value for value in scientific_names if _looks_like_complete_scientific_name(value)])


def _is_short_abbreviation(value: str) -> bool:
    normalized = normalize_whitespace(value)
    return bool(SHORT_ABBREVIATION_RE.match(normalized) or GENUS_ABBREVIATION_RE.match(normalized))


def _looks_like_complete_scientific_name(value: str) -> bool:
    normalized = normalize_whitespace(value)
    return bool(SCIENTIFIC_NAME_RE.match(normalized) or SCIENTIFIC_NAME_LOWER_RE.match(normalized))


def _is_low_risk_scientific_variant(
    value: str,
    *,
    accepted_name: str,
    reliable_scientific_names: list[str],
) -> bool:
    normalized = normalize_whitespace(value)
    if not _looks_like_complete_scientific_name(normalized):
        return False
    if normalize_whitespace(normalized).casefold() == normalize_whitespace(accepted_name).casefold():
        return True
    genus = _extract_genus(normalized).casefold()
    accepted_genus = _extract_genus(accepted_name).casefold()
    if genus and accepted_genus and genus == accepted_genus:
        return True
    for candidate in reliable_scientific_names:
        if SequenceMatcher(None, normalized.casefold(), candidate.casefold()).ratio() >= 0.9:
            return True
    return False


def _is_ambiguous_common_name(value: str) -> bool:
    normalized = normalize_whitespace(value)
    lowered = normalized.casefold()
    if lowered in AMBIGUOUS_ALIAS_TERMS:
        return True
    if _is_short_abbreviation(normalized):
        return True
    tokens = [token for token in re.split(r"[\s\-]+", lowered) if token]
    if not tokens:
        return True
    if any(token in MARKET_NAME_TOKENS for token in tokens):
        return True
    if lowered in BLOCKED_ALIAS_TERMS:
        return True
    return False
