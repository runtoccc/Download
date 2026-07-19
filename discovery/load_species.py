from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import DEFAULT_ALIAS_PATHS, ROOT
from .utils import WarningLogger, normalize_whitespace


BULLET_PREFIX_RE = re.compile(r"^[\-\*\+]\s+")


def clean_species_name(value: object) -> str:
    text = normalize_whitespace(value)
    if not text:
        return ""
    return BULLET_PREFIX_RE.sub("", text).strip()


def load_species_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Species file not found: {path}")
    seen: set[str] = set()
    species_names: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        species = clean_species_name(line)
        if not species:
            continue
        if species in seen:
            continue
        seen.add(species)
        species_names.append(species)
    if not species_names:
        raise ValueError(f"No species names could be loaded from {path}")
    return species_names


def resolve_fishname_file(path: Path | None = None) -> Path:
    candidates = [path] if path is not None else []
    candidates.extend([ROOT / "fishname.txt", ROOT / "data" / "fishname.txt"])
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find fishname.txt or data/fishname.txt")


def load_taxid_map(path: Path | None, warning_logger: WarningLogger) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        warning_logger.warn(f"Expected JSON object in taxid file, got {type(payload).__name__}: {path}")
        return {}
    taxid_map: dict[str, str] = {}
    for raw_key, raw_value in payload.items():
        species = clean_species_name(raw_key)
        if not species:
            continue
        if isinstance(raw_value, dict):
            taxid = normalize_whitespace(raw_value.get("taxid", ""))
        else:
            taxid = normalize_whitespace(raw_value)
        taxid_map[species] = taxid
    return taxid_map


def load_local_alias_data(
    *,
    explicit_alias_path: Path | None,
    taxid_path: Path | None,
    warning_logger: WarningLogger,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for candidate in reversed(_alias_candidates(explicit_alias_path)):
        if not candidate.exists():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            warning_logger.warn(f"Could not parse alias file {candidate}: {exc}")
            continue
        if not isinstance(payload, dict):
            warning_logger.warn(f"Alias file must contain a JSON object: {candidate}")
            continue
        for raw_species, raw_entry in payload.items():
            species = clean_species_name(raw_species)
            if not species:
                continue
            merged_entry = merged.setdefault(species, {})
            if isinstance(raw_entry, dict):
                for key in (
                    "synonyms",
                    "historical_names",
                    "common_names",
                    "spelling_variants",
                    "abbreviations",
                    "risky_aliases",
                    "accepted_name",
                    "model_suggested_accepted_name",
                ):
                    if key in raw_entry:
                        merged_entry[key] = raw_entry[key]
                provenance = merged_entry.setdefault("provenance", [])
                provenance.append(str(candidate))
    if taxid_path is not None and taxid_path.exists():
        payload = json.loads(taxid_path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            for raw_species, raw_entry in payload.items():
                species = clean_species_name(raw_species)
                if not species or not isinstance(raw_entry, dict):
                    continue
                merged_entry = merged.setdefault(species, {})
                for key in (
                    "aliases",
                    "synonyms",
                    "historical_names",
                    "common_names",
                    "spelling_variants",
                    "abbreviations",
                    "risky_aliases",
                ):
                    if key in raw_entry and key not in merged_entry:
                        merged_entry[key] = raw_entry[key]
                provenance = merged_entry.setdefault("provenance", [])
                provenance.append(str(taxid_path))
    return merged


def _alias_candidates(explicit_alias_path: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if explicit_alias_path is not None:
        candidates.append(explicit_alias_path)
    for path in DEFAULT_ALIAS_PATHS:
        if path not in candidates:
            candidates.append(path)
    return candidates
