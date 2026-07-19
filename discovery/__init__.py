from __future__ import annotations

__all__ = [
    "generate_species_aliases",
    "run_metadata_candidate_discovery",
]


def __getattr__(name: str):
    if name == "generate_species_aliases":
        from .deepseek_aliases import generate_species_aliases

        return generate_species_aliases
    if name == "run_metadata_candidate_discovery":
        from .pubmed_discovery import run_metadata_candidate_discovery

        return run_metadata_candidate_discovery
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
