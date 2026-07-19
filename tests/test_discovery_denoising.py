from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from discovery.load_species import load_local_alias_data
from discovery.query_builder import build_alias_bundle, build_search_terms
from discovery.record_models import SearchTerm, SourceRecord
from discovery.scibert_export import (
    DROP_ABBREVIATION_ONLY,
    DROP_AMBIGUOUS_ALIAS,
    KEEP_EXACT_SCIENTIFIC_NAME,
    _evaluate_rule_filter,
)
from discovery.sources.europepmc import EuropePMCSource
from discovery.sources.pubmed import PubMedSource
from discovery.utils import WarningLogger


def _load_alias_data() -> dict[str, dict[str, object]]:
    root = Path(__file__).resolve().parents[1]
    warning_logger = WarningLogger(root / "outputs" / "tmp" / "test_warnings.log", reset=True)
    return load_local_alias_data(
        explicit_alias_path=None,
        taxid_path=root / "fish_taxid_dict.json",
        warning_logger=warning_logger,
    )


def test_build_search_terms_marks_high_risk_aliases_disabled() -> None:
    alias_data = _load_alias_data()

    poecilia_terms = {
        term.term: term
        for term in build_search_terms(build_alias_bundle("Poecilia mexicana", alias_data))
    }
    assert poecilia_terms["Mollienesia mexicana"].enabled is True
    assert poecilia_terms["Mollienesia mexicana"].alias_type == "synonym"
    assert poecilia_terms["P. mexicana"].enabled is False
    assert poecilia_terms["P. mexicana"].disabled_reason == "disabled_abbreviation"
    assert poecilia_terms["P. mexicana"].risk_level == "high"

    abbreviation_terms = {
        term.term: term
        for term in build_search_terms(build_alias_bundle("Astatotilapia calliptera", alias_data))
    }
    assert abbreviation_terms["A. calliptera"].enabled is False
    assert abbreviation_terms["A. calliptera"].disabled_reason == "disabled_abbreviation"
    assert abbreviation_terms["A. calliptera"].risk_level == "high"

    bass_terms = {
        term.term: term
        for term in build_search_terms(build_alias_bundle("Centropristis striata", alias_data))
    }
    assert bass_terms["sea bass"].enabled is False
    assert bass_terms["sea bass"].disabled_reason == "disabled_ambiguous_common_name"

    cod_terms = {
        term.term: term
        for term in build_search_terms(build_alias_bundle("Anoplopoma fimbria", alias_data))
    }
    assert cod_terms["Alaska cod"].enabled is False
    assert cod_terms["Alaska cod"].disabled_reason == "disabled_ambiguous_common_name"


def test_pubmed_and_europepmc_use_strict_title_abstract_queries(tmp_path: Path) -> None:
    search_term = SearchTerm(
        term="Poecilia mexicana",
        term_type="accepted_scientific_name",
        origin="input_species",
        alias_type="accepted_scientific_name",
        enabled=True,
        disabled_reason="",
        risk_level="low",
    )
    pubmed_source = PubMedSource(cache_dir=tmp_path)
    europepmc_source = EuropePMCSource(cache_dir=tmp_path)

    pubmed_query = pubmed_source.build_query(search_term)
    europepmc_query = europepmc_source.build_query(search_term)

    assert "[Title/Abstract]" in pubmed_query
    assert "[All Fields]" not in pubmed_query
    assert 'TITLE:"Poecilia mexicana"' in europepmc_query
    assert 'ABSTRACT:"Poecilia mexicana"' in europepmc_query


def test_source_record_serializes_query_term_details() -> None:
    search_term = SearchTerm(
        term="Poecilia mexicana",
        term_type="accepted_scientific_name",
        origin="input_species",
        alias_type="accepted_scientific_name",
        enabled=True,
        disabled_reason="",
        risk_level="low",
    )
    record = SourceRecord.from_hit(
        species="Poecilia mexicana",
        search_term=search_term,
        source="pubmed",
        source_record_id="123",
        pmid="123",
        title="Poecilia mexicana and cave adaptation",
    )

    details = json.loads(record.to_row()["query_term_details"])
    assert details[0]["alias_type"] == "accepted_scientific_name"
    assert details[0]["enabled"] is True
    assert details[0]["risk_level"] == "low"


def test_rule_filter_keeps_exact_scientific_name_and_drops_ambiguous_alias() -> None:
    species_profiles = {
        "Poecilia mexicana": {
            "accepted_names": {"poecilia mexicana"},
            "reliable_names": {"poecilia mexicana", "mollienesia mexicana"},
            "high_risk_terms": {"p. mexicana"},
        },
        "Dicentrarchus labrax": {
            "accepted_names": {"dicentrarchus labrax"},
            "reliable_names": {"dicentrarchus labrax"},
            "high_risk_terms": {"sea bass"},
        },
    }
    keep_row = {
        "species": "Poecilia mexicana",
        "query_term": "P. mexicana",
        "query_term_details": [
            {
                "species": "Poecilia mexicana",
                "query_term": "P. mexicana",
                "alias_type": "abbreviation",
                "enabled": False,
                "disabled_reason": "disabled_abbreviation",
                "risk_level": "high",
                "source": "europepmc",
                "source_record_id": "1",
            }
        ],
        "title": "Poecilia mexicana in cave adaptation",
        "abstract": "",
        "source": "europepmc",
        "source_record_id": "1",
    }
    drop_row = {
        "species": "Dicentrarchus labrax",
        "query_term": "Sea bass",
        "query_term_details": [
            {
                "species": "Dicentrarchus labrax",
                "query_term": "Sea bass",
                "alias_type": "common_name",
                "enabled": False,
                "disabled_reason": "disabled_ambiguous_common_name",
                "risk_level": "high",
                "source": "europepmc",
                "source_record_id": "2",
            }
        ],
        "title": "Fish swimbladder development in marine juveniles",
        "abstract": "",
        "source": "europepmc",
        "source_record_id": "2",
    }

    keep, keep_reason, keep_drops = _evaluate_rule_filter(keep_row, species_profiles)
    drop, drop_reason, drop_drops = _evaluate_rule_filter(drop_row, species_profiles)

    assert keep is True
    assert keep_reason == KEEP_EXACT_SCIENTIFIC_NAME
    assert keep_drops == []
    assert drop is False
    assert drop_reason == ""
    assert drop_drops[0]["drop_reason"] == DROP_AMBIGUOUS_ALIAS

    abbrev_drop_row = {
        "species": "Poecilia mexicana",
        "query_term": "P. mexicana",
        "query_term_details": [
            {
                "species": "Poecilia mexicana",
                "query_term": "P. mexicana",
                "alias_type": "abbreviation",
                "enabled": False,
                "disabled_reason": "disabled_abbreviation",
                "risk_level": "high",
                "source": "europepmc",
                "source_record_id": "3",
            }
        ],
        "title": "History influences signal recognition",
        "abstract": "Study on túngara frogs.",
        "source": "europepmc",
        "source_record_id": "3",
    }
    drop, _, drop_drops = _evaluate_rule_filter(abbrev_drop_row, species_profiles)
    assert drop is False
    assert drop_drops[0]["drop_reason"] == DROP_ABBREVIATION_ONLY
