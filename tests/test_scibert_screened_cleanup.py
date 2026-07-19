from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from discovery.scibert_screened_cleanup import (
    RULE_CYPRINID_GENERIC_REVIEW,
    RULE_ELECTROPHORUS_BIOMED,
    RULE_ORYZIAS_NON_TARGET_HOST,
    RULE_SERIOLA_LALANDI,
    apply_cleanup,
)


def _row(*, species: str, title: str, decision: str = "review", source_record_id: str = "1", query_term: str = "") -> dict[str, str]:
    return {
        "source_record_id": source_record_id,
        "species": species,
        "title": title,
        "doi": "",
        "pmid": "",
        "source": "pubmed",
        "query_term": query_term or species,
        "relevant_score": "0.5",
        "decision": decision,
        "decision_source": "model",
        "hard_drop_reason": "",
    }


def _index(row: dict[str, str], abstract: str = "") -> dict[tuple[str, str, str], dict[str, str]]:
    return {
        (
            row["source_record_id"],
            row["title"].strip().lower(),
            row["species"].strip(),
        ): {
            "source_record_id": row["source_record_id"],
            "title": row["title"],
            "species": row["species"],
            "abstract": abstract,
            "query_term": row["query_term"],
        }
    }


def test_demotes_seriola_lalandi_cross_hit() -> None:
    row = _row(
        species="Seriola dumerili",
        title="Characterization of adaptive expression regulation of yellowtail kingfish (Seriola lalandi) leptin.",
    )
    cleaned_rows, audit_rows, summary = apply_cleanup([row], _index(row))
    assert cleaned_rows[0]["decision"] == "drop"
    assert cleaned_rows[0]["hard_drop_reason"] == RULE_SERIOLA_LALANDI
    assert audit_rows[0]["cleanup_reason"] == RULE_SERIOLA_LALANDI
    assert summary["demoted_row_count"] == 1


def test_demotes_oryzias_non_target_host() -> None:
    row = _row(
        species="Oryzias melastigma",
        title="Antimicrobial activity and immunomodulation of four novel cathelicidin genes isolated from the tiger frog.",
    )
    cleaned_rows, audit_rows, _ = apply_cleanup([row], _index(row))
    assert cleaned_rows[0]["decision"] == "drop"
    assert audit_rows[0]["cleanup_reason"] == RULE_ORYZIAS_NON_TARGET_HOST


def test_demotes_generic_cyprinid_microbiome_without_species_focus() -> None:
    row = _row(
        species="Labeo rohita",
        title="Shotgun metagenomics offers novel insights into taxonomic compositions and antibiotic resistance genes in fish gut microbiome.",
        decision="keep",
    )
    cleaned_rows, audit_rows, _ = apply_cleanup([row], _index(row))
    assert cleaned_rows[0]["decision"] == "drop"
    assert audit_rows[0]["cleanup_reason"] == RULE_CYPRINID_GENERIC_REVIEW


def test_keeps_species_focused_cyprinid_microbiome() -> None:
    row = _row(
        species="Labeo rohita",
        title="Gut microbiome modulation mediated by probiotics: Positive impact on growth and health status of Labeo rohita.",
        decision="keep",
    )
    cleaned_rows, audit_rows, _ = apply_cleanup([row], _index(row))
    assert cleaned_rows[0]["decision"] == "keep"
    assert audit_rows == []


def test_demotes_electrophorus_biomedical_system() -> None:
    row = _row(
        species="Electrophorus electricus",
        title="Molecular recognition by acetylcholinesterase at the peripheral anionic site.",
    )
    cleaned_rows, audit_rows, _ = apply_cleanup([row], _index(row))
    assert cleaned_rows[0]["decision"] == "drop"
    assert audit_rows[0]["cleanup_reason"] == RULE_ELECTROPHORUS_BIOMED
