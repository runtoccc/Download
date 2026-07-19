from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import DEFAULT_DISCOVERY_ROOT_DIR
from .utils import (
    atomic_write_csv_rows,
    atomic_write_text,
    dedupe_preserve_order,
    ensure_directory,
    normalize_doi,
    normalize_pmid,
    normalize_title,
    normalize_whitespace,
)


DEFAULT_SAMPLE_SIZE = 1500
DEFAULT_SAMPLE_SEED = 20260530
DEFAULT_CORE_RATIO = 0.60
DEFAULT_NOISE_RATIO = 0.20
DEFAULT_TAIL_RATIO = 0.20
CORE_SPECIES_CAP = 5
NOISE_SPECIES_CAP = 3
TAIL_SPECIES_CAP = 1
ANNOTATION_FIELDS = [
    "annotation_id",
    "species",
    "title",
    "abstract",
    "doi",
    "pmid",
    "source",
    "query_term",
    "label",
    "note",
]
NOISE_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"technical report",
        r"final report",
        r"proceedings",
        r"conference",
        r"catalog(?:ue)?",
        r"bibliograph",
        r"case report",
        r"fish communities",
        r"survey",
        r"status report",
    ]
]
SOURCE_PROFILES = [
    "pubmed_only",
    "europepmc_only",
    "pubmed_europepmc",
    "openalex_involved",
    "openalex_only",
]
FREQUENCY_BUCKETS = ["head", "mid", "tail"]
DEFAULT_INPUT_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "scibert_primary.jsonl"
DEFAULT_OUTPUT_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "annotation_sample.csv"
DEFAULT_GUIDE_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "annotation_guide.md"


@dataclass(slots=True)
class AnnotationCandidate:
    sample_key: str
    species: str
    species_key: str
    title: str
    abstract: str
    doi: str
    pmid: str
    source_list: list[str]
    source: str
    query_term: str
    journal: str
    year: str
    text: str
    source_profile: str
    frequency_bucket: str = ""
    noise_flags: tuple[str, ...] = ()

    def to_annotation_row(self, annotation_id: str) -> dict[str, str]:
        return {
            "annotation_id": annotation_id,
            "species": self.species,
            "title": self.title,
            "abstract": self.abstract,
            "doi": self.doi,
            "pmid": self.pmid,
            "source": self.source,
            "query_term": self.query_term,
            "label": "",
            "note": "",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an annotation sample from scibert_primary.jsonl")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Path to scibert_primary.jsonl")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Path to annotation_sample.csv")
    parser.add_argument("--guide", default=str(DEFAULT_GUIDE_PATH), help="Path to annotation_guide.md")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    return parser.parse_args()


def build_annotation_sample(
    input_path: Path,
    output_path: Path,
    guide_path: Path,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> dict[str, Any]:
    candidates = _load_candidates(input_path)
    stats, candidates = _assign_distribution_features(candidates)
    sample = _sample_candidates(candidates, sample_size=sample_size, seed=seed)
    annotation_rows = [
        candidate.to_annotation_row(f"ANN{index:06d}") for index, candidate in enumerate(sample, start=1)
    ]

    ensure_directory(output_path.parent)
    ensure_directory(guide_path.parent)
    atomic_write_csv_rows(output_path, annotation_rows, ANNOTATION_FIELDS)
    atomic_write_text(guide_path, _build_annotation_guide(), encoding="utf-8-sig")

    sample_source_counts = Counter(candidate.source_profile for candidate in sample)
    sample_bucket_counts = Counter(candidate.frequency_bucket for candidate in sample)
    covered_species = {
        bucket: len({candidate.species_key for candidate in sample if candidate.frequency_bucket == bucket})
        for bucket in FREQUENCY_BUCKETS
    }
    sample_noise_count = sum(1 for candidate in sample if candidate.noise_flags)

    stats.update(
        {
            "sample_count": len(sample),
            "source_profile_counts": dict(sample_source_counts),
            "frequency_bucket_counts": dict(sample_bucket_counts),
            "noise_sample_count": sample_noise_count,
            "head_mid_tail_covered_species_count": covered_species,
        }
    )
    return {
        "annotation_sample": output_path,
        "annotation_guide": guide_path,
        "stats": stats,
    }


def _load_candidates(input_path: Path) -> list[AnnotationCandidate]:
    candidates: list[AnnotationCandidate] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                continue
            source_list = _extract_source_list(metadata)
            species = normalize_whitespace(metadata.get("species", ""))
            species_key = _extract_species_key(species)
            title = normalize_whitespace(metadata.get("title", ""))
            abstract = normalize_whitespace(metadata.get("abstract", ""))
            doi = normalize_doi(metadata.get("doi", ""))
            pmid = normalize_pmid(metadata.get("pmid", ""))
            query_term = normalize_whitespace(metadata.get("query_term", ""))
            journal = normalize_whitespace(metadata.get("journal", ""))
            year = normalize_whitespace(metadata.get("year", ""))
            text = normalize_whitespace(payload.get("text", "")) or normalize_whitespace(f"{title}\n\n{abstract}")
            sample_key = _build_sample_key(doi=doi, pmid=pmid, title=title, year=year, text=text)
            source_profile = _source_profile(source_list)
            noise_flags = tuple(_detect_noise_flags(title=title, journal=journal, source_profile=source_profile))
            candidates.append(
                AnnotationCandidate(
                    sample_key=sample_key,
                    species=species,
                    species_key=species_key,
                    title=title,
                    abstract=abstract,
                    doi=doi,
                    pmid=pmid,
                    source_list=source_list,
                    source=";".join(source_list),
                    query_term=query_term,
                    journal=journal,
                    year=year,
                    text=text,
                    source_profile=source_profile,
                    noise_flags=noise_flags,
                )
            )
    return candidates


def _assign_distribution_features(candidates: list[AnnotationCandidate]) -> tuple[dict[str, Any], list[AnnotationCandidate]]:
    species_counts = Counter(candidate.species_key for candidate in candidates if candidate.species_key)
    ranked_species = [species for species, _ in species_counts.most_common()]
    head_species = set(ranked_species[:20])
    mid_species = set(ranked_species[20:200])

    input_source_counts = Counter(candidate.source_profile for candidate in candidates)
    openalex_only_count = input_source_counts.get("openalex_only", 0)
    for candidate in candidates:
        if candidate.species_key in head_species:
            candidate.frequency_bucket = "head"
        elif candidate.species_key in mid_species:
            candidate.frequency_bucket = "mid"
        else:
            candidate.frequency_bucket = "tail"

    stats = {
        "input_count": len(candidates),
        "unique_species_key_count": len(species_counts),
        "input_source_profile_counts": dict(input_source_counts),
        "openalex_only_count": openalex_only_count,
    }
    return stats, candidates


def _sample_candidates(
    candidates: list[AnnotationCandidate],
    *,
    sample_size: int,
    seed: int,
) -> list[AnnotationCandidate]:
    rng = random.Random(seed)
    core_target, noise_target, tail_target = _component_targets(sample_size)

    selected_keys: set[str] = set()
    selected: list[AnnotationCandidate] = []

    core_candidates = list(candidates)
    group_to_candidates: dict[tuple[str, str], list[AnnotationCandidate]] = defaultdict(list)
    for candidate in core_candidates:
        group_to_candidates[(candidate.source_profile, candidate.frequency_bucket)].append(candidate)
    capacities = {group: len(items) for group, items in group_to_candidates.items()}
    core_quotas = _allocate_group_quotas(core_target, capacities, minimum_per_group=10)
    core_species_counts: Counter[str] = Counter()
    for group, target in core_quotas.items():
        picked = _pick_candidates(
            group_to_candidates[group],
            target=target,
            rng=rng,
            selected_keys=selected_keys,
            species_counts=core_species_counts,
            species_cap=CORE_SPECIES_CAP,
        )
        selected.extend(picked)
    if len(selected) < core_target:
        selected.extend(
            _fill_remainder(
                core_candidates,
                target=core_target - len(selected),
                rng=rng,
                selected_keys=selected_keys,
                species_counts=core_species_counts,
                preferred_cap=CORE_SPECIES_CAP * 2,
            )
        )

    noise_candidates = [candidate for candidate in candidates if candidate.noise_flags]
    noise_candidates.sort(key=_noise_priority)
    noise_species_counts: Counter[str] = Counter()
    noise_selected = _pick_candidates(
        noise_candidates,
        target=noise_target,
        rng=rng,
        selected_keys=selected_keys,
        species_counts=noise_species_counts,
        species_cap=NOISE_SPECIES_CAP,
    )
    selected.extend(noise_selected)
    if len(noise_selected) < noise_target:
        selected.extend(
            _fill_remainder(
                noise_candidates,
                target=noise_target - len(noise_selected),
                rng=rng,
                selected_keys=selected_keys,
                species_counts=noise_species_counts,
                preferred_cap=NOISE_SPECIES_CAP * 2,
            )
        )

    tail_species_counts: Counter[str] = Counter()
    tail_candidates = [candidate for candidate in candidates if candidate.frequency_bucket == "tail"]
    fallback_tail_candidates = tail_candidates or [candidate for candidate in candidates if candidate.frequency_bucket == "mid"]
    if not fallback_tail_candidates:
        fallback_tail_candidates = list(candidates)
    tail_selected = _pick_candidates(
        fallback_tail_candidates,
        target=tail_target,
        rng=rng,
        selected_keys=selected_keys,
        species_counts=tail_species_counts,
        species_cap=TAIL_SPECIES_CAP,
        unique_species_first=True,
    )
    selected.extend(tail_selected)
    if len(tail_selected) < tail_target:
        selected.extend(
            _fill_remainder(
                fallback_tail_candidates,
                target=tail_target - len(tail_selected),
                rng=rng,
                selected_keys=selected_keys,
                species_counts=tail_species_counts,
                preferred_cap=TAIL_SPECIES_CAP * 2,
                unique_species_first=True,
            )
        )

    if len(selected) < sample_size:
        selected.extend(
            _fill_remainder(
                candidates,
                target=sample_size - len(selected),
                rng=rng,
                selected_keys=selected_keys,
                species_counts=Counter(),
                preferred_cap=None,
            )
        )

    final_sample = list(selected[:sample_size])
    rng.shuffle(final_sample)
    return final_sample


def _component_targets(sample_size: int) -> tuple[int, int, int]:
    core = int(sample_size * DEFAULT_CORE_RATIO)
    noise = int(sample_size * DEFAULT_NOISE_RATIO)
    tail = sample_size - core - noise
    return core, noise, tail


def _allocate_group_quotas(
    target: int,
    capacities: dict[tuple[str, str], int],
    *,
    minimum_per_group: int,
) -> dict[tuple[str, str], int]:
    non_empty = {group: capacity for group, capacity in capacities.items() if capacity > 0}
    if not non_empty or target <= 0:
        return {group: 0 for group in capacities}

    quotas = {group: 0 for group in capacities}
    groups = list(non_empty)
    if target >= minimum_per_group * len(groups):
        for group in groups:
            quotas[group] = min(minimum_per_group, non_empty[group])
    remaining = target - sum(quotas.values())
    if remaining <= 0:
        return quotas

    residual_capacities = {group: non_empty[group] - quotas[group] for group in groups}
    total_residual = sum(max(value, 0) for value in residual_capacities.values())
    if total_residual <= 0:
        return quotas

    fractional: list[tuple[float, tuple[str, str]]] = []
    for group in groups:
        residual = max(residual_capacities[group], 0)
        if residual <= 0:
            continue
        exact = remaining * residual / total_residual
        addition = min(residual, math.floor(exact))
        quotas[group] += addition
        fractional.append((exact - math.floor(exact), group))
    remaining = target - sum(quotas.values())
    for _, group in sorted(fractional, reverse=True):
        if remaining <= 0:
            break
        if quotas[group] >= non_empty[group]:
            continue
        quotas[group] += 1
        remaining -= 1
    if remaining > 0:
        for group in sorted(groups):
            while remaining > 0 and quotas[group] < non_empty[group]:
                quotas[group] += 1
                remaining -= 1
    return quotas


def _pick_candidates(
    candidates: list[AnnotationCandidate],
    *,
    target: int,
    rng: random.Random,
    selected_keys: set[str],
    species_counts: Counter[str],
    species_cap: int | None,
    unique_species_first: bool = False,
) -> list[AnnotationCandidate]:
    if target <= 0:
        return []
    pool = list(candidates)
    rng.shuffle(pool)
    picked: list[AnnotationCandidate] = []
    seen_species_in_round: set[str] = set()
    if unique_species_first:
        for candidate in pool:
            if len(picked) >= target:
                break
            if candidate.sample_key in selected_keys:
                continue
            if not candidate.species_key or candidate.species_key in seen_species_in_round:
                continue
            if species_cap is not None and species_counts[candidate.species_key] >= species_cap:
                continue
            picked.append(candidate)
            selected_keys.add(candidate.sample_key)
            species_counts[candidate.species_key] += 1
            seen_species_in_round.add(candidate.species_key)
    for candidate in pool:
        if len(picked) >= target:
            break
        if candidate.sample_key in selected_keys:
            continue
        if species_cap is not None and species_counts[candidate.species_key] >= species_cap:
            continue
        picked.append(candidate)
        selected_keys.add(candidate.sample_key)
        species_counts[candidate.species_key] += 1
    return picked


def _fill_remainder(
    candidates: list[AnnotationCandidate],
    *,
    target: int,
    rng: random.Random,
    selected_keys: set[str],
    species_counts: Counter[str],
    preferred_cap: int | None,
    unique_species_first: bool = False,
) -> list[AnnotationCandidate]:
    if target <= 0:
        return []
    preferred = _pick_candidates(
        candidates,
        target=target,
        rng=rng,
        selected_keys=selected_keys,
        species_counts=species_counts,
        species_cap=preferred_cap,
        unique_species_first=unique_species_first,
    )
    if len(preferred) >= target:
        return preferred
    relaxed = _pick_candidates(
        candidates,
        target=target - len(preferred),
        rng=rng,
        selected_keys=selected_keys,
        species_counts=species_counts,
        species_cap=None,
        unique_species_first=False,
    )
    return preferred + relaxed


def _extract_source_list(metadata: dict[str, Any]) -> list[str]:
    raw_sources = metadata.get("sources")
    if isinstance(raw_sources, list):
        values: list[str] = []
        for item in raw_sources:
            values.extend(_split_source_text(item))
        return dedupe_preserve_order(values)
    if raw_sources:
        return dedupe_preserve_order(_split_source_text(raw_sources))
    raw_source = metadata.get("source")
    return dedupe_preserve_order(_split_source_text(raw_source))


def _split_source_text(value: object) -> list[str]:
    text = str(value or "")
    return [normalize_whitespace(part) for part in text.split(";") if normalize_whitespace(part)]


def _extract_species_key(species: str) -> str:
    for part in species.split(";"):
        normalized = normalize_whitespace(part)
        if normalized:
            return normalized
    return ""


def _build_sample_key(*, doi: str, pmid: str, title: str, year: str, text: str) -> str:
    if doi:
        return f"doi:{doi}"
    if pmid:
        return f"pmid:{pmid}"
    normalized_title = normalize_title(title)
    if normalized_title:
        return f"title_year:{normalized_title}|{normalize_whitespace(year)}"
    return "text_hash:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_profile(source_list: list[str]) -> str:
    normalized = set(source_list)
    if normalized == {"pubmed"}:
        return "pubmed_only"
    if normalized == {"europepmc"}:
        return "europepmc_only"
    if normalized == {"openalex"}:
        return "openalex_only"
    if "openalex" in normalized:
        return "openalex_involved"
    if normalized == {"pubmed", "europepmc"}:
        return "pubmed_europepmc"
    return "pubmed_europepmc"


def _detect_noise_flags(*, title: str, journal: str, source_profile: str) -> Iterable[str]:
    if source_profile == "openalex_only":
        yield "openalex_only"
    combined = f"{title} {journal}".strip()
    for pattern in NOISE_PATTERNS:
        if pattern.search(combined):
            yield pattern.pattern


def _noise_priority(candidate: AnnotationCandidate) -> tuple[int, int, str]:
    if candidate.source_profile == "openalex_only":
        priority = 0
    elif candidate.source_profile == "openalex_involved":
        priority = 1
    else:
        priority = 2
    return (priority, -len(candidate.noise_flags), candidate.sample_key)


def _build_annotation_guide() -> str:
    return """# Annotation Guide

## Goal
本轮标注的目标，是训练一个“鱼类文献相关性分类器”。
你需要判断一篇文献是否把 `species` 字段中的目标鱼种作为真正研究对象。

## Labels
- `1`: 物种直接相关。标题或摘要表明，该目标鱼种是核心研究对象，主题可能是生理、生态、疾病、毒理、繁殖、遗传、养殖、行为等。
- `0`: 不相关。只是顺带提到该鱼种，或主题明显是其他物种、人类病例、泛环境调查、技术报告、综述目录等。
- `unsure`: 无法稳定判断，或摘要信息不足。

## How To Judge Direct Relevance
- 看 `title` 和 `abstract` 是否把目标鱼种作为实验对象、观察对象或主要讨论对象。
- 如果文献主要研究别的物种，只是在背景、对比或群落列表里提到目标鱼种，标 `0`。
- 如果文献研究多个物种，但目标鱼种是明确研究对象之一，且摘要中有实际结果、方法或讨论，通常标 `1`。

## Multi-Species `species`
- `species` 字段里如果有多个目标物种，仍按这条记录整体判断。
- 只要标题/摘要显示其中列出的目标鱼种之一是明确研究对象，可以考虑标 `1`。
- 如果多个目标物种都只是顺带出现，标 `0`。

## Background Mention Only
- 只在背景介绍、文献综述、流域群落描述、病例来源说明里提到该鱼种，不算直接相关，标 `0`。

## Note Field
- `note` 用来记录边界样本原因，例如：
  - `background mention only`
  - `main subject is another species`
  - `multi-species but includes target experiments`
  - `insufficient abstract`
  - `possible OpenAlex noise`

## Common Pitfalls
- common name 命中，但摘要主体其实是别的鱼或别的动物。
- 标题像 `report`、`proceedings`、`catalogue`、`bibliography`，常见为噪声。
- 人类病例或细菌病例文献，只是背景里提到鱼类来源，不算目标鱼种直接相关。
- 群落学、流域调查、渔业资源报告里提到很多鱼种，不等于每个鱼种都应标 `1`。
- 多物种论文不能只看 `species` 列，必须结合 `title` 和 `abstract` 判断。
"""


def format_terminal_stats(stats: dict[str, Any]) -> list[str]:
    return [
        f"input_count: {stats['input_count']}",
        f"sample_count: {stats['sample_count']}",
        f"unique_species_key_count: {stats['unique_species_key_count']}",
        "source_profile_counts: " + json.dumps(stats["source_profile_counts"], ensure_ascii=False, sort_keys=True),
        "frequency_bucket_counts: " + json.dumps(stats["frequency_bucket_counts"], ensure_ascii=False, sort_keys=True),
        f"noise_sample_count: {stats['noise_sample_count']}",
        f"openalex_only_count: {stats['openalex_only_count']}",
        "head_mid_tail_covered_species_count: "
        + json.dumps(stats["head_mid_tail_covered_species_count"], ensure_ascii=False, sort_keys=True),
    ]
