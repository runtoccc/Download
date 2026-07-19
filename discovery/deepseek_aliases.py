from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Sequence

import requests

from .config import DEESEEK_CONFIG_LOCAL_FILENAME, GENERATED_ALIASES_PATH
from .query_builder import build_alias_bundle
from .utils import WarningLogger, atomic_write_json, normalize_whitespace, read_json_if_exists, utc_timestamp


def resolve_deepseek_config_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    return GENERATED_ALIASES_PATH.parent / DEESEEK_CONFIG_LOCAL_FILENAME


def load_deepseek_config(path: Path | None = None) -> dict[str, Any]:
    config_path = resolve_deepseek_config_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"DeepSeek config file not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def deepseek_config_available(path: Path | None = None) -> bool:
    return resolve_deepseek_config_path(path).exists()


def generate_species_aliases(
    *,
    species_names: Sequence[str],
    config_path: Path | None = None,
    output_path: Path | None = None,
    force: bool = False,
    warning_logger: WarningLogger | None = None,
) -> Path:
    logger = warning_logger
    config = load_deepseek_config(config_path)
    alias_path = output_path or GENERATED_ALIASES_PATH
    existing_payload = read_json_if_exists(alias_path)
    payload = existing_payload if isinstance(existing_payload, dict) else {}

    session = requests.Session()
    headers = {
        "Authorization": f"Bearer {normalize_whitespace(config.get('api_key', ''))}",
        "Content-Type": "application/json",
    }
    endpoint = _normalize_chat_completions_url(normalize_whitespace(config.get("base_url", "")))
    model = normalize_whitespace(config.get("model", "deepseek-chat"))
    timeout_seconds = int(config.get("timeout_seconds", 60) or 60)
    max_retries = int(config.get("max_retries", 3) or 3)
    rate_limit_seconds = float(config.get("rate_limit_seconds", 1.0) or 1.0)
    temperature = float(config.get("temperature", 0.0) or 0.0)
    max_tokens = int(config.get("max_tokens", 800) or 800)

    last_request_at = 0.0
    for species_name in species_names:
        current_entry = payload.get(species_name, {})
        if (
            not force
            and isinstance(current_entry, dict)
            and normalize_whitespace(current_entry.get("status", "")).lower() == "completed"
        ):
            continue
        try:
            elapsed = time.monotonic() - last_request_at
            if elapsed < rate_limit_seconds:
                time.sleep(rate_limit_seconds - elapsed)
            raw_model_output = _request_aliases(
                session=session,
                endpoint=endpoint,
                headers=headers,
                model=model,
                species_name=species_name,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            last_request_at = time.monotonic()
            parsed = _normalize_alias_payload(_parse_model_json(raw_model_output))
            bundle = build_alias_bundle(species_name, {species_name: parsed})
            payload[species_name] = {
                "status": "completed",
                "error": "",
                "generated_at": utc_timestamp(),
                "model": model,
                "raw_model_output": raw_model_output,
                "filter_notes": list(bundle.get("filter_notes", [])),
                "accepted_name": normalize_whitespace(parsed.get("accepted_name", "")),
                "synonyms": list(bundle.get("synonyms", [])),
                "historical_names": list(bundle.get("historical_names", [])),
                "common_names": list(bundle.get("common_names", [])),
                "spelling_variants": list(bundle.get("spelling_variants", [])),
                "abbreviations": list(bundle.get("abbreviations", [])),
            }
        except Exception as exc:
            if logger is not None:
                logger.warn(f"DeepSeek alias generation failed for {species_name}: {exc}")
            payload[species_name] = {
                "status": "error",
                "error": normalize_whitespace(str(exc)),
                "generated_at": utc_timestamp(),
                "model": model,
                "raw_model_output": "",
                "filter_notes": [],
                "accepted_name": "",
                "synonyms": [],
                "historical_names": [],
                "common_names": [],
                "spelling_variants": [],
                "abbreviations": [],
            }
        atomic_write_json(alias_path, payload)
    return alias_path


def _request_aliases(
    *,
    session: requests.Session,
    endpoint: str,
    headers: dict[str, str],
    model: str,
    species_name: str,
    timeout_seconds: int,
    max_retries: int,
    temperature: float,
    max_tokens: int,
) -> str:
    prompt = (
        "Return JSON only. For the fish species below, provide literature-search terms. "
        "Use this exact schema: "
        '{"accepted_name":"","synonyms":[],"historical_names":[],"common_names":[],"spelling_variants":[],"abbreviations":[]}. '
        "Include abbreviations only if they are clearly species-specific. "
        "Avoid genus-only, family-only, and overly broad terms.\n"
        f"Species: {species_name}"
    )
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "You return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
    }

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = session.post(endpoint, headers=headers, json=payload, timeout=timeout_seconds)
            response.raise_for_status()
            body = response.json()
            return normalize_whitespace(body["choices"][0]["message"]["content"])
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            sleep_seconds = (2 ** (attempt - 1)) + random.uniform(0, 0.25)
            time.sleep(sleep_seconds)
    raise RuntimeError(f"DeepSeek request failed: {last_error}")


def _parse_model_json(raw_model_output: str) -> dict[str, Any]:
    if not raw_model_output:
        return {}
    try:
        parsed = json.loads(raw_model_output)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_model_output, flags=re.DOTALL)
        if not match:
            raise ValueError("DeepSeek response did not contain a JSON object.")
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}


def _normalize_alias_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    payload = dict(parsed or {})
    if "risky_aliases" in payload and "abbreviations" not in payload:
        payload["abbreviations"] = payload.get("risky_aliases", [])
    return payload


def _normalize_chat_completions_url(base_url: str) -> str:
    value = normalize_whitespace(base_url).rstrip("/")
    if not value:
        raise ValueError("DeepSeek base_url is required.")
    if value.endswith("/chat/completions"):
        return value
    if value.endswith("/v1"):
        return f"{value}/chat/completions"
    return f"{value}/v1/chat/completions"
