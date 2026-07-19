from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
if str(DOWNLOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(DOWNLOAD_ROOT))

from discovery.load_species import load_species_names, resolve_fishname_file
from discovery.pubmed_discovery import run_metadata_candidate_discovery


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run metadata-only literature discovery for fish species.")
    parser.add_argument("--species", default="", help='Run only one species, e.g. --species "Ameiurus melas"')
    parser.add_argument("--fishname-file", default="", help="Path to fishname.txt")
    parser.add_argument("--aliases", default="", help="Optional local alias JSON file")
    parser.add_argument("--taxid", default="fish_taxid_dict.json", help="Optional local fish_taxid_dict.json")
    parser.add_argument("--email", default=os.getenv("NCBI_EMAIL", ""))
    parser.add_argument("--api-key", default=os.getenv("NCBI_API_KEY", ""))
    parser.add_argument("--deepseek-config", default="", help="Path to deepseek_config.local.json")
    parser.add_argument(
        "--sources",
        default="pubmed,europepmc,openalex",
        help="Comma-separated discovery sources. Use pubmed,europepmc to temporarily disable OpenAlex noise.",
    )
    parser.add_argument("--force", action="store_true", help="Rerun species even if by-species summary says completed.")
    return parser.parse_args()


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DOWNLOAD_ROOT / path


def _load_species_list(args: argparse.Namespace) -> list[str]:
    if args.species:
        return [args.species.strip()]
    fishname_file = resolve_fishname_file(_resolve_path(args.fishname_file) if args.fishname_file else None)
    return load_species_names(fishname_file)


def main() -> int:
    args = parse_args()
    species_names = _load_species_list(args)
    aliases_path = _resolve_path(args.aliases) if args.aliases else None
    taxid_path = _resolve_path(args.taxid) if args.taxid else None
    deepseek_config_path = _resolve_path(args.deepseek_config) if args.deepseek_config else None
    fishname_path = _resolve_path(args.fishname_file) if args.fishname_file else None
    source_names = [part.strip() for part in args.sources.split(",") if part.strip()]

    outputs = run_metadata_candidate_discovery(
        species_names=species_names,
        fishname_file=fishname_path,
        aliases_path=aliases_path,
        taxid_path=taxid_path,
        email=args.email,
        api_key=args.api_key,
        deepseek_config_path=deepseek_config_path,
        source_names=source_names,
        force=args.force,
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
