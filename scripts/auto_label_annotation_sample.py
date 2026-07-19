from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
if str(DOWNLOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(DOWNLOAD_ROOT))

from discovery.deepseek_annotation_labeler import (
    DEFAULT_AUDIT_LOG_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_GUIDE_PATH,
    DEFAULT_INPUT_PATH,
    auto_label_annotation_sample,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-label annotation_sample.csv with DeepSeek.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Path to annotation_sample.csv")
    parser.add_argument("--guide", default=str(DEFAULT_GUIDE_PATH), help="Path to annotation_guide.md")
    parser.add_argument("--deepseek-config", default="", help="Path to deepseek_config.local.json")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Records per DeepSeek request")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N selected rows")
    parser.add_argument("--force", action="store_true", help="Relabel rows even if label is already filled")
    parser.add_argument("--audit-log", default=str(DEFAULT_AUDIT_LOG_PATH), help="Path to JSONL audit log")
    return parser.parse_args()


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DOWNLOAD_ROOT / path


def main() -> int:
    args = parse_args()
    outputs = auto_label_annotation_sample(
        _resolve_path(args.input),
        _resolve_path(args.guide),
        _resolve_path(args.audit_log),
        config_path=_resolve_path(args.deepseek_config) if args.deepseek_config else None,
        batch_size=args.batch_size,
        limit=args.limit or None,
        force=args.force,
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
