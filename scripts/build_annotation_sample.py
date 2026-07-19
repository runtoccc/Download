from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
if str(DOWNLOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(DOWNLOAD_ROOT))

from discovery.annotation_sampling import (
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    build_annotation_sample,
    format_terminal_stats,
    parse_args,
)


def main() -> int:
    args = parse_args()
    outputs = build_annotation_sample(
        Path(args.input),
        Path(args.output),
        Path(args.guide),
        sample_size=args.sample_size or DEFAULT_SAMPLE_SIZE,
        seed=args.seed or DEFAULT_SAMPLE_SEED,
    )
    print(f"annotation_sample: {outputs['annotation_sample']}")
    print(f"annotation_guide: {outputs['annotation_guide']}")
    for line in format_terminal_stats(outputs["stats"]):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
