from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
if str(DOWNLOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(DOWNLOAD_ROOT))

from discovery.annotation_split import parse_args, split_labeled_annotations


def main() -> int:
    args = parse_args()
    outputs = split_labeled_annotations(
        Path(args.input),
        Path(args.output_dir),
        seed=args.seed,
        filename_suffix=args.filename_suffix,
    )
    print(f"train: {outputs['train']}")
    print(f"val: {outputs['val']}")
    print(f"test: {outputs['test']}")
    print(f"stats: {outputs['stats']}")
    for key, value in outputs["summary"].items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
