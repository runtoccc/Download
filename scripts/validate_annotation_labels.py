from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DOWNLOAD_ROOT = SCRIPT_PATH.parents[1]
if str(DOWNLOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(DOWNLOAD_ROOT))

from discovery.annotation_validation import parse_args, validate_and_export_annotation_labels


def main() -> int:
    args = parse_args()
    outputs = validate_and_export_annotation_labels(
        Path(args.input),
        Path(args.output_dir),
        filename_suffix=args.filename_suffix,
    )
    print(f"clean_labeled_train_csv: {outputs['clean_labeled_train_csv']}")
    print(f"clean_labeled_train_jsonl: {outputs['clean_labeled_train_jsonl']}")
    print(f"annotation_unsure_csv: {outputs['annotation_unsure_csv']}")
    print(f"annotation_label_stats_json: {outputs['annotation_label_stats_json']}")
    stats = outputs["stats"]
    print(f"input_count: {stats['input_count']}")
    print(f"clean_labeled_train_count: {stats['clean_labeled_train_count']}")
    print(f"unsure_count: {stats['unsure_count']}")
    print(f"label_counts: {stats['label_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
