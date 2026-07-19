from __future__ import annotations

import argparse
import inspect
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DISCOVERY_ROOT_DIR = ROOT / "discovery_output"

try:
    from .config import DEFAULT_DISCOVERY_ROOT_DIR as CONFIG_DISCOVERY_ROOT_DIR, ROOT as CONFIG_ROOT

    ROOT = CONFIG_ROOT
    DEFAULT_DISCOVERY_ROOT_DIR = CONFIG_DISCOVERY_ROOT_DIR
except ImportError:
    pass

try:
    from .utils import atomic_write_json, atomic_write_text, ensure_directory, utc_timestamp
except ImportError:
    def ensure_directory(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path

    def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
        ensure_directory(path.parent)
        path.write_text(text, encoding=encoding)

    def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
        atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")

    def utc_timestamp() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

try:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )
except ImportError:
    torch = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    DataCollatorWithPadding = None
    EarlyStoppingCallback = None
    Trainer = object
    TrainerCallback = object
    TrainingArguments = None

    def set_seed(seed: int) -> None:
        random.seed(seed)


DEFAULT_TRAIN_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "train.jsonl"
DEFAULT_VAL_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "val.jsonl"
DEFAULT_TEST_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "test.jsonl"
DEFAULT_MODEL_NAME = "allenai/scibert_scivocab_uncased"
DEFAULT_MODEL_OUTPUT_DIR = ROOT / "models" / "scibert_relevance_v1"
DEFAULT_TRAINING_LOG_FILENAME = "training_log.jsonl"
DEFAULT_VAL_METRICS_FILENAME = "val_metrics.json"
DEFAULT_TEST_METRICS_FILENAME = "test_metrics.json"
DEFAULT_MAX_LENGTH = 384
DEFAULT_TRAIN_BATCH_SIZE = 8
DEFAULT_EVAL_BATCH_SIZE = 16
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 2
DEFAULT_NUM_TRAIN_EPOCHS = 5
DEFAULT_EARLY_STOPPING_PATIENCE = 2
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_SEED = 20260531
DEFAULT_LOGGING_STEPS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a SciBERT binary relevance classifier.")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_PATH), help="Path to train.jsonl")
    parser.add_argument("--val", default=str(DEFAULT_VAL_PATH), help="Path to val.jsonl")
    parser.add_argument("--test", default=str(DEFAULT_TEST_PATH), help="Path to test.jsonl")
    parser.add_argument(
        "--model-name-or-path",
        "--model-name",
        dest="model_name_or_path",
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model name or local model directory",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load tokenizer/model from local files only without reaching huggingface.co",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_MODEL_OUTPUT_DIR), help="Directory for saved model artifacts")
    parser.add_argument(
        "--training-log",
        default="",
        help="Path to JSONL trainer log output",
    )
    parser.add_argument("--val-metrics", default="", help="Path to val_metrics.json")
    parser.add_argument("--test-metrics", default="", help="Path to test_metrics.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic training seed")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="Tokenizer max length")
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=DEFAULT_TRAIN_BATCH_SIZE,
        help="Per-device train batch size",
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=DEFAULT_EVAL_BATCH_SIZE,
        help="Per-device eval batch size",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=DEFAULT_GRADIENT_ACCUMULATION_STEPS,
        help="Gradient accumulation steps",
    )
    parser.add_argument("--num-train-epochs", type=int, default=DEFAULT_NUM_TRAIN_EPOCHS, help="Training epochs")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=DEFAULT_EARLY_STOPPING_PATIENCE,
        help="Early stopping patience in evaluation rounds",
    )
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY, help="Weight decay")
    parser.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO, help="Warmup ratio")
    parser.add_argument("--logging-steps", type=int, default=DEFAULT_LOGGING_STEPS, help="Trainer logging interval")
    parser.add_argument("--use-cpu", action="store_true", help="Force CPU training even if CUDA is available")
    return parser.parse_args()


def train_scibert_relevance(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    *,
    model_name_or_path: str = DEFAULT_MODEL_NAME,
    output_dir: Path = DEFAULT_MODEL_OUTPUT_DIR,
    training_log_path: Path | None = None,
    val_metrics_path: Path | None = None,
    test_metrics_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    max_length: int = DEFAULT_MAX_LENGTH,
    per_device_train_batch_size: int = DEFAULT_TRAIN_BATCH_SIZE,
    per_device_eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    gradient_accumulation_steps: int = DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    num_train_epochs: int = DEFAULT_NUM_TRAIN_EPOCHS,
    early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    warmup_ratio: float = DEFAULT_WARMUP_RATIO,
    logging_steps: int = DEFAULT_LOGGING_STEPS,
    local_files_only: bool = False,
    use_cpu: bool = False,
) -> dict[str, Any]:
    _require_training_dependencies()
    _validate_training_hyperparameters(
        max_length=max_length,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        early_stopping_patience=early_stopping_patience,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
    )

    train_rows = load_labeled_jsonl(train_path)
    val_rows = load_labeled_jsonl(val_path)
    test_rows = load_labeled_jsonl(test_path)
    _ensure_split_has_both_labels("train", train_rows)
    _ensure_split_has_both_labels("val", val_rows)
    _ensure_split_has_both_labels("test", test_rows)

    ensure_directory(output_dir)
    if training_log_path is None:
        training_log_path = output_dir / DEFAULT_TRAINING_LOG_FILENAME
    if val_metrics_path is None:
        val_metrics_path = output_dir / DEFAULT_VAL_METRICS_FILENAME
    if test_metrics_path is None:
        test_metrics_path = output_dir / DEFAULT_TEST_METRICS_FILENAME
    ensure_directory(training_log_path.parent)
    ensure_directory(val_metrics_path.parent)
    ensure_directory(test_metrics_path.parent)

    set_seed(seed)
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        use_fast=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=2,
        id2label={0: "0", 1: "1"},
        label2id={"0": 0, "1": 1},
        local_files_only=local_files_only,
    )

    train_dataset = JsonlClassificationDataset(train_rows, tokenizer, max_length=max_length)
    val_dataset = JsonlClassificationDataset(val_rows, tokenizer, max_length=max_length)
    test_dataset = JsonlClassificationDataset(test_rows, tokenizer, max_length=max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest", return_tensors="pt")
    class_weights = compute_class_weights([row["label"] for row in train_rows])

    training_args = _build_training_arguments(
        output_dir=output_dir,
        seed=seed,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        use_cpu=use_cpu,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_trainer_metrics,
        class_weights=class_weights,
    )
    trainer.add_callback(JsonlTrainingLogCallback(training_log_path))
    trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    train_result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    val_metrics_raw = trainer.evaluate(eval_dataset=val_dataset)
    test_metrics_raw = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

    val_metrics = build_metrics_payload(val_metrics_raw, prefix="eval", sample_count=len(val_rows))
    test_metrics = build_metrics_payload(test_metrics_raw, prefix="test", sample_count=len(test_rows))
    atomic_write_json(val_metrics_path, val_metrics)
    atomic_write_json(test_metrics_path, test_metrics)

    summary = {
        "model_name_or_path": model_name_or_path,
        "output_dir": str(output_dir),
        "training_log_path": str(training_log_path),
        "val_metrics_path": str(val_metrics_path),
        "test_metrics_path": str(test_metrics_path),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_count": len(test_rows),
        "class_weights": class_weights,
        "best_model_checkpoint": str(trainer.state.best_model_checkpoint or ""),
        "best_metric": _to_python_scalar(trainer.state.best_metric),
        "train_runtime_seconds": _to_python_scalar(getattr(train_result, "metrics", {}).get("train_runtime")),
    }

    return {
        "model_dir": output_dir,
        "training_log": training_log_path,
        "val_metrics": val_metrics_path,
        "test_metrics": test_metrics_path,
        "summary": summary,
    }


def load_labeled_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {path}")

    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_number}.")
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError(f"Missing text at {path}:{line_number}.")
        label = payload.get("label")
        if label not in (0, 1):
            raise ValueError(f"Invalid label {label!r} at {path}:{line_number}.")
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"Missing metadata object at {path}:{line_number}.")
        annotation_id = str(metadata.get("annotation_id", "")).strip()
        if not annotation_id:
            raise ValueError(f"Missing metadata.annotation_id at {path}:{line_number}.")
        rows.append(
            {
                "text": text,
                "label": int(label),
                "metadata": {
                    "annotation_id": annotation_id,
                    "species": str(metadata.get("species", "")),
                    "doi": str(metadata.get("doi", "")),
                    "pmid": str(metadata.get("pmid", "")),
                    "source": str(metadata.get("source", "")),
                    "query_term": str(metadata.get("query_term", "")),
                },
            }
        )

    if not rows:
        raise ValueError(f"No labeled rows found in {path}.")
    return rows


def compute_class_weights(labels: list[int]) -> list[float]:
    if not labels:
        raise ValueError("Cannot compute class weights for an empty label list.")
    counts = {0: 0, 1: 0}
    for label in labels:
        if label not in (0, 1):
            raise ValueError(f"Unsupported label for class weights: {label!r}")
        counts[label] += 1
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError("Both labels must be present to compute class weights.")

    total = counts[0] + counts[1]
    class_count = len(counts)
    return [
        total / (class_count * counts[0]),
        total / (class_count * counts[1]),
    ]


def compute_binary_classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, float]:
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have the same length.")
    if not labels:
        raise ValueError("Cannot compute metrics on an empty dataset.")

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for label, prediction in zip(labels, predictions):
        if label not in (0, 1) or prediction not in (0, 1):
            raise ValueError("Metrics only support binary labels 0/1.")
        if label == 1 and prediction == 1:
            true_positive += 1
        elif label == 0 and prediction == 0:
            true_negative += 1
        elif label == 0 and prediction == 1:
            false_positive += 1
        else:
            false_negative += 1

    total = len(labels)
    accuracy = (true_positive + true_negative) / total
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_trainer_metrics(eval_prediction: Any) -> dict[str, float]:
    logits, labels = eval_prediction
    predicted_labels = [argmax(row) for row in _to_list(logits)]
    true_labels = [int(value) for value in _to_list(labels)]
    return compute_binary_classification_metrics(true_labels, predicted_labels)


def build_metrics_payload(raw_metrics: dict[str, Any], *, prefix: str, sample_count: int) -> dict[str, Any]:
    payload = {
        "accuracy": _metric_value(raw_metrics, prefix, "accuracy"),
        "precision": _metric_value(raw_metrics, prefix, "precision"),
        "recall": _metric_value(raw_metrics, prefix, "recall"),
        "f1": _metric_value(raw_metrics, prefix, "f1"),
        "loss": _metric_value(raw_metrics, prefix, "loss"),
        "sample_count": sample_count,
        "exported_at": utc_timestamp(),
    }
    return payload


def _metric_value(raw_metrics: dict[str, Any], prefix: str, name: str) -> float | None:
    keys = [f"{prefix}_{name}", name]
    for key in keys:
        if key in raw_metrics:
            value = _to_python_scalar(raw_metrics[key])
            return float(value) if value is not None else None
    return None


def _to_python_scalar(value: Any) -> Any:
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            return value
    return value


def _to_list(value: Any) -> list[Any]:
    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()
    if isinstance(value, tuple):
        return [_to_list(item) for item in value]
    if isinstance(value, list):
        return [_to_list(item) if isinstance(item, (list, tuple)) or hasattr(item, "tolist") else item for item in value]
    return [value]


def argmax(values: list[float]) -> int:
    if not values:
        raise ValueError("Cannot argmax an empty list.")
    best_index = 0
    best_value = values[0]
    for index, value in enumerate(values[1:], start=1):
        if value > best_value:
            best_index = index
            best_value = value
    return best_index


def _require_training_dependencies() -> None:
    missing = []
    if torch is None:
        missing.append("torch")
    if AutoTokenizer is None or AutoModelForSequenceClassification is None:
        missing.append("transformers")
    if TrainingArguments is None or EarlyStoppingCallback is None or DataCollatorWithPadding is None:
        if "transformers" not in missing:
            missing.append("transformers")
    if missing:
        raise RuntimeError(
            "Missing stage 4 training dependencies: "
            + ", ".join(missing)
            + ". Install them in the active environment before running training."
        )


def _validate_training_hyperparameters(
    *,
    max_length: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: int,
    early_stopping_patience: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    logging_steps: int,
) -> None:
    numeric_checks = {
        "max_length": max_length,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": num_train_epochs,
        "early_stopping_patience": early_stopping_patience,
        "logging_steps": logging_steps,
    }
    for name, value in numeric_checks.items():
        if value <= 0:
            raise ValueError(f"{name} must be > 0, got {value}.")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
    if not 0 <= warmup_ratio <= 1:
        raise ValueError(f"warmup_ratio must be between 0 and 1, got {warmup_ratio}.")


def _ensure_split_has_both_labels(split_name: str, rows: list[dict[str, Any]]) -> None:
    labels = {row["label"] for row in rows}
    if labels != {0, 1}:
        raise ValueError(f"Split {split_name} must contain both labels 0 and 1.")


def _build_training_arguments(
    *,
    output_dir: Path,
    seed: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    logging_steps: int,
    use_cpu: bool,
) -> Any:
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": num_train_epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "seed": seed,
        "data_seed": seed,
        "save_total_limit": 2,
        "remove_unused_columns": False,
    }

    if "overwrite_output_dir" in parameters:
        kwargs["overwrite_output_dir"] = True
    if "do_train" in parameters:
        kwargs["do_train"] = True
    if "do_eval" in parameters:
        kwargs["do_eval"] = True
    if "optim" in parameters:
        kwargs["optim"] = "adamw_torch"

    if "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "epoch"
    elif "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        raise RuntimeError("Unsupported transformers version: missing evaluation strategy argument.")

    if use_cpu:
        if "use_cpu" in parameters:
            kwargs["use_cpu"] = True
        elif "no_cuda" in parameters:
            kwargs["no_cuda"] = True

    if "report_to" in parameters:
        kwargs["report_to"] = []
    if "logging_dir" in parameters:
        kwargs["logging_dir"] = str(output_dir / "logs")
    if "save_safetensors" in parameters:
        kwargs["save_safetensors"] = True
    if "dataloader_pin_memory" in parameters:
        kwargs["dataloader_pin_memory"] = False
    return TrainingArguments(**kwargs)


class JsonlClassificationDataset((torch.utils.data.Dataset if torch is not None else object)):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, *, max_length: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encodings = tokenizer(
            [row["text"] for row in rows],
            truncation=True,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.rows[index]["label"]
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args: Any, class_weights: list[float], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if torch is None:
            raise RuntimeError("torch is required to initialize WeightedTrainer.")
        self._class_weights = torch.tensor(class_weights, dtype=torch.float)

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **_: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits") if isinstance(outputs, dict) else outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self._class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        if return_outputs:
            return loss, outputs
        return loss


class JsonlTrainingLogCallback(TrainerCallback):
    def __init__(self, path: Path) -> None:
        self.path = path
        ensure_directory(path.parent)
        atomic_write_text(path, "")

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        payload = {
            "event": "log",
            "step": int(state.global_step),
            "epoch": _to_python_scalar(getattr(state, "epoch", None)),
            "timestamp": utc_timestamp(),
        }
        for key, value in logs.items():
            payload[key] = _to_python_scalar(value)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    training_log_path = Path(args.training_log) if args.training_log else None
    val_metrics_path = Path(args.val_metrics) if args.val_metrics else None
    test_metrics_path = Path(args.test_metrics) if args.test_metrics else None
    outputs = train_scibert_relevance(
        Path(args.train),
        Path(args.val),
        Path(args.test),
        model_name_or_path=args.model_name_or_path,
        output_dir=Path(args.output_dir),
        training_log_path=training_log_path,
        val_metrics_path=val_metrics_path,
        test_metrics_path=test_metrics_path,
        seed=args.seed,
        max_length=args.max_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        early_stopping_patience=args.early_stopping_patience,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        local_files_only=args.local_files_only,
        use_cpu=args.use_cpu,
    )
    print(f"model_dir: {outputs['model_dir']}")
    print(f"training_log: {outputs['training_log']}")
    print(f"val_metrics: {outputs['val_metrics']}")
    print(f"test_metrics: {outputs['test_metrics']}")
    for key, value in outputs["summary"].items():
        print(f"{key}: {value}")
    return 0
