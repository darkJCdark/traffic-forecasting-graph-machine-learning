"""Phase C evaluator: the single, shared scorer every model's predictions pass
through. Run with: uv run python -m src.evaluator predictions/<model>_preds.npy

Horizon convention: protocol.yaml's horizons_steps are 1-based step counts
(step 3 = 15 min = the 3rd predicted step). Targets are laid out 0-based
(index 0 = 5 min ahead, ... index 11 = 60 min ahead), so step N maps to
array index N-1. This module always converts 1-based step -> 0-based index
via `step - 1`; never index protocol horizons_steps values directly.
"""

import json
import sys
from pathlib import Path

import numpy as np

from ..preprocessor.protocol import REPO_ROOT, load_protocol
from .metrics import compute_metrics
from .validate import validate_predictions

PROCESSED_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"
RESULTS_DIR = REPO_ROOT / "results"


def model_name_from_path(preds_path: Path) -> str:
    stem = preds_path.stem
    return stem[: -len("_preds")] if stem.endswith("_preds") else stem


def evaluate(preds_path: Path) -> dict:
    protocol = load_protocol()
    metrics_cfg = protocol["metrics"]
    task_cfg = protocol["task"]

    assert metrics_cfg["compute_on"] == "denormalized"
    assert metrics_cfg["missing_value_handling"] == "mask_zeros"

    ground_truth = np.load(PROCESSED_DIR / "test_targets.npy")
    test_anchors = np.load(PROCESSED_DIR / "test_anchors.npy")
    preds = np.load(preds_path)

    print(f"Evaluating {preds_path} against {len(test_anchors)} common-evaluable test anchors.")
    validate_predictions(preds, ground_truth, test_anchors)

    result = {"model": model_name_from_path(preds_path), "per_horizon": {}, "average": None}

    if metrics_cfg.get("report_per_horizon", True):
        for step, minutes in zip(task_cfg["horizons_steps"], task_cfg["horizons_minutes"]):
            idx = step - 1  # 1-based protocol step -> 0-based array index
            m = compute_metrics(preds[:, idx, :], ground_truth[:, idx, :])
            result["per_horizon"][f"{minutes}min_step{step}"] = m

    if metrics_cfg.get("report_average", True):
        result["average"] = compute_metrics(preds, ground_truth)

    return result


def print_table(result: dict) -> None:
    print(f"\n=== Results: {result['model']} ===")
    header = f"{'horizon':<16}{'MAE':>10}{'RMSE':>10}{'MAPE':>10}"
    print(header)
    print("-" * len(header))
    for name, m in result["per_horizon"].items():
        print(f"{name:<16}{m['mae']:>10.4f}{m['rmse']:>10.4f}{m['mape']:>10.4f}")
    if result["average"] is not None:
        m = result["average"]
        print("-" * len(header))
        print(f"{'average':<16}{m['mae']:>10.4f}{m['rmse']:>10.4f}{m['mape']:>10.4f}")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: uv run python -m src.evaluator <predictions_file>.npy")
        sys.exit(1)

    preds_path = Path(sys.argv[1])
    if not preds_path.is_absolute():
        preds_path = REPO_ROOT / preds_path

    result = evaluate(preds_path)
    print_table(result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{result['model']}_metrics.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()
