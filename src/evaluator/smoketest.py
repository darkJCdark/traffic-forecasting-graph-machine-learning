"""End-to-end smoke test of the real evaluation seam, without a real model yet.

Run with: uv run python -m src.evaluator.smoketest

Creates two dummy prediction files in predictions/ (a copy of the real
test_targets.npy -> should score ~0 error, and a perturbed version -> should
score sensible nonzero error) and runs the full CLI evaluate() path on both.
This proves shape/alignment/file plumbing works before any model plugs in.
"""

import numpy as np

from ..preprocessor.protocol import REPO_ROOT
from .__main__ import evaluate, print_table

PROCESSED_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"
PREDICTIONS_DIR = REPO_ROOT / "predictions"


def run() -> None:
    ground_truth = np.load(PROCESSED_DIR / "test_targets.npy")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    perfect_path = PREDICTIONS_DIR / "dummy_perfect_preds.npy"
    np.save(perfect_path, ground_truth.copy())

    rng = np.random.default_rng(seed=42)
    perturbed = ground_truth + rng.normal(loc=0.0, scale=20.0, size=ground_truth.shape).astype(np.float32)
    perturbed = np.clip(perturbed, 0.0, None)  # flow counts can't go negative
    perturbed_path = PREDICTIONS_DIR / "dummy_perturbed_preds.npy"
    np.save(perturbed_path, perturbed.astype(np.float32))

    print("--- Smoke test 1: perfect predictions (copy of ground truth) ---")
    perfect_result = evaluate(perfect_path)
    print_table(perfect_result)
    assert perfect_result["average"]["mae"] < 1e-3, "perfect predictions should score ~0 MAE"
    assert perfect_result["average"]["rmse"] < 1e-3, "perfect predictions should score ~0 RMSE"
    print("[PASS] perfect predictions scored ~0 error.\n")

    print("--- Smoke test 2: perturbed predictions (gt + N(0, 20) noise, clipped >=0) ---")
    perturbed_result = evaluate(perturbed_path)
    print_table(perturbed_result)
    assert perturbed_result["average"]["mae"] > 1.0, "perturbed predictions should score nonzero error"
    print("[PASS] perturbed predictions scored sensible nonzero error.\n")

    print("=== Smoke test PASSED: file-based evaluation seam works end-to-end ===")


if __name__ == "__main__":
    run()
