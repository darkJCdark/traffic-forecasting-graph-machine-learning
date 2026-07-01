"""Synthetic, hand-computable correctness test for the borrowed masked metrics.

Run with: uv run python -m src.evaluator.selftest

This does NOT touch protocol.yaml, real data, or file paths -- it only
exercises compute_metrics() against numbers worked out by hand, to prove the
borrowed masking convention (mask_zeros) does what protocol.yaml says before
trusting it on any real model's predictions.
"""

import numpy as np

from .metrics import compute_metrics


def run() -> None:
    # gt[1] = 0.0 is a "missing sensor reading" per protocol's mask_zeros
    # policy and must be excluded from all three metrics.
    gt = np.array([10.0, 0.0, 20.0, 40.0])
    preds = np.array([12.0, 5.0, 25.0, 44.0])
    # per-entry abs errors if nothing were masked: [2, 5, 5, 4]

    result = compute_metrics(preds, gt)

    valid = gt != 0.0
    errs = np.abs(preds[valid] - gt[valid])  # errors at valid entries: [2, 5, 4]
    expected_mae = float(errs.mean())  # (2+5+4)/3 = 3.6666...
    expected_rmse = float(np.sqrt((errs**2).mean()))  # sqrt((4+25+16)/3) = sqrt(15)
    expected_mape = float((errs / gt[valid]).mean())  # (0.2+0.25+0.1)/3 = 0.183333...

    print(f"hand-computed:  MAE={expected_mae:.6f} RMSE={expected_rmse:.6f} MAPE={expected_mape:.6f}")
    print(f"evaluator gave: MAE={result['mae']:.6f} RMSE={result['rmse']:.6f} MAPE={result['mape']:.6f}")

    tol = 1e-4
    assert abs(result["mae"] - expected_mae) < tol, f"MAE mismatch: {result['mae']} vs {expected_mae}"
    assert abs(result["rmse"] - expected_rmse) < tol, f"RMSE mismatch: {result['rmse']} vs {expected_rmse}"
    assert abs(result["mape"] - expected_mape) < tol, f"MAPE mismatch: {result['mape']} vs {expected_mape}"
    print("[PASS] masked metrics match hand computation that excludes the zero-gt entry.")

    # Prove masking actually matters: the naive mean over ALL 4 entries
    # (including the zero-gt row) must differ from the masked result.
    naive_mae = float(np.abs(preds - gt).mean())  # (2+5+5+4)/4 = 4.0
    print(f"naive (unmasked) MAE over all 4 entries = {naive_mae:.6f}")
    assert abs(naive_mae - result["mae"]) > 1e-6, "masking had no effect on MAE -- masking is broken"
    assert abs(naive_mae - expected_mae) > 1e-6
    print(f"[PASS] naive MAE ({naive_mae:.4f}) != masked MAE ({result['mae']:.4f}) -- "
          f"the zero-gt entry is confirmed excluded, not silently included.")

    # A second case: an all-nonzero array must match plain (unmasked) formulas
    # exactly, proving masking only kicks in when a true zero is present.
    gt2 = np.array([5.0, 8.0, 2.0])
    preds2 = np.array([6.0, 6.0, 3.0])
    result2 = compute_metrics(preds2, gt2)
    errs2 = np.abs(preds2 - gt2)
    expected_mae2 = float(errs2.mean())
    expected_rmse2 = float(np.sqrt((errs2**2).mean()))
    expected_mape2 = float((errs2 / gt2).mean())
    assert abs(result2["mae"] - expected_mae2) < tol
    assert abs(result2["rmse"] - expected_rmse2) < tol
    assert abs(result2["mape"] - expected_mape2) < tol
    print(f"[PASS] all-nonzero case matches plain formulas exactly: "
          f"MAE={result2['mae']:.6f}, RMSE={result2['rmse']:.6f}, MAPE={result2['mape']:.6f}")

    print("\n=== Self-test PASSED ===")


if __name__ == "__main__":
    run()
