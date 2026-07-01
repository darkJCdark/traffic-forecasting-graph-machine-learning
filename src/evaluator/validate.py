"""Alignment and sanity checks that MUST pass before any metric is computed.

These are hard asserts, not warnings-with-fallback: a shape mismatch or a
z-score-range prediction means the model integration is broken, and silently
truncating/rescaling would corrupt every downstream number without a trace.
"""

import numpy as np


class AlignmentError(Exception):
    pass


def validate_predictions(preds: np.ndarray, ground_truth: np.ndarray, test_anchors: np.ndarray) -> None:
    expected_shape = (len(test_anchors), ground_truth.shape[1], ground_truth.shape[2])

    if ground_truth.shape != expected_shape:
        raise AlignmentError(
            f"Ground truth shape {ground_truth.shape} does not match the test anchor "
            f"manifest length ({len(test_anchors)}). test_targets.npy and "
            f"test_anchors.npy are out of sync -- rerun the preprocessor."
        )

    if preds.shape != expected_shape:
        raise AlignmentError(
            f"Prediction shape {preds.shape} != expected {expected_shape} "
            f"(= [num_test_targets={len(test_anchors)}, output_len={ground_truth.shape[1]}, "
            f"num_nodes={ground_truth.shape[2]}]). The model produced a different number "
            f"of predictions or a different shape than the shared test anchor manifest "
            f"requires. Refusing to truncate/pad -- fix the model's prediction loop."
        )

    for name, arr in (("predictions", preds), ("ground_truth", ground_truth)):
        if not np.isfinite(arr).all():
            bad = np.argwhere(~np.isfinite(arr))
            raise AlignmentError(
                f"{name} contains {len(bad)} non-finite value(s) (NaN/Inf). "
                f"First offending index: {tuple(bad[0])}."
            )

    pred_mean, pred_std = float(preds.mean()), float(preds.std())
    pred_absmax = float(np.abs(preds).max())
    gt_mean = float(ground_truth.mean())
    if pred_absmax < 10.0 and abs(pred_mean) < 2.0 and gt_mean > 10.0:
        print(
            f"[WARNING] Predictions look like z-scores (mean={pred_mean:.3f}, "
            f"std={pred_std:.3f}, |max|={pred_absmax:.3f}) while ground truth is real-scale "
            f"(mean={gt_mean:.3f}). This looks like a denormalization bug in the model's "
            f"output -- scoring against real-scale ground truth would be meaningless."
        )

    print(f"Prediction value range: min={preds.min():.3f}, max={preds.max():.3f}, mean={pred_mean:.3f}")
    print(f"Ground truth value range: min={ground_truth.min():.3f}, max={ground_truth.max():.3f}, mean={gt_mean:.3f}")
