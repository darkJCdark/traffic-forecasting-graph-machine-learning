"""Metric computation for the evaluator.

The masked MAE/RMSE/MAPE implementations are borrowed verbatim from
src/lsttn_src/utils/metrics.py (this project's copy of the standard
DCRNN/BasicTS-style masked-metric code) rather than re-authored here --
masking is the classic silent-error source, so we reuse tested code
instead of writing our own.

null_val=0.0 implements protocol.yaml's `missing_value_handling: mask_zeros`:
zeros in the ground truth are treated as missing sensor readings and excluded
from MAE/RMSE/MAPE. MAPE additionally zeroes out near-zero labels before
dividing, guarding against divide-by-zero (see masked_mape's `labels < 1e-2`
guard in the borrowed code).
"""

import importlib.util
from pathlib import Path

import numpy as np
import torch

# Loaded by file path, not by package import: src/lsttn_src/utils/__init__.py
# does `from utils.log import *`, an absolute import that only resolves when
# lsttn_src is run as its own top-level script (its original repo layout).
# metrics.py itself has no such import, so this borrows it cleanly without
# executing that broken __init__.
_METRICS_PATH = Path(__file__).resolve().parents[1] / "lsttn_src" / "utils" / "metrics.py"
_spec = importlib.util.spec_from_file_location("_lsttn_src_metrics", _METRICS_PATH)
_lsttn_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lsttn_metrics)
masked_mae = _lsttn_metrics.masked_mae
masked_rmse = _lsttn_metrics.masked_rmse
masked_mape = _lsttn_metrics.masked_mape

NULL_VAL = 0.0


def compute_metrics(preds: np.ndarray, gt: np.ndarray) -> dict:
    """Flattens preds/gt over all dims and computes masked MAE/RMSE/MAPE.
    Works on any matching shape -- callers slice by horizon before calling
    this for per-horizon metrics, or pass the full array for the average.
    """
    preds_t = torch.as_tensor(preds, dtype=torch.float32)
    gt_t = torch.as_tensor(gt, dtype=torch.float32)
    return {
        "mae": masked_mae(preds_t, gt_t, NULL_VAL).item(),
        "rmse": masked_rmse(preds_t, gt_t, NULL_VAL).item(),
        "mape": masked_mape(preds_t, gt_t, NULL_VAL).item(),
    }
