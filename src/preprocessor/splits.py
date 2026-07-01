"""Anchor-based chronological splitting.

The critical design constraint (from protocol.yaml's `long_history_alignment`):
splits are defined by forecast-ANCHOR position on the full, continuous series
-- not by cutting the series into three disjoint windowed arrays. A forecast
anchor `t` is the first predicted step; its target is series[t : t+output_len].
Any model is free to read input from series[t-input_len : t], and for
long-history models that window may reach back across a split boundary into
val/train territory. That is allowed (it's reading past inputs, never future
targets) and is required for LSTTN's 4032-step lookback to be usable at all
near the start of the test split.

Because the series is never physically cut, every model's dataloader can
window the same shared `full_series_normalized.npy` at whatever input_len it
needs; this module only hands out anchor index lists (train/val/test) and,
for test, the further-filtered "common evaluable" anchor list.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SplitBoundaries:
    train_end: int  # first index NOT in train (raw-series boundary)
    val_end: int  # first index NOT in val (raw-series boundary)
    total_len: int


def compute_split_boundaries(total_len: int, ratios: dict) -> SplitBoundaries:
    """Boundaries computed directly on the full raw series length, chronological,
    no shuffling. This is the shared "standard PEMS04 convention" 6:2:2 cut used
    to fit the scaler and to route forecast anchors to train/val/test.
    """
    train_end = round(total_len * ratios["train"])
    val_end = train_end + round(total_len * ratios["val"])
    assert 0 < train_end < val_end < total_len, "Degenerate split boundaries."
    return SplitBoundaries(train_end=train_end, val_end=val_end, total_len=total_len)


def anchors_for_split(boundaries: SplitBoundaries, output_len: int) -> dict:
    """Returns train/val/test anchor arrays (forecast-anchor indices), where an
    anchor `t` is valid iff its 12-step target fits in the series: t+output_len
    <= total_len. Anchors are routed to a split by comparing t against the raw
    split boundaries. No filtering by input_len happens here -- that is each
    model's own responsibility when it windows the shared series (a model
    simply cannot produce anchors whose required input reaches before index 0).
    """
    last_valid_anchor = boundaries.total_len - output_len  # inclusive
    all_anchors = np.arange(0, last_valid_anchor + 1, dtype=np.int64)

    train_anchors = all_anchors[all_anchors < boundaries.train_end]
    val_anchors = all_anchors[
        (all_anchors >= boundaries.train_end) & (all_anchors < boundaries.val_end)
    ]
    test_anchors = all_anchors[all_anchors >= boundaries.val_end]

    return {"train": train_anchors, "val": val_anchors, "test": test_anchors}


def filter_common_evaluable(test_anchors: np.ndarray, max_input_len: int) -> tuple[np.ndarray, int]:
    """Per protocol.yaml's `common_evaluable_targets` policy: a test anchor is
    evaluable only if EVERY model (including the largest-lookback one) can
    produce it, i.e. anchor - max_input_len >= 0. Returns (evaluable_anchors,
    num_dropped).
    """
    evaluable = test_anchors[test_anchors - max_input_len >= 0]
    num_dropped = len(test_anchors) - len(evaluable)
    return evaluable, num_dropped
