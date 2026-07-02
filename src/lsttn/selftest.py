"""Fast synthetic smoke test for the vanilla LSTTN integration.

LONG_SEQ_LEN=4032 is even larger than STD-MAE's 864-step pretraining window,
and every forward pass (even with the encoder frozen -- no backward pass
needed through it, but the forward compute over 336 patches x 307 nodes
still runs every batch) is expected to be at least as slow as STD-MAE's
real-scale runs, which didn't finish one epoch in 180s. Rather than
discover that the hard way again, this test exercises the EXACT SAME code
path (bridge.py, forecast.py's run(), unmodified, with the real published
hyperparameters and the REAL STRL checkpoint) against a tiny synthetic
dataset so it finishes in well under a minute, proving the plumbing --
windowing, the min-max-vs-z-score normalization routing, the STRL strict
load + freeze, denormalization, anchor alignment -- is correct. It does NOT
validate model quality; that requires the real 307-node run on the real
machine.

Run with: uv run python -m src.lsttn.selftest
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import forecast

N_NODES = 20
T_STEPS = 10000
STEPS_PER_DAY = 48
LONG_SEQ_LEN = 288 * 7 * 2  # published, unchanged (4032)


def build_synthetic_processed_dir(processed_dir: Path):
    rng = np.random.default_rng(42)
    t = np.arange(T_STEPS)
    base = 100 + 60 * np.sin(2 * np.pi * (t % STEPS_PER_DAY) / STEPS_PER_DAY)[:, None]
    raw_flow = np.clip(base + rng.normal(0, 10, size=(T_STEPS, N_NODES)), 0, None)

    raw = np.zeros((T_STEPS, N_NODES, 3), dtype=np.float32)
    raw[..., 0] = raw_flow
    raw[..., 1] = rng.uniform(0, 1, size=(T_STEPS, N_NODES))
    raw[..., 2] = rng.uniform(0, 60, size=(T_STEPS, N_NODES))
    np.save(processed_dir / "full_series_raw.npy", raw)

    train_end = int(T_STEPS * 0.6)
    val_end = int(T_STEPS * 0.8)
    mean, std = float(raw_flow[:train_end].mean()), float(raw_flow[:train_end].std())
    np.save(processed_dir / "full_series_normalized.npy", ((raw_flow - mean) / std).astype(np.float32))
    with open(processed_dir / "scaler.json", "w") as f:
        json.dump({"mean": mean, "std": std}, f)

    adj = np.zeros((N_NODES, N_NODES), dtype=np.float32)
    for i in range(N_NODES):
        adj[i, (i + 1) % N_NODES] = 1.0
    for i, j in rng.integers(0, N_NODES, size=(N_NODES, 2)):
        if i != j:
            adj[i, j] = 1.0
    np.save(processed_dir / "adjacency_binary.npy", adj)

    out_steps = 12
    last_valid_anchor = T_STEPS - out_steps
    all_anchors = np.arange(0, last_valid_anchor + 1)
    train_anchors = all_anchors[all_anchors < train_end]
    val_anchors = all_anchors[(all_anchors >= train_end) & (all_anchors < val_end)]
    test_anchors = all_anchors[all_anchors >= val_end]
    np.save(processed_dir / "train_anchors.npy", train_anchors)
    np.save(processed_dir / "val_anchors.npy", val_anchors)
    np.save(processed_dir / "test_anchors.npy", test_anchors)

    n_train_with_long_history = (train_anchors >= LONG_SEQ_LEN).sum()
    assert n_train_with_long_history > 20, (
        f"Synthetic T_STEPS={T_STEPS} too small: only {n_train_with_long_history} train anchors have "
        f">= {LONG_SEQ_LEN}-step history. Increase T_STEPS."
    )

    test_targets = np.stack([raw_flow[a: a + out_steps] for a in test_anchors], axis=0)
    np.save(processed_dir / "test_targets.npy", test_targets.astype(np.float32))


def run() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="lsttn_selftest_"))
    processed_dir = tmp_dir / "processed"
    processed_dir.mkdir(parents=True)
    print(f"Synthetic test data at {processed_dir} (N={N_NODES} nodes, T={T_STEPS} steps)")
    build_synthetic_processed_dir(processed_dir)

    try:
        preds = forecast.run(
            processed_dir, tmp_dir / "predictions", tmp_dir / "saved_models",
            channel_used=0, steps_per_day=STEPS_PER_DAY, seed=42, max_epochs=1,
            check_against_ground_truth=True,
        )

        assert np.isfinite(preds).all(), "predictions contain non-finite values"
        assert preds.shape == (len(np.load(processed_dir / "test_anchors.npy")), 12, N_NODES)
        print(f"\n[PASS] LSTTN selftest: predictions shape={preds.shape}, "
              f"range=[{preds.min():.2f}, {preds.max():.2f}], all finite, correct shape/order, "
              f"STRL checkpoint verified loaded (see [OK] lines above).")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run()
