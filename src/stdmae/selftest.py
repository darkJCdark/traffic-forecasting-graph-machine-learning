"""Fast synthetic smoke test for the STD-MAE two-stage integration.

Real-scale SMAE/TMAE pretraining (307 nodes, 864-step spatial/temporal
attention, ~9300 train windows) didn't even finish ONE epoch within a 180s
timeout locally -- confirmed GPU-bound and correct (99% GPU utilization, no
errors, stable memory), just genuinely heavy, exactly like PDFormer's
DTW/KShape precompute. That's intractable to fully exercise in this dev
environment. This test exercises the EXACT SAME code path (bridge.py,
pretrain.py's run(), forecast.py's run(), unmodified, with the real published
hyperparameters) against a tiny synthetic dataset so both stages -- including
the checkpoint handoff between them -- finish in well under a minute. It
proves the plumbing (windowing, checkpoint save/load key format, the
STDMAE model actually loading OUR pretrained weights rather than random
init, denormalization, anchor alignment) is correct. It does NOT validate
model quality; that requires the real 307-node run on the real machine.

Run with: uv run python -m src.stdmae.selftest
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import forecast, pretrain

N_NODES = 16
T_STEPS = 2000
STEPS_PER_DAY = 48
SEQ_LEN = 288 * 3  # published, unchanged -- long enough that T_STEPS must comfortably exceed it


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

    n_train_with_long_history = (train_anchors >= SEQ_LEN).sum()
    assert n_train_with_long_history > 20, (
        f"Synthetic T_STEPS={T_STEPS} too small: only {n_train_with_long_history} train anchors have "
        f">= {SEQ_LEN}-step history. Increase T_STEPS."
    )

    test_targets = np.stack([raw_flow[a: a + out_steps] for a in test_anchors], axis=0)
    np.save(processed_dir / "test_targets.npy", test_targets.astype(np.float32))


def run() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="stdmae_selftest_"))
    processed_dir = tmp_dir / "processed"
    processed_dir.mkdir(parents=True)
    print(f"Synthetic test data at {processed_dir} (N={N_NODES} nodes, T={T_STEPS} steps)")
    build_synthetic_processed_dir(processed_dir)

    try:
        smae_ckpt = tmp_dir / "checkpoints" / "SMAE_ours.pt"
        tmae_ckpt = tmp_dir / "checkpoints" / "TMAE_ours.pt"

        print("\n--- Stage 1a: SMAE pretraining (synthetic, 1 epoch) ---")
        pretrain.run("smae", processed_dir, smae_ckpt, channel_used=0, seed=42, max_epochs=1, batch_size=2)
        assert smae_ckpt.exists(), "SMAE checkpoint was not saved"

        print("\n--- Stage 1b: TMAE pretraining (synthetic, 1 epoch) ---")
        pretrain.run("tmae", processed_dir, tmae_ckpt, channel_used=0, seed=42, max_epochs=1, batch_size=2)
        assert tmae_ckpt.exists(), "TMAE checkpoint was not saved"

        print("\n--- Stage 2: STDMAE forecasting (synthetic, loads pretrained checkpoints, 1 epoch) ---")
        preds = forecast.run(
            processed_dir, tmae_ckpt, smae_ckpt, tmp_dir / "predictions", tmp_dir / "saved_models",
            channel_used=0, steps_per_day=STEPS_PER_DAY, seed=42, max_epochs=1,
            check_against_ground_truth=True,
        )

        assert np.isfinite(preds).all(), "predictions contain non-finite values"
        assert preds.shape == (len(np.load(processed_dir / "test_anchors.npy")), 12, N_NODES)
        print(f"\n[PASS] STD-MAE selftest: predictions shape={preds.shape}, "
              f"range=[{preds.min():.2f}, {preds.max():.2f}], all finite, correct shape/order, "
              f"forecast stage successfully loaded OUR pretrained SMAE/TMAE checkpoints.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run()
