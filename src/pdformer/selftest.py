"""Fast synthetic smoke test for the PDFormer integration.

DTW (fastdtw over all node pairs) and KShape pattern-key clustering are
O(N^2) / O(candidate-subsequences) and take HOURS at PEMS04's real scale
(N=307, ~1.2M candidate subsequences) -- confirmed by running the real
smoke test, where DTW alone took ~2.5 hours of CPU time. That's intractable
to re-run on every code change in this environment. This test exercises the
EXACT SAME code path (src/pdformer/bridge.py + src/pdformer/__main__.py's
run(), unmodified, with the real published PDFormer.json/PeMS04.json
hyperparameters) against a tiny synthetic dataset (N=24 nodes, T=3000 steps)
so DTW/KShape finish in seconds. It proves the plumbing -- imports, tensor
shapes, the training loop, denormalization, anchor alignment -- is correct.
It does NOT validate model quality; that requires the real 307-node run
(see the launch command handed to the user for the real machine).

Run with: uv run python -m src.pdformer.selftest
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import __main__ as pdformer_main

# N must comfortably exceed lape_dim (8, from PDFormerDataset.json) plus a
# couple isolated-eigenvector slots, or the Laplacian PE slice silently comes
# back narrower than lape_dim and the model's Linear layer shape-mismatches.
N_NODES = 24
T_STEPS = 3000
STEPS_PER_DAY = 48
IN_STEPS = 12
OUT_STEPS = 12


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
    np.save(processed_dir / "adjacency_distance.npy", adj.copy())

    last_valid_anchor = T_STEPS - OUT_STEPS
    all_anchors = np.arange(0, last_valid_anchor + 1)
    train_anchors = all_anchors[all_anchors < train_end]
    val_anchors = all_anchors[(all_anchors >= train_end) & (all_anchors < val_end)]
    test_anchors = all_anchors[all_anchors >= val_end]
    np.save(processed_dir / "train_anchors.npy", train_anchors)
    np.save(processed_dir / "val_anchors.npy", val_anchors)
    np.save(processed_dir / "test_anchors.npy", test_anchors)

    test_targets = np.stack([raw_flow[a: a + OUT_STEPS] for a in test_anchors], axis=0)
    np.save(processed_dir / "test_targets.npy", test_targets.astype(np.float32))


def run() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="pdformer_selftest_"))
    processed_dir = tmp_dir / "processed"
    processed_dir.mkdir(parents=True)
    print(f"Synthetic test data at {processed_dir} (N={N_NODES} nodes, T={T_STEPS} steps)")
    build_synthetic_processed_dir(processed_dir)

    try:
        preds = pdformer_main.run(
            processed_dir, processed_dir / "pdformer_aux", tmp_dir / "predictions", tmp_dir / "saved_models",
            channel_used=0, steps_per_day=STEPS_PER_DAY, in_steps=IN_STEPS, out_steps=OUT_STEPS,
            seed=42, max_epochs=2, patience=2, check_against_ground_truth=True,
        )

        assert np.isfinite(preds).all(), "predictions contain non-finite values"
        assert preds.shape == (len(np.load(processed_dir / "test_anchors.npy")), OUT_STEPS, N_NODES)
        print(f"\n[PASS] PDFormer selftest: predictions shape={preds.shape}, "
              f"range=[{preds.min():.2f}, {preds.max():.2f}], all finite, correct shape/order.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run()
