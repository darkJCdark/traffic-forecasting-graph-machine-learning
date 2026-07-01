"""Phase B preprocessor: produces the fixed, shared PEMS04 split files defined
by protocol.yaml. Run with:  uv run python -m src.preprocessor

Output (dataset/processed/PEMS04_protocol/) is the single input seam every
model reads from, and test_targets.npy is what the evaluator scores against.
"""

import json

import numpy as np

from .data_io import build_adjacency, load_traffic
from .protocol import REPO_ROOT, load_protocol
from .scaler import ZScoreScaler
from .splits import anchors_for_split, compute_split_boundaries, filter_common_evaluable

OUT_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"


def main() -> None:
    protocol = load_protocol()
    ds_cfg = protocol["dataset"]
    split_cfg = protocol["split"]
    task_cfg = protocol["task"]

    channel_used = ds_cfg["channel_used"]
    num_nodes_expected = ds_cfg["num_nodes"]
    output_len = task_cfg["output_len"]
    max_input_len = max(task_cfg["input_len_by_model"].values())

    print("=== Phase B preprocessor: PEMS04 ===")

    # ---- 1. Load raw data -------------------------------------------------
    raw = load_traffic(ds_cfg["raw_files"]["traffic"])
    T, N, C = raw.shape
    print(f"Loaded traffic tensor: shape=[T={T}, N={N}, C={C}] from {ds_cfg['raw_files']['traffic']}")
    assert N == num_nodes_expected, f"num_nodes mismatch: got {N}, protocol expects {num_nodes_expected}"

    adj_binary, adj_distance = build_adjacency(ds_cfg["raw_files"]["adjacency"], N)
    print(f"Loaded adjacency: {adj_binary.sum():.0f} directed edges over N={N} nodes "
          f"from {ds_cfg['raw_files']['adjacency']}")

    # ---- 2. Split boundaries on the FULL series, chronologically ---------
    boundaries = compute_split_boundaries(T, split_cfg["ratios"])
    print(f"Split boundaries (chronological, ratios={split_cfg['ratios']}): "
          f"train=[0,{boundaries.train_end}) val=[{boundaries.train_end},{boundaries.val_end}) "
          f"test=[{boundaries.val_end},{T})")

    anchors = anchors_for_split(boundaries, output_len)
    print(f"Anchor counts (unfiltered by input_len): "
          f"train={len(anchors['train'])}, val={len(anchors['val'])}, test={len(anchors['test'])}")

    # ---- 3. Fit scaler on TRAIN ONLY --------------------------------------
    train_channel_values = raw[: boundaries.train_end, :, channel_used]
    scaler = ZScoreScaler.fit(train_channel_values)
    print(f"Scaler fit on train only (indices [0,{boundaries.train_end}), channel={channel_used}): "
          f"mean={scaler.mean:.4f}, std={scaler.std:.4f}")

    normalized_series = scaler.transform(raw[:, :, channel_used]).astype(np.float32)

    # ---- 4. Common evaluable test-target set ------------------------------
    test_anchors_evaluable, num_dropped = filter_common_evaluable(anchors["test"], max_input_len)
    print(f"Common-evaluable test anchors (max_input_len={max_input_len}): "
          f"{len(test_anchors_evaluable)} kept, {num_dropped} dropped (too early for the longest lookback)")

    # ---- 5. Produce and save outputs --------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(OUT_DIR / "full_series_raw.npy", raw)  # [T, N, C], all channels, denormalized
    np.save(OUT_DIR / "full_series_normalized.npy", normalized_series)  # [T, N], channel_used only
    np.save(OUT_DIR / "adjacency_binary.npy", adj_binary)
    np.save(OUT_DIR / "adjacency_distance.npy", adj_distance)

    np.save(OUT_DIR / "train_anchors.npy", anchors["train"])
    np.save(OUT_DIR / "val_anchors.npy", anchors["val"])
    np.save(OUT_DIR / "test_anchors_all.npy", anchors["test"])  # pre-filter, for transparency
    np.save(OUT_DIR / "test_anchors.npy", test_anchors_evaluable)  # the shared evaluation contract

    # ground-truth targets: DENORMALIZED (real scale), never normalize these.
    test_targets = np.stack(
        [raw[t : t + output_len, :, channel_used] for t in test_anchors_evaluable],
        axis=0,
    ).astype(np.float32)
    np.save(OUT_DIR / "test_targets.npy", test_targets)

    with open(OUT_DIR / "scaler.json", "w") as f:
        json.dump(scaler.to_dict() | {"channel_used": channel_used}, f, indent=2)

    metadata = {
        "raw_shapes": {"T": T, "N": N, "C": C},
        "channel_used": channel_used,
        "split_ratios": split_cfg["ratios"],
        "split_boundaries": {
            "train_end": boundaries.train_end,
            "val_end": boundaries.val_end,
        },
        "anchor_counts": {
            "train": int(len(anchors["train"])),
            "val": int(len(anchors["val"])),
            "test_all": int(len(anchors["test"])),
            "test_common_evaluable": int(len(test_anchors_evaluable)),
            "test_dropped_by_lookback_constraint": int(num_dropped),
        },
        "max_input_len_used_for_common_evaluable_filter": max_input_len,
        "output_len": output_len,
        "scaler": scaler.to_dict(),
        "test_targets_shape": list(test_targets.shape),
        "decisions": [
            "Split boundaries (train_end, val_end) are computed directly on the raw "
            "series length (round(T*ratio)), and used both to fit the scaler and to "
            "route forecast anchors to train/val/test. protocol.yaml does not spell "
            "out this exact boundary-computation method; this is the standard "
            "convention (matches GWNet/STAEformer/BasicTS-style repos).",
            "train_anchors.npy and val_anchors.npy are NOT filtered by input_len. "
            "Each model is expected to further filter against its own input_len "
            "when windowing full_series_normalized.npy (e.g. LSTTN training cannot "
            "use anchors where anchor - 4032 < 0). Only the TEST anchor set is "
            "pre-filtered here, per protocol.yaml's common_evaluable_targets policy, "
            "since that is the one contract every model's evaluation must share.",
            "Only channel_used (flow) is normalized/scaled. full_series_raw.npy "
            "keeps all 3 channels (flow, occupancy, speed) unnormalized in case a "
            "model wants occupancy/speed as auxiliary input features; protocol.yaml "
            "does not specify a normalization policy for those channels, so no "
            "scaler is fit for them here.",
            "Adjacency is directed (no symmetrization) and has no self-loops added; "
            "both a binary connectivity matrix and a distance-weighted matrix are "
            "saved so each model can build its own normalized/self-looped/symmetric "
            "variant as its architecture requires. Node ids in PEMS04.csv are "
            "already contiguous 0..N-1, so no id-remapping file was needed.",
        ],
    }
    with open(OUT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved all outputs to {OUT_DIR}")

    # ---- 6. Self-check report ----------------------------------------------
    print("\n=== Self-check report ===")

    assert np.all(np.diff(anchors["train"]) > 0)
    assert np.all(np.diff(anchors["val"]) > 0)
    assert np.all(np.diff(test_anchors_evaluable) > 0)
    print("[OK] No shuffling: train/val/test anchors are strictly increasing (chronological).")

    print(f"[OK] Scaler fit on train only: mean={scaler.mean:.4f}, std={scaler.std:.4f}, "
          f"computed from raw[0:{boundaries.train_end}, :, {channel_used}] "
          f"({boundaries.train_end} of {T} timesteps, i.e. train split only).")

    expected_shape = (len(test_anchors_evaluable), output_len, N)
    assert test_targets.shape == expected_shape
    print(f"[OK] test_targets.npy shape = {test_targets.shape} matches protocol's "
          f"[num_test_targets, output_len, num_nodes].")

    demo_anchor = int(test_anchors_evaluable[0])
    input_start = demo_anchor - max_input_len
    input_end = demo_anchor
    target_start = demo_anchor
    target_end = demo_anchor + output_len
    assert input_start >= 0 and target_end <= T
    crosses_into_train = input_start < boundaries.train_end
    crosses_into_val = input_start < boundaries.val_end
    print(f"[OK] Evaluable-anchor demo: anchor={demo_anchor} (first common-evaluable test anchor)")
    print(f"     LSTTN-style {max_input_len}-step input window: raw indices [{input_start}, {input_end}) "
          f"-- in-bounds: {input_start >= 0}")
    print(f"     12-step target window: raw indices [{target_start}, {target_end}) "
          f"-- in-bounds: {target_end <= T}")
    print(f"     Split boundaries were train_end={boundaries.train_end}, val_end={boundaries.val_end}. "
          f"Input window start {input_start} falls inside the TRAIN region: {crosses_into_train} "
          f"(inside train+val region: {crosses_into_val}). This confirms a long-history model reads "
          f"real past data across the split boundary for this anchor, as protocol.yaml allows.")

    tmin, tmax, tmean = test_targets.min(), test_targets.max(), test_targets.mean()
    print(f"[OK] test_targets.npy denormalized value range: min={tmin:.2f}, max={tmax:.2f}, "
          f"mean={tmean:.2f} (real flow-count scale, not z-scores near 0).")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
