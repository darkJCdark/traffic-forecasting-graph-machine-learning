"""Phase D: integrate STAEformer end-to-end on OUR fixed split.

Run with: uv run python -m src.staeformer
Debug-only override (does NOT touch the published config file, only this
run's in-memory copy): uv run python -m src.staeformer --max-epochs 2 --early-stop 2

We do not trust STAEformer's own data.npz/index.npz/scaler (that would let
train/test samples silently differ from our protocol's split). Instead we
build its expected (x, y) tensors from dataset/processed/PEMS04_protocol/ via
src/staeformer/bridge.py, and reuse its unmodified model/train.py (architecture,
optimizer, scheduler, loss, published PEMS04 hyperparameters) by importing it
as a module and monkeypatching its DEVICE/SCALER globals.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from ..preprocessor.protocol import REPO_ROOT, load_protocol
from .bridge import BridgeScaler, build_bridge_data, make_dataloaders

STAEFORMER_ROOT = REPO_ROOT / "external" / "STAEformer"
PROCESSED_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"
PREDICTIONS_DIR = REPO_ROOT / "predictions"
SAVED_MODELS_DIR = REPO_ROOT / "results" / "staeformer_saved_models"


def _import_staeformer_train():
    # STAEformer's model/ and lib/ are namespace packages (no __init__.py),
    # matching how its own train.py runs them via `sys.path.append("..")`
    # from within model/. We replicate that by adding both dirs explicitly,
    # regardless of our own process's cwd.
    for p in (str(STAEFORMER_ROOT), str(STAEFORMER_ROOT / "model")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("train")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-epochs", type=int, default=None,
                         help="Debug-only override of the published max_epochs.")
    parser.add_argument("--early-stop", type=int, default=None,
                         help="Debug-only override of the published early_stop patience.")
    args = parser.parse_args()

    protocol = load_protocol()
    ds_cfg = protocol["dataset"]
    task_cfg = protocol["task"]
    in_steps = task_cfg["input_len_by_model"]["staeformer"]
    out_steps = task_cfg["output_len"]
    seed = protocol["reproducibility"]["seed"]

    with open(PROCESSED_DIR / "scaler.json") as f:
        import json
        scaler_json = json.load(f)
    scaler = BridgeScaler(mean=scaler_json["mean"], std=scaler_json["std"])

    with open(STAEFORMER_ROOT / "model" / "STAEformer.yaml") as f:
        staeformer_cfg_all = yaml.safe_load(f)
    cfg = staeformer_cfg_all["PEMS04"]
    assert cfg["num_nodes"] == ds_cfg["num_nodes"]
    assert cfg["in_steps"] == in_steps and cfg["out_steps"] == out_steps

    max_epochs = args.max_epochs if args.max_epochs is not None else cfg.get("max_epochs", 200)
    early_stop = args.early_stop if args.early_stop is not None else cfg.get("early_stop", 10)
    if args.max_epochs is not None or args.early_stop is not None:
        print(f"[DEBUG OVERRIDE] max_epochs={max_epochs}, early_stop={early_stop} "
              f"(published: max_epochs={cfg.get('max_epochs')}, early_stop={cfg.get('early_stop')}) "
              f"-- for plumbing verification only, NOT the reported run.")

    print("=== Phase D: STAEformer on our fixed PEMS04 split ===")
    print(f"in_steps={in_steps}, out_steps={out_steps}, scaler(mean={scaler.mean:.4f}, std={scaler.std:.4f})")

    bridge_data = build_bridge_data(
        PROCESSED_DIR, steps_per_day=ds_cfg["steps_per_day"], channel_used=ds_cfg["channel_used"],
        in_steps=in_steps, out_steps=out_steps,
    )
    for split in ("train", "val", "test"):
        print(f"{split}: x={bridge_data[split]['x'].shape} y={bridge_data[split]['y'].shape}")

    # Sanity: our windowed test y must exactly equal the evaluator's ground truth
    # (same anchors, same raw source) -- catches indexing bugs before training.
    ground_truth = np.load(PROCESSED_DIR / "test_targets.npy")
    test_anchors = np.load(PROCESSED_DIR / "test_anchors.npy")
    assert np.array_equal(bridge_data["test"]["anchors"], test_anchors), \
        "Bridge test anchors don't match test_anchors.npy -- alignment would be silently broken."
    bridge_y_test = bridge_data["test"]["y"].squeeze(-1)
    assert np.allclose(bridge_y_test, ground_truth, atol=1e-3), \
        "Bridge-windowed test targets differ from test_targets.npy -- indexing bug."
    print("[OK] Bridge-windowed test targets exactly match test_targets.npy / test_anchors.npy.")

    loaders = make_dataloaders(bridge_data, batch_size=cfg.get("batch_size", 64))

    train_module = _import_staeformer_train()
    train_module.seed_everything(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    train_module.DEVICE = device
    train_module.SCALER = scaler

    model = train_module.STAEformer(**cfg["model_args"]).to(device)
    criterion = nn.HuberLoss()  # PEMS04 branch in STAEformer's own train.py __main__
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0), eps=cfg.get("eps", 1e-8),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=cfg["milestones"], gamma=cfg.get("lr_decay_rate", 0.1),
    )

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = SAVED_MODELS_DIR / "STAEformer-PEMS04-ours.pt"

    print(f"\nTraining (published config: lr={cfg['lr']}, batch_size={cfg.get('batch_size',64)}, "
          f"max_epochs={max_epochs}, early_stop={early_stop})...\n")
    model = train_module.train(
        model,
        loaders["train"],
        loaders["val"],
        optimizer,
        scheduler,
        criterion,
        clip_grad=cfg.get("clip_grad"),
        max_epochs=max_epochs,
        early_stop=early_stop,
        verbose=1,
        log=None,
        save=str(save_path),
    )

    print("\n=== Predicting on our test anchors ===")
    y_test_check, out_test = train_module.predict(model, loaders["test"])
    out_test = np.asarray(out_test)
    if out_test.ndim == 4:
        out_test = out_test.squeeze(-1)
    print(f"Raw prediction array shape from STAEformer's predict(): {out_test.shape}")

    assert out_test.shape == (len(test_anchors), out_steps, ds_cfg["num_nodes"]), (
        f"Prediction shape {out_test.shape} doesn't match expected "
        f"({len(test_anchors)}, {out_steps}, {ds_cfg['num_nodes']})."
    )
    print(f"Prediction value range: min={out_test.min():.2f}, max={out_test.max():.2f}, "
          f"mean={out_test.mean():.2f} (should be real flow scale, not z-scores)")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PREDICTIONS_DIR / "staeformer_preds.npy"
    np.save(out_path, out_test.astype(np.float32))
    print(f"Saved predictions to {out_path}, shape={out_test.shape}, "
          f"row order = test_anchors.npy order (DataLoader shuffle=False).")


if __name__ == "__main__":
    main()
