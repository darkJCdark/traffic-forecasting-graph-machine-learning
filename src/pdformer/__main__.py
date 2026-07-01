"""Phase E (part 1): integrate PDFormer end-to-end on OUR fixed split.

Run with: uv run python -m src.pdformer
Debug-only override: uv run python -m src.pdformer --max-epochs 2 --patience 2

PDFormer is built on LibCity, whose Dataset/Executor classes are tightly
coupled to their own ConfigParser, raw-file-atomic-format loading, ray
(unused, but imported at module level by PDFormerExecutor), and internal
Batch abstraction. Investigation showed the PDFormer *model* class itself
only needs a plain dict `config` and plain dict `data_feature`, and its
`forward`/`calculate_loss_without_predict` only need `batch['X']`/`batch['y']`
-- a plain Python dict, no special Batch class required. So instead of
fighting LibCity's dataset/executor machinery (and pulling in an unused
`ray` dependency), we import PDFormer's own model class and CosineLRScheduler
unchanged, build our own tensors/auxiliary structures from OUR fixed split
via src/pdformer/bridge.py, and replicate the executor's exact training
mechanics (AdamW, cosine LR w/ warmup, gradient clipping, early stopping,
random_flip on the Laplacian PE) in a minimal loop -- mirroring the
src/staeformer integration pattern.

`run()` takes explicit paths/sizes so src/pdformer/selftest.py can exercise
this exact code path against tiny synthetic data (DTW + KShape pattern-key
clustering are O(N^2) / O(candidate-subsequences) and take hours at PEMS04's
real scale of N=307 -- intractable to re-run on every code change here).
"""

import argparse
import copy
import importlib
import json
import sys

import numpy as np
import torch
import torch.nn as nn

from ..preprocessor.protocol import REPO_ROOT, load_protocol
from . import bridge

PDFORMER_ROOT = REPO_ROOT / "external" / "PDFormer"
PROCESSED_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"
AUX_DIR = PROCESSED_DIR / "pdformer_aux"
PREDICTIONS_DIR = REPO_ROOT / "predictions"
SAVED_MODELS_DIR = REPO_ROOT / "results" / "pdformer_saved_models"


def _import_pdformer_model():
    if str(PDFORMER_ROOT) not in sys.path:
        sys.path.insert(0, str(PDFORMER_ROOT))
    # libcity.model.traffic_flow_prediction only imports numpy/torch/libcity.model.loss
    # -- avoids libcity.executor's `from ray import tune` (unused, unnecessary heavy dep).
    from libcity.model.traffic_flow_prediction.PDFormer import PDFormer
    return PDFormer


def _import_cosine_scheduler():
    # Loaded by file path, bypassing libcity/executor/__init__.py (which imports
    # PDFormerExecutor, which imports `ray` at module level -- unused here).
    path = PDFORMER_ROOT / "libcity" / "executor" / "scheduler.py"
    spec = importlib.util.spec_from_file_location("_pdformer_scheduler", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CosineLRScheduler


def _load_merged_config() -> dict:
    # Priority matches LibCity's real ConfigParser hierarchy: dataset-level
    # override (PeMS04.json) wins over model defaults, which win over the
    # PDFormer dataset-class's own base defaults (e.g. lape_dim=8, which
    # neither PeMS04.json nor PDFormer.json override but the real pipeline
    # would still pick up from PDFormerDataset.json).
    dataset_defaults = json.load(open(PDFORMER_ROOT / "libcity/config/data/PDFormerDataset.json"))
    model_defaults = json.load(open(PDFORMER_ROOT / "libcity/config/model/traffic_state_pred/PDFormer.json"))
    pems04_override = json.load(open(PDFORMER_ROOT / "PeMS04.json"))
    cfg = {}
    cfg.update(dataset_defaults)
    cfg.update(model_defaults)
    cfg.update(pems04_override)
    return cfg


def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(processed_dir, aux_dir, predictions_dir, saved_models_dir, channel_used: int, steps_per_day: int,
        in_steps: int, out_steps: int, seed: int, max_epochs: int | None = None, patience: int | None = None,
        check_against_ground_truth: bool = True) -> np.ndarray:
    cfg = _load_merged_config()
    max_epochs = max_epochs if max_epochs is not None else cfg.get("max_epoch", 200)
    patience = patience if patience is not None else cfg.get("patience", 50)

    print("=== Phase E: PDFormer ===")
    _seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    with open(processed_dir / "scaler.json") as f:
        scaler_json = json.load(f)
    scaler = bridge.BridgeScaler(mean=scaler_json["mean"], std=scaler_json["std"])

    # ---- 1. Windowed data from OUR split -----------------------------------
    bridge_data, num_nodes = bridge.build_windowed_data(
        processed_dir, steps_per_day=steps_per_day, channel_used=channel_used,
        in_steps=in_steps, out_steps=out_steps,
    )
    for split in ("train", "val", "test"):
        print(f"{split}: x={bridge_data[split]['x'].shape} y={bridge_data[split]['y'].shape}")

    test_anchors = np.load(processed_dir / "test_anchors.npy")
    assert np.array_equal(bridge_data["test"]["anchors"], test_anchors)
    if check_against_ground_truth:
        ground_truth = np.load(processed_dir / "test_targets.npy")
        assert np.allclose(bridge_data["test"]["y"].squeeze(-1), ground_truth, atol=1e-3)
        print("[OK] Bridge-windowed test targets exactly match test_targets.npy / test_anchors.npy.")

    # ---- 2. PDFormer-specific auxiliary structures, from OUR data ----------
    aux_dir.mkdir(parents=True, exist_ok=True)
    adjacency_binary = np.load(processed_dir / "adjacency_binary.npy")

    sh_mx = bridge.build_hop_matrix(adjacency_binary)
    print(f"[aux] hop matrix (sh_mx) built from our adjacency, shape={sh_mx.shape}, "
          f"max hop (clipped)={sh_mx.max():.0f}")

    dtw_matrix = bridge.build_dtw_matrix(
        processed_dir, channel_used=channel_used, steps_per_day=steps_per_day,
        cache_path=aux_dir / "dtw_matrix.npy",
    )
    print(f"[aux] DTW matrix ready, shape={dtw_matrix.shape} (cached at {aux_dir / 'dtw_matrix.npy'})")

    pattern_keys = bridge.build_pattern_keys(
        bridge_data["train"]["x"], cand_key_days=cfg.get("cand_key_days", 14),
        steps_per_day=steps_per_day, s_attn_size=cfg.get("s_attn_size", 3),
        output_dim=cfg.get("output_dim", 1), n_cluster=cfg.get("n_cluster", 16),
        cluster_max_iter=cfg.get("cluster_max_iter", 5), cache_path=aux_dir / "pattern_keys.npy",
    )
    print(f"[aux] pattern keys ready, shape={pattern_keys.shape} "
          f"(cached at {aux_dir / 'pattern_keys.npy'}, computed from OUR train split + OUR scaler)")

    lap_mx = bridge.compute_laplacian_pe(adjacency_binary, lape_dim=cfg.get("lape_dim", 8)).to(device)

    # ---- 3. Model + data_feature (plain dicts, no LibCity Dataset/Executor) -
    loaders = bridge.make_dataloaders(bridge_data, batch_size=cfg.get("batch_size", 16))

    data_feature = {
        "scaler": scaler, "adj_mx": adjacency_binary, "sd_mx": None, "sh_mx": sh_mx,
        "ext_dim": 8, "num_nodes": num_nodes, "feature_dim": 9, "output_dim": cfg.get("output_dim", 1),
        "num_batches": len(loaders["train"]), "dtw_matrix": dtw_matrix, "pattern_keys": pattern_keys,
    }
    cfg["device"] = device
    cfg["dataset"] = "PEMS04_ours"
    cfg.setdefault("output_dim", 1)
    cfg.setdefault("world_size", 1)

    PDFormer = _import_pdformer_model()
    CosineLRScheduler = _import_cosine_scheduler()

    model = PDFormer(cfg, data_feature).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.get("learning_rate", 1e-3), weight_decay=cfg.get("weight_decay", 0.05),
        eps=cfg.get("lr_epsilon", 1e-8), betas=(cfg.get("lr_beta1", 0.9), cfg.get("lr_beta2", 0.999)),
    )
    scheduler = CosineLRScheduler(
        optimizer, t_initial=max_epochs, lr_min=cfg.get("lr_eta_min", 1e-4),
        decay_rate=cfg.get("lr_decay_ratio", 0.1), warmup_t=cfg.get("lr_warmup_epoch", 5),
        warmup_lr_init=cfg.get("lr_warmup_init", 1e-6),
    )

    random_flip = cfg.get("random_flip", True)
    clip_grad_norm = cfg.get("clip_grad_norm", True)
    max_grad_norm = cfg.get("max_grad_norm", 5)
    set_loss = cfg.get("set_loss", "masked_mae")
    output_dim = cfg.get("output_dim", 1)

    print(f"\nTraining (published config: lr={cfg.get('learning_rate')}, "
          f"batch_size={cfg.get('batch_size')}, max_epochs={max_epochs}, patience={patience}, "
          f"set_loss={set_loss})...\n")

    # ---- 4. Training loop (replicates PDFormerExecutor.train/_train_epoch/_valid_epoch) ----
    min_val_loss = float("inf")
    wait = 0
    best_epoch = 0
    best_state = None
    batches_seen = 0
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    save_path = saved_models_dir / "PDFormer-PEMS04-ours.pt"

    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        for x_batch, y_batch in loaders["train"]:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            batch = {"X": x_batch, "y": y_batch}
            batch_lap = lap_mx
            if random_flip:
                sign_flip = torch.rand(lap_mx.size(1), device=device)
                sign_flip = torch.where(sign_flip >= 0.5, 1.0, -1.0)
                batch_lap = lap_mx * sign_flip.unsqueeze(0)

            y_predicted = model(batch, batch_lap)
            loss = model.calculate_loss_without_predict(
                batch["y"], y_predicted, batches_seen=batches_seen, set_loss=set_loss
            )
            train_losses.append(loss.item())
            batches_seen += 1

            optimizer.zero_grad()
            loss.backward()
            if clip_grad_norm:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step_update(num_updates=batches_seen)

        train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_batch, y_batch in loaders["val"]:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                batch = {"X": x_batch, "y": y_batch}
                y_predicted = model(batch, lap_mx)
                loss = model.calculate_loss_without_predict(
                    batch["y"], y_predicted, batches_seen=batches_seen, set_loss=set_loss
                )
                val_losses.append(loss.item())
        val_loss = float(np.mean(val_losses))
        scheduler.step(epoch + 1)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch + 1}/{max_epochs}] train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} lr={lr_now:.6f}")

        if val_loss < min_val_loss:
            wait = 0
            min_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch + 1}, "
                      f"val_loss={min_val_loss:.4f})")
                break

    model.load_state_dict(best_state)

    # ---- 5. Predict on our test anchors (replicates PDFormerExecutor.evaluate) ----
    print("\n=== Predicting on our test anchors ===")
    model.eval()
    preds = []
    with torch.no_grad():
        for x_batch, y_batch in loaders["test"]:
            x_batch = x_batch.to(device)
            batch = {"X": x_batch, "y": y_batch.to(device)}
            output = model.predict(batch, lap_mx=lap_mx)
            y_pred = scaler.inverse_transform(output[..., :output_dim])
            preds.append(y_pred.cpu().numpy())
    preds = np.concatenate(preds, axis=0).squeeze(-1)
    print(f"Raw prediction array shape: {preds.shape}")

    assert preds.shape == (len(test_anchors), out_steps, num_nodes), (
        f"Prediction shape {preds.shape} doesn't match expected "
        f"({len(test_anchors)}, {out_steps}, {num_nodes})."
    )
    print(f"Prediction value range: min={preds.min():.2f}, max={preds.max():.2f}, "
          f"mean={preds.mean():.2f} (should be real flow scale, not z-scores)")

    predictions_dir.mkdir(parents=True, exist_ok=True)
    out_path = predictions_dir / "pdformer_preds.npy"
    np.save(out_path, preds.astype(np.float32))
    print(f"Saved predictions to {out_path}, shape={preds.shape}, "
          f"row order = test_anchors.npy order (DataLoader shuffle=False).")
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-epochs", type=int, default=None,
                         help="Debug-only override of the published max_epoch.")
    parser.add_argument("--patience", type=int, default=None,
                         help="Debug-only override of the published early-stop patience.")
    args = parser.parse_args()
    if args.max_epochs is not None or args.patience is not None:
        print(f"[DEBUG OVERRIDE] max_epochs={args.max_epochs}, patience={args.patience} "
              f"-- for plumbing verification only, NOT the reported run.")

    protocol = load_protocol()
    ds_cfg = protocol["dataset"]
    task_cfg = protocol["task"]

    run(
        PROCESSED_DIR, AUX_DIR, PREDICTIONS_DIR, SAVED_MODELS_DIR,
        channel_used=ds_cfg["channel_used"], steps_per_day=ds_cfg["steps_per_day"],
        in_steps=task_cfg["input_len_by_model"]["pdformer"], out_steps=task_cfg["output_len"],
        seed=protocol["reproducibility"]["seed"], max_epochs=args.max_epochs, patience=args.patience,
    )


if __name__ == "__main__":
    main()
