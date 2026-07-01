"""Phase E (part 2), stage 2: STD-MAE forecasting. Loads the pretrained
SMAE/TMAE checkpoints produced by src/stdmae/pretrain.py (NOT the bundled
originals under external/STD-MAE/mask_save/, which were pretrained on
STD-MAE's own data pipeline/split -- see module docstrings in bridge.py and
pretrain.py for why we regenerate them from OUR train split instead).

The real STDMAE model class handles the checkpoint handoff itself
(`STDMAE.__init__` calls `self.load_pre_trained_model()`, which loads both
checkpoints' `model_state_dict` and freezes both encoders) -- we only supply
the checkpoint PATHS, unchanged from how STDMAE_PEMS04.py's published config
does it. Everything else (constructor args, training mechanics: Adam,
MultiStepLR, gradient clipping, curriculum learning -- replicated from
basicts/runners/base_tsf_runner.py's curriculum_learning()/train_iters(),
read directly rather than guessed) mirrors the published PEMS04 config.
"""

import json

import numpy as np
import torch
import torch.nn as nn

from . import bridge
from .env_shim import setup_stdmae_imports
from .pretrain import MASK_ARGS_COMMON as _PRETRAIN_MASK_ARGS

# Published hyperparameters (STDMAE_PEMS04.py). mask_args is identical to
# pretraining's except mode="forecasting" (mode only affects Mask.forward's
# branching, not its parameter/state_dict structure -- verified by reading
# stdmae_arch/mask/mask.py -- so loading a "pre-train"-trained checkpoint
# into a "forecasting"-mode instance is exactly what the published pipeline
# itself does).
MASK_ARGS_FORECAST = {**_PRETRAIN_MASK_ARGS, "mode": "forecasting"}
BACKEND_ARGS = dict(
    num_nodes=307, dropout=0.3, gcn_bool=True, addaptadj=True, aptinit=None, in_dim=2, out_dim=12,
    residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512,
    kernel_size=2, blocks=4, layers=2,
)
LONG_SEQ_LEN = 288 * 3
IN_STEPS, OUT_STEPS = 12, 12
MAX_EPOCHS = 300
BATCH_SIZES = {"train": 8, "val": 8, "test": 8}
MILESTONES = [1, 18, 36, 54, 72]
GAMMA = 0.5
LR = 0.002
WEIGHT_DECAY = 1e-5
EPS = 1e-8
CLIP_MAX_NORM = 3.0
CL_WARM_EPOCHS = 0
CL_EPOCHS = 6
CL_PREDICTION_LENGTH = 12


def _curriculum_length(epoch: int | None) -> int:
    """Ports basicts' curriculum_learning() verbatim (epoch=None -> full length,
    used for val/test; otherwise ramps 1 step every CL_EPOCHS epochs)."""
    if epoch is None:
        return CL_PREDICTION_LENGTH
    e = epoch - 1
    if e < CL_WARM_EPOCHS:
        return CL_PREDICTION_LENGTH
    return min((e - CL_WARM_EPOCHS) // CL_EPOCHS + 1, CL_PREDICTION_LENGTH)


def run(processed_dir, tmae_ckpt_path, smae_ckpt_path, predictions_dir, saved_models_dir,
        channel_used: int, steps_per_day: int, seed: int, max_epochs: int | None = None,
        check_against_ground_truth: bool = True) -> np.ndarray:
    setup_stdmae_imports()
    from stdmae.stdmae_arch.stdmae import STDMAE  # noqa: PLC0415
    from basicts.losses import masked_mae  # noqa: PLC0415

    max_epochs = max_epochs if max_epochs is not None else MAX_EPOCHS

    print("=== Phase E: STD-MAE forecasting ===")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    assert tmae_ckpt_path.exists(), f"TMAE checkpoint not found at {tmae_ckpt_path} -- run pretraining first."
    assert smae_ckpt_path.exists(), f"SMAE checkpoint not found at {smae_ckpt_path} -- run pretraining first."

    with open(processed_dir / "scaler.json") as f:
        scaler_json = json.load(f)
    scaler = bridge.BridgeScaler(mean=scaler_json["mean"], std=scaler_json["std"])

    forecast_data, num_nodes = bridge.build_forecast_windows(
        processed_dir, channel_used=channel_used, steps_per_day=steps_per_day,
        in_steps=IN_STEPS, out_steps=OUT_STEPS, long_seq_len=LONG_SEQ_LEN,
    )
    for split in ("train", "val", "test"):
        d = forecast_data[split]
        print(f"{split}: {len(d['anchors'])} samples, future={d['future'].shape} "
              f"(history/long_history built lazily per-batch)")

    test_anchors = np.load(processed_dir / "test_anchors.npy")
    assert np.array_equal(forecast_data["test"]["anchors"], test_anchors)
    if check_against_ground_truth:
        ground_truth = np.load(processed_dir / "test_targets.npy")
        assert np.allclose(forecast_data["test"]["future"].squeeze(-1), ground_truth, atol=1e-3)
        print("[OK] Bridge-windowed test targets exactly match test_targets.npy / test_anchors.npy.")

    adjacency_binary = np.load(processed_dir / "adjacency_binary.npy")
    supports = [t.to(device) for t in bridge.build_transition_supports(adjacency_binary)]

    loaders = bridge.make_forecast_dataloaders(forecast_data, BATCH_SIZES)

    backend_args = {**BACKEND_ARGS, "num_nodes": num_nodes, "supports": supports}
    model = STDMAE(
        dataset_name="PEMS04_ours",
        pre_trained_tmae_path=str(tmae_ckpt_path), pre_trained_smae_path=str(smae_ckpt_path),
        mask_args=MASK_ARGS_FORECAST, backend_args=backend_args,
    ).to(device)
    print(f"[OK] STDMAE constructed, pretrained SMAE/TMAE weights loaded and frozen from:\n"
          f"     TMAE: {tmae_ckpt_path}\n     SMAE: {smae_ckpt_path}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, eps=EPS)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=MILESTONES, gamma=GAMMA)

    print(f"\nTraining (published config: lr={LR}, batch_size={BATCH_SIZES['train']}, "
          f"max_epochs={max_epochs}, CL warm={CL_WARM_EPOCHS}/every {CL_EPOCHS} epochs)...\n")

    min_val_loss = float("inf")
    best_state = None
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    save_path = saved_models_dir / "STDMAE-PEMS04-ours.pt"

    for epoch in range(1, max_epochs + 1):
        model.train()
        cl_length = _curriculum_length(epoch)
        train_losses = []
        for future, history, long_history in loaders["train"]:
            future, history, long_history = future.to(device), history.to(device), long_history.to(device)
            prediction = model(history_data=history, long_history_data=long_history, future_data=None,
                                batch_seen=None, epoch=epoch)
            prediction = scaler.inverse_transform(prediction)
            future_rescaled = scaler.inverse_transform(future)
            loss = masked_mae(prediction[:, :cl_length], future_rescaled[:, :cl_length], null_val=0.0)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_MAX_NORM)
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for future, history, long_history in loaders["val"]:
                future, history, long_history = future.to(device), history.to(device), long_history.to(device)
                prediction = model(history_data=history, long_history_data=long_history, future_data=None,
                                    batch_seen=None, epoch=None)
                prediction = scaler.inverse_transform(prediction)
                future_rescaled = scaler.inverse_transform(future)
                loss = masked_mae(prediction, future_rescaled, null_val=0.0)
                val_losses.append(loss.item())
        val_loss = float(np.mean(val_losses))
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch}/{max_epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"cl_length={cl_length} lr={lr_now:.6f}")

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(best_state, save_path)

    if best_state is not None:
        model.load_state_dict(best_state)

    print("\n=== Predicting on our test anchors ===")
    model.eval()
    preds = []
    with torch.no_grad():
        for future, history, long_history in loaders["test"]:
            history, long_history = history.to(device), long_history.to(device)
            prediction = model(history_data=history, long_history_data=long_history, future_data=None,
                                batch_seen=None, epoch=None)
            prediction = scaler.inverse_transform(prediction)
            preds.append(prediction.cpu().numpy())
    preds = np.concatenate(preds, axis=0).squeeze(-1)
    print(f"Raw prediction array shape: {preds.shape}")

    assert preds.shape == (len(test_anchors), OUT_STEPS, num_nodes), (
        f"Prediction shape {preds.shape} doesn't match expected ({len(test_anchors)}, {OUT_STEPS}, {num_nodes})."
    )
    print(f"Prediction value range: min={preds.min():.2f}, max={preds.max():.2f}, "
          f"mean={preds.mean():.2f} (should be real flow scale, not z-scores)")

    predictions_dir.mkdir(parents=True, exist_ok=True)
    out_path = predictions_dir / "stdmae_preds.npy"
    np.save(out_path, preds.astype(np.float32))
    print(f"Saved predictions to {out_path}, shape={preds.shape}, "
          f"row order = test_anchors.npy order (DataLoader shuffle=False).")
    return preds
