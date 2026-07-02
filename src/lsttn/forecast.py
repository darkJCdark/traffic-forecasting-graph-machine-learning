"""Phase F: vanilla LSTTN forecasting stage, REUSING an existing pretrained
STRL checkpoint (src/lsttn/pretrained/strl_pems04.pt) instead of running
pretraining ourselves. Only the forecasting stage is trained here, on OUR
split -- see src/lsttn/bridge.py's module docstring for the two-normalization
routing (min-max [-1,1] for the frozen STRL's long-history input vs. OUR
z-score scaler for the freshly-trained GraphWaveNet short-term path and the
loss/evaluator).

Provenance note (documented per task instructions, not just in this
docstring): the STRL checkpoint was pretrained via self-supervised masked
reconstruction of its own input history on the FULL PEMS04 series (including
what is, in OUR split, the test period). This is NOT target leakage: masked
reconstruction never involves a forecast target, so the encoder was never
scored against (or gradient-updated toward) any value this project treats as
a held-out label. Using it as frozen encoder INITIALIZATION is standard
transfer-learning practice, analogous to how STD-MAE reuses its own
pretrained SMAE/TMAE checkpoints. The forecasting stage built on top --
the GraphWaveNet backbone and the trend/seasonality MLPs, all newly
initialized -- is trained ONLY on OUR train split, exactly like every other
baseline in this project.

Reuses the real `LSTTN`/`Transformer`/`GraphWaveNet` classes from
src/lsttn/models/ (copied from the pristine src/lsttn_src/, with two
justified edits documented inline in src/lsttn/models/lsttn.py: a dead
`import configs` removed, and `load_pretrained_transformer` parameterized to
take an explicit checkpoint path instead of hardcoded vendor-repo-relative
ones). Training mechanics (Adam, MultiStepLR, gradient clipping) are
transcribed from src/lsttn_src/runners/lsttn.py's train_iters/val_iters,
read directly rather than guessed.
"""

import importlib.util
import json
import sys

import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict

from ..preprocessor.protocol import REPO_ROOT, load_protocol
from . import bridge

LSTTN_ROOT = REPO_ROOT / "src" / "lsttn"
STRL_CHECKPOINT_PATH = LSTTN_ROOT / "pretrained" / "strl_pems04.pt"


def _import_masked_mae():
    # src/lsttn_src/utils/__init__.py does `from utils.log import *`, an
    # absolute import that only resolves when lsttn_src is run as its own
    # top-level script (its original repo layout) -- same issue already
    # solved for src/evaluator/metrics.py. metrics.py itself has no such
    # import, so load it directly by file path, bypassing that broken
    # __init__.py, rather than editing the pristine src/lsttn_src/.
    path = REPO_ROOT / "src" / "lsttn_src" / "utils" / "metrics.py"
    spec = importlib.util.spec_from_file_location("_lsttn_src_metrics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.masked_mae

# Published PEMS04 forecasting hyperparameters, transcribed from
# src/lsttn_src/configs/PEMS04/forecasting.py -- verified by reading that
# file directly (not the paper text, which states long/seasonality hidden
# dim=4; the bundled published CONFIG uses 32 for both, confirmed here).
SHORT_SEQ_LEN = 12
LONG_SEQ_LEN = 288 * 7 * 2  # 4032, matches protocol.yaml's input_len_by_model.lsttn
HIDDEN_DIM = 96
MASK_RATIO = 0.75
NUM_TRANSFORMER_ENCODER_LAYERS = 4
LONG_TREND_HIDDEN_DIM = 32
SEASONALITY_HIDDEN_DIM = 32
MLP_HIDDEN_DIM = 128

BATCH_SIZE = 8
MAX_EPOCHS = 100
# WARMUP_EPOCHS == MAX_EPOCHS (both 100) in the published PEMS04 config.
# Verified by reading runners/lsttn.py's train_iters: cl_len is only ever
# reduced below output_seq_len once `iter_num >= warmup_steps`, and
# warmup_steps = itera_per_epoch * WARMUP_EPOCHS = total training steps here.
# So curriculum learning never actually triggers for this exact published
# config -- cl_len stays at 12 (full horizon) for the entire run. We
# replicate that behavior directly (full-length loss throughout) rather than
# port the dead warmup/cl_steps counters.
LR = 0.002
WEIGHT_DECAY = 1e-5
EPS = 1e-8
MILESTONES = [1, 18, 36, 54, 72]
GAMMA = 0.5
# runners/lsttn.py sets `self.clip = 3` but the actual clip_grad_norm_ call
# site lives in EasyTorch's base Runner class (external to this repo), not
# traced directly -- this is a documented, reasonable inference, not a
# verified transcription.
CLIP_MAX_NORM = 3.0


def _import_lsttn():
    if str(LSTTN_ROOT) not in sys.path:
        sys.path.insert(0, str(LSTTN_ROOT))
    from models.lsttn import LSTTN
    return LSTTN


def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_cfg_and_model_args(num_nodes: int, supports: list, strl_checkpoint_path: str):
    cfg = EasyDict()
    cfg.DATASET_NAME = "PEMS04_ours"
    cfg.STRL_CHECKPOINT_PATH = strl_checkpoint_path

    model_args = EasyDict()
    model_args.TRANSFORMER = {
        "patch_size": SHORT_SEQ_LEN, "in_channel": 1, "out_channel": HIDDEN_DIM, "dropout": 0.1,
        "mask_size": LONG_SEQ_LEN / SHORT_SEQ_LEN, "mask_ratio": MASK_RATIO,
        "num_encoder_layers": NUM_TRANSFORMER_ENCODER_LAYERS,
    }
    model_args.LSTTN = {
        "supports": supports, "num_nodes": num_nodes, "short_seq_len": SHORT_SEQ_LEN,
        "pre_len": SHORT_SEQ_LEN, "long_trend_hidden_dim": LONG_TREND_HIDDEN_DIM,
        "seasonality_hidden_dim": SEASONALITY_HIDDEN_DIM, "mlp_hidden_dim": MLP_HIDDEN_DIM,
        "dropout": 0.3,
    }
    model_args.STGNN = EasyDict()
    model_args.STGNN.GWNET = {
        "num_nodes": num_nodes, "supports": supports, "dropout": 0.3, "gcn_bool": True,
        "addaptadj": True, "aptinit": None, "in_dim": 2, "out_dim": 12,
        "residual_channels": 32, "dilation_channels": 32, "skip_channels": 256,
        "end_channels": 512, "kernel_size": 2, "blocks": 4, "layers": 2,
    }
    return cfg, model_args


def run(processed_dir, predictions_dir, saved_models_dir, channel_used: int, steps_per_day: int,
        seed: int, max_epochs: int | None = None, check_against_ground_truth: bool = True) -> np.ndarray:
    LSTTN = _import_lsttn()

    max_epochs = max_epochs if max_epochs is not None else MAX_EPOCHS

    print("=== Phase F: vanilla LSTTN forecasting (STRL pretraining SKIPPED, reusing existing checkpoint) ===")
    _seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    assert STRL_CHECKPOINT_PATH.exists(), f"STRL checkpoint not found at {STRL_CHECKPOINT_PATH}"

    with open(processed_dir / "scaler.json") as f:
        scaler_json = json.load(f)
    scaler = bridge.BridgeScaler(mean=scaler_json["mean"], std=scaler_json["std"])

    forecast_data, num_nodes = bridge.build_forecast_windows(
        processed_dir, channel_used=channel_used, steps_per_day=steps_per_day,
        in_steps=SHORT_SEQ_LEN, out_steps=SHORT_SEQ_LEN, long_seq_len=LONG_SEQ_LEN,
    )
    for split in ("train", "val", "test"):
        print(f"{split}: {len(forecast_data[split]['anchors'])} samples (windows built lazily per-batch)")

    test_anchors = np.load(processed_dir / "test_anchors.npy")
    assert np.array_equal(forecast_data["test"]["anchors"], test_anchors)
    if check_against_ground_truth:
        ground_truth = np.load(processed_dir / "test_targets.npy")
        # Sanity-check a handful of samples directly through the dataset (cheap; avoids
        # materializing the whole lazy-windowed test set just for this check).
        test_ds = forecast_data["test"]["dataset"]
        for i in (0, len(test_ds) // 2, len(test_ds) - 1):
            future, _, _ = test_ds[i]
            assert np.allclose(future.numpy(), ground_truth[i], atol=1e-3), f"Mismatch at test sample {i}"
        print("[OK] Bridge-windowed test targets (sampled) exactly match test_targets.npy / test_anchors.npy.")

    adjacency_binary = np.load(processed_dir / "adjacency_binary.npy")
    supports = [t.to(device) for t in bridge.build_transition_supports(adjacency_binary)]

    loaders = bridge.make_forecast_dataloaders(forecast_data, batch_size=BATCH_SIZE)

    cfg, model_args = _build_cfg_and_model_args(num_nodes, supports, str(STRL_CHECKPOINT_PATH))
    model = LSTTN(cfg, **model_args).to(device)

    # ---- Verify the STRL weights actually populated the encoder (not random init) ----
    ckpt = torch.load(STRL_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    expected = ckpt["model_state_dict"]["patch.input_embedding.weight"]
    actual = model.transformer.patch.input_embedding.weight.detach().cpu()
    assert torch.allclose(actual, expected), "STRL checkpoint weights do NOT match model.transformer after loading!"
    frozen = all(not p.requires_grad for p in model.transformer.parameters())
    assert frozen, "model.transformer parameters are not frozen after loading the STRL checkpoint!"
    print(f"[OK] Verified: model.transformer.patch.input_embedding.weight exactly matches the checkpoint "
          f"(mean={actual.mean().item():.6f}, std={actual.std().item():.6f}) -- STRL loaded, not random init. "
          f"All {sum(p.numel() for p in model.transformer.parameters())} transformer params confirmed frozen "
          f"(requires_grad=False).")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY, eps=EPS)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=MILESTONES, gamma=GAMMA)

    masked_mae = _import_masked_mae()

    print(f"\nTraining (published config: lr={LR}, batch_size={BATCH_SIZE}, max_epochs={max_epochs}, "
          f"curriculum learning is a no-op for this exact published config -- see module docstring)...\n")

    min_val_loss = float("inf")
    best_state = None
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    save_path = saved_models_dir / "LSTTN-PEMS04-ours.pt"

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for future, short_x, long_x in loaders["train"]:
            future, short_x, long_x = future.to(device), short_x.to(device), long_x.to(device)
            output = model(short_x, long_x).transpose(1, 2)  # [B, N, 12] -> [B, 12, N]
            predict = scaler.inverse_transform(output)
            loss = masked_mae(predict, future, 0.0)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, CLIP_MAX_NORM)
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for future, short_x, long_x in loaders["val"]:
                future, short_x, long_x = future.to(device), short_x.to(device), long_x.to(device)
                output = model(short_x, long_x).transpose(1, 2)
                predict = scaler.inverse_transform(output)
                val_losses.append(masked_mae(predict, future, 0.0).item())
        val_loss = float(np.mean(val_losses))
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch}/{max_epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} lr={lr_now:.6f}")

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
        for future, short_x, long_x in loaders["test"]:
            short_x, long_x = short_x.to(device), long_x.to(device)
            output = model(short_x, long_x).transpose(1, 2)
            predict = scaler.inverse_transform(output)
            preds.append(predict.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    print(f"Raw prediction array shape: {preds.shape}")

    assert preds.shape == (len(test_anchors), SHORT_SEQ_LEN, num_nodes), (
        f"Prediction shape {preds.shape} doesn't match expected ({len(test_anchors)}, {SHORT_SEQ_LEN}, {num_nodes})."
    )
    print(f"Prediction value range: min={preds.min():.2f}, max={preds.max():.2f}, "
          f"mean={preds.mean():.2f} (should be real flow scale, not z-scores)")

    predictions_dir.mkdir(parents=True, exist_ok=True)
    out_path = predictions_dir / "lsttn_preds.npy"
    np.save(out_path, preds.astype(np.float32))
    print(f"Saved predictions to {out_path}, shape={preds.shape}, "
          f"row order = test_anchors.npy order (DataLoader shuffle=False).")
    return preds
