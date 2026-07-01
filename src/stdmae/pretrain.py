"""Phase E (part 2), stage 1: STD-MAE masked pretraining (SMAE = spatial,
TMAE = temporal). Both share the exact same Mask architecture/hyperparameters
(published in SMAE_PEMS04.py / TMAE_PEMS04.py, identical except `spatial` and
batch size) -- only `spatial` distinguishes them structurally.

This bypasses EasyTorch's Runner/Dataset machinery (MaskRunner,
TimeSeriesForecastingDataset) entirely: the real `Mask` model class is
imported and used unchanged, but data comes from src/stdmae/bridge.py (OUR
train-split windows, OUR scaler) and the training loop is a minimal
replication of MaskRunner's rescale-then-masked_mae-loss logic (see
basicts/runners/base_tsf_runner.py's train_iters, which we read directly
rather than guessing), reusing `basicts.losses.masked_mae` unchanged.

Saves a checkpoint at `{"model_state_dict": ...}`, the exact key STDMAE's own
`load_pre_trained_model()` expects (see stdmae_arch/stdmae.py).
"""

import json

import numpy as np
import torch
import torch.nn as nn

from . import bridge
from .env_shim import setup_stdmae_imports

# Published hyperparameters, identical for SMAE/TMAE except `spatial` + batch_size
# (SMAE_PEMS04.py / TMAE_PEMS04.py).
MASK_ARGS_COMMON = dict(
    patch_size=12, in_channel=1, embed_dim=96, num_heads=4, mlp_ratio=4, dropout=0.1,
    mask_ratio=0.25, encoder_depth=4, decoder_depth=1, mode="pre-train",
)
VARIANT_DEFAULTS = {
    "smae": dict(spatial=True, batch_size=4),
    "tmae": dict(spatial=False, batch_size=8),
}
SEQ_LEN = 288 * 3  # 3 days
MAX_EPOCHS = 200
MILESTONES = [50]
GAMMA = 0.5
LR = 0.001
WEIGHT_DECAY = 0
EPS = 1e-8
BETAS = (0.9, 0.95)
CLIP_MAX_NORM = 5.0


def run(variant: str, processed_dir, checkpoint_out_path, channel_used: int, seed: int,
        max_epochs: int | None = None, batch_size: int | None = None) -> None:
    assert variant in ("smae", "tmae")
    setup_stdmae_imports()
    from stdmae.stdmae_arch.mask.mask import Mask  # noqa: PLC0415 (needs sys.path set up first)
    from basicts.losses import masked_mae  # noqa: PLC0415

    max_epochs = max_epochs if max_epochs is not None else MAX_EPOCHS
    batch_size = batch_size if batch_size is not None else VARIANT_DEFAULTS[variant]["batch_size"]

    print(f"=== Phase E: STD-MAE pretraining ({variant.upper()}) ===")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    with open(processed_dir / "scaler.json") as f:
        scaler_json = json.load(f)
    scaler = bridge.BridgeScaler(mean=scaler_json["mean"], std=scaler_json["std"])

    dataset = bridge.build_pretrain_windows(processed_dir, channel_used, seq_len=SEQ_LEN)
    print(f"pretrain windows ({variant}): {len(dataset)} samples of shape "
          f"[{SEQ_LEN}, N, 1] (train-split anchors only, lazily sliced)")
    loader = bridge.make_pretrain_dataloader(dataset, batch_size=batch_size, shuffle=True)

    model = Mask(spatial=VARIANT_DEFAULTS[variant]["spatial"], **MASK_ARGS_COMMON).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, eps=EPS, betas=BETAS)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=MILESTONES, gamma=GAMMA)

    print(f"\nTraining (published config: lr={LR}, batch_size={batch_size}, max_epochs={max_epochs})...\n")

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for x_batch in loader:
            x_batch = x_batch.to(device)
            reconstruction, label = model(history_data=x_batch, future_data=None, batch_seen=None, epoch=epoch)
            # rescale-then-loss, matching basicts' train_iters exactly
            reconstruction = scaler.inverse_transform(reconstruction)
            label = scaler.inverse_transform(label)
            loss = masked_mae(reconstruction, label, null_val=0.0)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_MAX_NORM)
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()
        train_loss = float(np.mean(losses))
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch}/{max_epochs}] train_loss={train_loss:.4f} lr={lr_now:.6f}")

    checkpoint_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, checkpoint_out_path)
    print(f"Saved {variant.upper()} checkpoint to {checkpoint_out_path}")
