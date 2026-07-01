"""Data-loading bridge: builds STAEformer's expected (x, y) tensors from OUR
fixed split in dataset/processed/PEMS04_protocol/, instead of trusting
STAEformer's own generate_training_data-style split/scaler.

STAEformer expects x of shape (B, in_steps, N, 3) where channel 0 = z-scored
flow, channel 1 = time-of-day fraction in [0,1), channel 2 = day-of-week
integer in [0,6] (see external/STAEformer/model/STAEformer.py: tod is
multiplied by steps_per_day and cast to long for an nn.Embedding(steps_per_day,
.), dow is cast to long for an nn.Embedding(7, .)). It expects y of shape
(B, out_steps, N, 1), DENORMALIZED (STAEformer's own train.py inverse-
transforms model output before computing loss against raw y).

tod/dow are auxiliary calendar features, not the forecast target -- their
absolute phase (which index is "Monday") is arbitrary and doesn't matter,
only their periodicity does, so we derive them directly from absolute time
index rather than sourcing them from any protocol file.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class BridgeScaler:
    """Mirrors external/STAEformer/lib/utils.py's StandardScaler interface
    (mean, std, transform, inverse_transform) but is pinned to OUR scaler
    values fit on OUR train split, never refit.
    """

    mean: float
    std: float

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def _window(feature_series: np.ndarray, target_series: np.ndarray, anchors: np.ndarray,
            in_steps: int, out_steps: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([feature_series[t - in_steps: t] for t in anchors], axis=0)
    y = np.stack([target_series[t: t + out_steps] for t in anchors], axis=0)[..., None]
    return x.astype(np.float32), y.astype(np.float32)


def build_bridge_data(processed_dir, steps_per_day: int, channel_used: int,
                       in_steps: int = 12, out_steps: int = 12):
    """Returns dict with x/y arrays per split (already windowed, x normalized
    with OUR scaler, y denormalized) plus the anchors actually used per split
    and a BridgeScaler pinned to OUR train-only mean/std.
    """
    raw = np.load(processed_dir / "full_series_raw.npy")  # [T, N, C], denormalized
    normalized_flow = np.load(processed_dir / "full_series_normalized.npy")  # [T, N], OUR z-score
    T, N, _ = raw.shape

    tod = (np.arange(T) % steps_per_day).astype(np.float32) / steps_per_day
    dow = ((np.arange(T) // steps_per_day) % 7).astype(np.float32)

    feature_series = np.empty((T, N, 3), dtype=np.float32)
    feature_series[..., 0] = normalized_flow
    feature_series[..., 1] = tod[:, None]
    feature_series[..., 2] = dow[:, None]

    raw_flow = raw[..., channel_used]  # [T, N], denormalized -- the y target series

    result = {}
    for split in ("train", "val", "test"):
        anchors = np.load(processed_dir / f"{split}_anchors.npy")
        if split != "test":
            # Only the shared TEST anchor set is pre-filtered by the preprocessor
            # for the longest lookback (4032); train/val anchors are handed out
            # unfiltered (see metadata.json's decisions). STAEformer needs 12
            # steps of input, so anchors < in_steps can't be windowed here.
            before = len(anchors)
            anchors = anchors[anchors >= in_steps]
            dropped = before - len(anchors)
            if dropped:
                print(f"[bridge] {split}: dropped {dropped} anchor(s) with < {in_steps}-step "
                      f"history available (STAEformer's own input_len filter).")
        x, y = _window(feature_series, raw_flow, anchors, in_steps, out_steps)
        result[split] = {"x": x, "y": y, "anchors": anchors}

    return result


def make_dataloaders(bridge_data: dict, batch_size: int):
    loaders = {}
    for split in ("train", "val", "test"):
        x = torch.FloatTensor(bridge_data[split]["x"])
        y = torch.FloatTensor(bridge_data[split]["y"])
        dataset = torch.utils.data.TensorDataset(x, y)
        loaders[split] = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=(split == "train")
        )
    return loaders
