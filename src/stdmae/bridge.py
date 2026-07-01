"""Data-loading bridge: builds STD-MAE's expected tensors from OUR fixed
split in dataset/processed/PEMS04_protocol/, instead of trusting STD-MAE's
own raw-file loading (.npz/.pkl atomic files), split, or scaler.

STD-MAE is a TWO-STAGE model:
  1. Pretraining (SMAE = spatial mask-autoencoder, TMAE = temporal
     mask-autoencoder): each consumes a single-channel (flow only, in_channel=1
     per SMAE_PEMS04.py/TMAE_PEMS04.py's FORWARD_FEATURES=[0]) long window of
     864 steps (288 steps/day * 3 days), self-supervised (reconstructs its own
     randomly-masked patches -- no forecast target involved). Only OUR TRAIN
     split anchors are used here (see build_pretrain_windows), even though the
     input window itself is long -- this is a deliberate, flagged choice: since
     pretraining has no held-out label, using test-region windows as pretrain
     input wouldn't leak future TARGETS, but it would let the encoder directly
     see the test period's raw patterns during training, which we avoid to
     keep the same "train-only" spirit as everything else in this protocol.
  2. Forecasting (STDMAE): consumes both a short 12-step window (history_data)
     and the same 864-step long window (long_history_data), the latter fed
     through the (now frozen) pretrained SMAE/TMAE encoders. FORWARD_FEATURES
     for the forecast stage is [0, 1] = [flow, time-of-day fraction] (channel
     1 = tod fraction; day-of-week is present in STD-MAE's own file schema but
     never selected by FORWARD_FEATURES, so we don't bother constructing it).
     Uses OUR train/val/test anchors, exactly like the earlier integrations.

Loss in BOTH stages is computed on DENORMALIZED (OUR scaler) values -- see
basicts/runners/base_tsf_runner.py's train_iters, which rescales via
SCALER_REGISTRY before calling the loss. We replicate that rescale-then-loss
order exactly.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class BridgeScaler:
    """Mirrors basicts' standard_transform/re_standard_transform (mean, std)
    but is pinned to OUR scaler values fit on OUR train split, never refit.
    """

    mean: float
    std: float

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def _time_of_day(T: int, steps_per_day: int) -> np.ndarray:
    return (np.arange(T) % steps_per_day).astype(np.float32) / steps_per_day


def build_transition_supports(adjacency_binary: np.ndarray) -> list[torch.Tensor]:
    """Replicates basicts.utils.serialization.load_adj(..., "doubletransition"):
    supports = [calculate_transition_matrix(adj).T, calculate_transition_matrix(adj.T).T]

    STD-MAE's own data_preparation/PEMS04/generate_adj_mx.py builds a
    SYMMETRIC binary connectivity matrix (sets both A[i,j] and A[j,i] = 1) as
    the adj_mx fed into "doubletransition" -- we symmetrize OUR directed
    adjacency_binary.npy the same way before computing transition matrices.
    """
    adj_sym = np.maximum(adjacency_binary, adjacency_binary.T)

    def transition_matrix(adj):
        coo = sp.coo_matrix(adj)
        row_sum = np.array(coo.sum(1)).flatten()
        d_inv = np.power(row_sum, -1)
        d_inv[np.isinf(d_inv)] = 0.0
        d_mat = sp.diags(d_inv)
        return d_mat.dot(coo).astype(np.float32).todense()

    forward = np.asarray(transition_matrix(adj_sym).T)
    backward = np.asarray(transition_matrix(adj_sym.T).T)
    return [torch.tensor(forward), torch.tensor(backward)]


class PretrainWindowDataset(torch.utils.data.Dataset):
    """Lazily slices seq_len-step windows from the shared normalized_flow
    array on __getitem__, instead of eagerly np.stack-ing every overlapping
    window into one array. With ~9k overlapping 864-step windows over 307
    nodes, eager stacking allocates ~10GB+ for a ~21MB base series (each
    864-step window shares almost all its data with its neighbors) -- that
    OOM'd the whole machine the first time this was written eagerly. Slicing
    per-sample keeps memory to one batch's worth at a time.
    """

    def __init__(self, normalized_flow: np.ndarray, anchors: np.ndarray, seq_len: int):
        self.normalized_flow = normalized_flow  # [T, N], shared, never copied wholesale
        self.anchors = anchors
        self.seq_len = seq_len

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        a = int(self.anchors[idx])
        window = self.normalized_flow[a - self.seq_len: a, :, None]  # [seq_len, N, 1]
        return torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))


def build_pretrain_windows(processed_dir, channel_used: int, seq_len: int = 288 * 3) -> "PretrainWindowDataset":
    """Returns a lazy Dataset yielding [seq_len, N, 1] windows (OUR z-scored
    flow) for SMAE/TMAE pretraining, anchored ONLY within OUR train split
    (anchor - seq_len >= 0 AND anchor is a train anchor) -- see module
    docstring for why test-region windows are excluded even though
    pretraining has no explicit label.
    """
    normalized_flow = np.load(processed_dir / "full_series_normalized.npy")  # [T, N]
    train_anchors = np.load(processed_dir / "train_anchors.npy")
    usable = train_anchors[train_anchors >= seq_len]
    dropped = len(train_anchors) - len(usable)
    if dropped:
        print(f"[bridge] pretrain: dropped {dropped} train anchor(s) with < {seq_len}-step "
              f"history available.")
    return PretrainWindowDataset(normalized_flow, usable, seq_len)


class ForecastWindowDataset(torch.utils.data.Dataset):
    """Lazily slices history_data/long_history_data per anchor from the
    shared feature_series array (see PretrainWindowDataset for why eager
    stacking is unsafe here -- the forecast bridge's long_history is even
    larger, 2 channels x 864 steps per anchor). future_data (only 12 steps,
    denormalized) is cheap and precomputed eagerly.
    """

    def __init__(self, feature_series: np.ndarray, future: np.ndarray, anchors: np.ndarray,
                 in_steps: int, long_seq_len: int):
        self.feature_series = feature_series  # [T, N, 2], shared
        self.future = future  # [S, out_steps, N, 1], precomputed (small)
        self.anchors = anchors
        self.in_steps = in_steps
        self.long_seq_len = long_seq_len
        self.num_nodes = feature_series.shape[1]

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        a = int(self.anchors[idx])
        history = self.feature_series[a - self.in_steps: a]
        if a - self.long_seq_len >= 0:
            long_history = self.feature_series[a - self.long_seq_len: a]
        else:
            long_history = np.zeros((self.long_seq_len, self.num_nodes, 2), dtype=np.float32)
        return (
            torch.from_numpy(self.future[idx]),
            torch.from_numpy(np.ascontiguousarray(history, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(long_history, dtype=np.float32)),
        )


def build_forecast_windows(processed_dir, channel_used: int, steps_per_day: int,
                            in_steps: int = 12, out_steps: int = 12, long_seq_len: int = 288 * 3):
    """Returns (dict per split of {"dataset": ForecastWindowDataset, "anchors":...,
    "future":...}, num_nodes), using OUR anchors. Channels: [0]=z-scored flow,
    [1]=tod fraction (day-of-week is never selected by STD-MAE's own
    FORWARD_FEATURES=[0,1] for the forecast stage, so it's omitted here).
    Anchors with insufficient long-history are zero-padded on the near side,
    matching STD-MAE's own ForecastingDataset (`self.mask = torch.zeros(...)`
    fallback) rather than being dropped.
    """
    raw = np.load(processed_dir / "full_series_raw.npy")
    normalized_flow = np.load(processed_dir / "full_series_normalized.npy")
    T, N, _ = raw.shape
    tod = _time_of_day(T, steps_per_day)

    feature_series = np.empty((T, N, 2), dtype=np.float32)
    feature_series[..., 0] = normalized_flow
    feature_series[..., 1] = tod[:, None]

    raw_flow = raw[..., channel_used]

    result = {}
    for split in ("train", "val", "test"):
        anchors = np.load(processed_dir / f"{split}_anchors.npy")
        if split != "test":
            before = len(anchors)
            anchors = anchors[anchors >= in_steps]
            dropped = before - len(anchors)
            if dropped:
                print(f"[bridge] forecast {split}: dropped {dropped} anchor(s) with < {in_steps}-step "
                      f"history available.")

        future = np.stack([raw_flow[a: a + out_steps] for a in anchors], axis=0)[..., None].astype(np.float32)
        dataset = ForecastWindowDataset(feature_series, future, anchors, in_steps, long_seq_len)
        result[split] = {"dataset": dataset, "anchors": anchors, "future": future}
    return result, N


def make_pretrain_dataloader(dataset: "PretrainWindowDataset", batch_size: int, shuffle: bool = True):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_forecast_dataloaders(forecast_data: dict, batch_sizes: dict):
    loaders = {}
    for split in ("train", "val", "test"):
        loaders[split] = torch.utils.data.DataLoader(
            forecast_data[split]["dataset"], batch_size=batch_sizes[split], shuffle=(split == "train")
        )
    return loaders
