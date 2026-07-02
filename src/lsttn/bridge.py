"""Data-loading bridge: builds LSTTN's expected tensors from OUR fixed split
in dataset/processed/PEMS04_protocol/, instead of trusting LSTTN's own
raw-file loading (.pkl atomic files), split, or scaler.

THE CRITICAL NORMALIZATION MISMATCH (read this before touching anything else):
The pretrained STRL checkpoint (src/lsttn/pretrained/strl_pems04.pt) was
pretrained on PEMS04 data min-max-scaled to [-1, 1] using GLOBAL min=0.0,
max=919.0 (verified directly from the original repo's
datasets/PEMS04/{min,max}.pkl -- not assumed). Feeding it z-scored input
would corrupt its learned representations, since it has never seen that
distribution. So there are TWO DIFFERENT normalizations in play here,
routed to two different consumers:
  - long_x (fed to the FROZEN pretrained STRL/Transformer): min-max scaled
    to [-1, 1] using the ORIGINAL min=0.0/max=919.0 constants (MINMAX_MIN,
    MINMAX_MAX below), matching exactly what the encoder was pretrained on.
    This is a fixed, non-negotiable transform -- it is NOT our protocol's
    scaler and must never be swapped for it.
  - short_x (fed to the freshly-initialized, freshly-trained GraphWaveNet
    backbone) and the target/loss/evaluator: OUR protocol z-score scaler
    (mean=207.24, std=156.48), exactly like every other baseline in this
    project. This path has no pretraining constraint, so it stays
    consistent with the rest of the pipeline.

Reusing the pretrained STRL as encoder INITIALIZATION is not a leakage risk:
it was trained via self-supervised masked reconstruction of its own input
history (no forecast target ever involved), so it never saw a future value
it was scored against. The forecasting stage built on top of it (this
module's build_forecast_windows + src/lsttn/forecast.py) is trained ONLY on
OUR train split, exactly like every other baseline.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

# Verified directly from the original LSTTN repo's own
# datasets/PEMS04/{min,max}.pkl (not assumed): global scalars used to
# min-max-scale PEMS04 flow to [-1, 1] during STRL pretraining.
MINMAX_MIN = 0.0
MINMAX_MAX = 919.0


@dataclass
class BridgeScaler:
    """OUR protocol z-score scaler (mean, std), fit on OUR train split.
    Used for the short-term path and the forecast target/loss -- NEVER for
    the long-history path feeding the frozen pretrained STRL (see module
    docstring).
    """

    mean: float
    std: float

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def minmax_to_neg1_1(x):
    """(x - min) / (max - min) * 2 - 1, using the STRL's own pretraining
    constants (MINMAX_MIN/MINMAX_MAX), NOT computed from our data. This is
    the exact inverse of load_data.max_min_scale in src/lsttn_src (that
    function maps [-1,1] -> real scale via (x+1)/2*(max-min)+min; this is
    its algebraic inverse).
    """
    return (x - MINMAX_MIN) / (MINMAX_MAX - MINMAX_MIN) * 2.0 - 1.0


def _time_of_day(T: int, steps_per_day: int) -> np.ndarray:
    return (np.arange(T) % steps_per_day).astype(np.float32) / steps_per_day


def build_transition_supports(adjacency_binary: np.ndarray) -> list[torch.Tensor]:
    """Replicates src/lsttn_src/utils/load_data.load_adj(..., "doubletransition")
    (P = D^-1 A, forward + backward transition matrices) -- identical formula
    to the STD-MAE/PDFormer integrations. Symmetrizes our directed
    adjacency_binary.npy first, matching the bidirectional convention used
    throughout this project's other baselines.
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


class LSTTNWindowDataset(torch.utils.data.Dataset):
    """Lazily slices per-anchor windows from shared arrays on __getitem__ --
    NOT eager np.stack over all anchors. LSTTN's long_seq_len=4032 is even
    larger than STD-MAE's 864; eagerly stacking ~10k overlapping 4032-step
    windows would allocate on the order of 100GB+ (this exact mistake OOM'd
    a whole machine during the STD-MAE integration -- see src/stdmae/bridge.py).

    Returns per anchor: (future[out_steps,N] denorm, short_x[in_steps,N,2]
    z-scored flow+tod, long_x[long_seq_len,N,1] min-max-to-[-1,1] flow only).
    Anchors with insufficient long history are zero-padded on the near side
    (matching src/lsttn_src/utils/datasets.py's MTSDataset `self.mask`
    fallback) -- protocol.yaml's long_history_alignment policy already
    guarantees every TEST anchor has full 4032-step history; only train/val
    anchors near the series start may hit the zero-pad branch.
    """

    def __init__(self, feature_series: np.ndarray, raw_flow: np.ndarray, anchors: np.ndarray,
                 in_steps: int, out_steps: int, long_seq_len: int):
        self.feature_series = feature_series  # [T, N, 2] z-scored flow + tod, shared
        self.raw_flow = raw_flow  # [T, N] denormalized, shared
        self.anchors = anchors
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.long_seq_len = long_seq_len
        self.num_nodes = feature_series.shape[1]

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        a = int(self.anchors[idx])
        short_x = self.feature_series[a - self.in_steps: a]
        future = self.raw_flow[a: a + self.out_steps]

        if a - self.long_seq_len >= 0:
            long_flow_real = self.raw_flow[a - self.long_seq_len: a, :, None]
        else:
            long_flow_real = np.zeros((self.long_seq_len, self.num_nodes, 1), dtype=np.float32)
        long_x = minmax_to_neg1_1(long_flow_real)

        return (
            torch.from_numpy(np.ascontiguousarray(future, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(short_x, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(long_x, dtype=np.float32)),
        )


def build_forecast_windows(processed_dir, channel_used: int, steps_per_day: int,
                            in_steps: int, out_steps: int, long_seq_len: int):
    """Returns (dict per split of {"dataset": LSTTNWindowDataset, "anchors":...},
    num_nodes). short_x channels: [0]=z-scored flow, [1]=tod fraction
    (matches GraphWaveNet's in_dim=2, consistent with the STD-MAE/PDFormer
    integrations' FORWARD_FEATURES=[0,1] convention). long_x is flow-only
    (in_channel=1, matching the pretrained STRL's own config) in min-max
    [-1,1] scale.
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
        dataset = LSTTNWindowDataset(feature_series, raw_flow, anchors, in_steps, out_steps, long_seq_len)
        result[split] = {"dataset": dataset, "anchors": anchors}
    return result, N


def make_forecast_dataloaders(forecast_data: dict, batch_size: int):
    loaders = {}
    for split in ("train", "val", "test"):
        loaders[split] = torch.utils.data.DataLoader(
            forecast_data[split]["dataset"], batch_size=batch_size, shuffle=(split == "train")
        )
    return loaders
