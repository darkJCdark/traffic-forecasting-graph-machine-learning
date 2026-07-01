"""Data-loading bridge: builds PDFormer's expected tensors and auxiliary
structures (adjacency-derived hop matrix, DTW similarity matrix, pattern
keys) from OUR fixed split in dataset/processed/PEMS04_protocol/, instead of
trusting PDFormer/LibCity's own raw-file loading, split, scaler, or its
pre-existing cached auxiliary files.

PDFormer expects x of shape (B, in_steps, N, 1 + 8) where channel 0 is
z-scored flow, channel 1 is a time-of-day FRACTION in [0,1) (the model's own
DataEmbedding multiplies this by 1440 minutes/day and rounds to an embedding
index -- see external/PDFormer/libcity/model/traffic_flow_prediction/PDFormer.py
DataEmbedding.forward), and channels 2..8 are a one-hot day-of-week (7-wide,
argmax'd back to an index by the model). y is (B, out_steps, N, 1),
denormalized (PDFormer's own calculate_loss_without_predict inverse-transforms
before computing loss).

Two auxiliary structures are PDFormer-specific and are the main integration
risk (see notes at each function):
- sh_mx: hop-count matrix from the (symmetrized) adjacency, via Floyd-Warshall.
- dtw_matrix: pairwise FastDTW distance between nodes' average daily flow profile.
- pattern_keys: KShape cluster centers of 3-step flow subsequences from the
  first 14 days of TRAIN data, in OUR scaler-normalized space.
This repo already ships pre-computed dtw/pattern-key caches under
external/PDFormer/libcity/cache/dataset_cache/, but those were built from
PDFormer's own (untrusted) split/scaler -- we deliberately recompute both
from our own data/split instead of reusing them.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from fastdtw import fastdtw
from scipy.sparse.csgraph import floyd_warshall
from tslearn.clustering import KShape


@dataclass
class BridgeScaler:
    """Mirrors external/PDFormer/libcity/utils' StandardScaler interface
    (mean, std, inverse_transform on torch tensors) but is pinned to OUR
    scaler values fit on OUR train split, never refit.
    """

    mean: float
    std: float

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def _time_features(T: int, steps_per_day: int):
    tod = (np.arange(T) % steps_per_day).astype(np.float32) / steps_per_day
    dow_idx = (np.arange(T) // steps_per_day) % 7
    dow_onehot = np.zeros((T, 7), dtype=np.float32)
    dow_onehot[np.arange(T), dow_idx] = 1.0
    return tod, dow_onehot


def _window(feature_series: np.ndarray, target_series: np.ndarray, anchors: np.ndarray,
            in_steps: int, out_steps: int):
    x = np.stack([feature_series[t - in_steps: t] for t in anchors], axis=0)
    y = np.stack([target_series[t: t + out_steps] for t in anchors], axis=0)[..., None]
    return x.astype(np.float32), y.astype(np.float32)


def build_windowed_data(processed_dir, steps_per_day: int, channel_used: int,
                         in_steps: int = 12, out_steps: int = 12):
    raw = np.load(processed_dir / "full_series_raw.npy")
    normalized_flow = np.load(processed_dir / "full_series_normalized.npy")
    T, N, _ = raw.shape

    tod, dow_onehot = _time_features(T, steps_per_day)
    feature_series = np.empty((T, N, 1 + 1 + 7), dtype=np.float32)
    feature_series[..., 0] = normalized_flow
    feature_series[..., 1] = tod[:, None]
    feature_series[..., 2:9] = dow_onehot[:, None, :]

    raw_flow = raw[..., channel_used]

    result = {}
    for split in ("train", "val", "test"):
        anchors = np.load(processed_dir / f"{split}_anchors.npy")
        if split != "test":
            before = len(anchors)
            anchors = anchors[anchors >= in_steps]
            dropped = before - len(anchors)
            if dropped:
                print(f"[bridge] {split}: dropped {dropped} anchor(s) with < {in_steps}-step "
                      f"history available (PDFormer's own input_len filter).")
        x, y = _window(feature_series, raw_flow, anchors, in_steps, out_steps)
        result[split] = {"x": x, "y": y, "anchors": anchors}
    return result, N


def build_hop_matrix(adjacency_binary: np.ndarray) -> np.ndarray:
    """Replicates PDFormerDataset._load_rel's 'hop' branch: binarize, set
    non-edges to 511, self-loops to 0, then all-pairs shortest path clipped
    at 511. Uses scipy's vectorized Floyd-Warshall instead of their pure
    -Python triple loop -- same math, tractable for N=307.

    ASSUMPTION (flagged): PDFormer's own config never sets
    `calculate_weight_adj`, and `bidir` is True for PEMS04 -- we symmetrize
    our directed adjacency_binary.npy (bidir=True match) before computing hops.
    """
    adj_sym = np.maximum(adjacency_binary, adjacency_binary.T)
    N = adj_sym.shape[0]
    binarized = (adj_sym > 0).astype(np.float64)
    np.fill_diagonal(binarized, 0)
    dist = floyd_warshall(binarized, directed=False, unweighted=True)
    dist[np.isinf(dist)] = 511
    dist = np.minimum(dist, 511)
    return dist


def build_dtw_matrix(processed_dir, channel_used: int, steps_per_day: int,
                      cache_path=None) -> np.ndarray:
    """Replicates PDFormerDataset._get_dtw: FastDTW (radius=6) between each
    node-pair's average daily profile, computed over the FULL raw series
    (all splits) -- matching PDFormer's own published methodology, which
    computes this structural similarity before any train/val/test split
    (this is a fixed topological prior shared by every anchor, analogous to
    the physical adjacency matrix, not a leakage-sensitive statistic like
    the scaler). Source data is OUR raw series, not their pre-existing cache.
    """
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)

    raw = np.load(processed_dir / "full_series_raw.npy")
    df = raw[..., channel_used: channel_used + 1]  # (T, N, 1)
    T, N, _ = df.shape

    num_days = T // steps_per_day
    data_mean = np.mean(
        [df[steps_per_day * i: steps_per_day * (i + 1)] for i in range(num_days)], axis=0
    )  # (steps_per_day, N, 1)

    dtw_distance = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            dtw_distance[i][j], _ = fastdtw(data_mean[:, i, :], data_mean[:, j, :], radius=6)
    for i in range(N):
        for j in range(i):
            dtw_distance[i][j] = dtw_distance[j][i]

    if cache_path is not None:
        np.save(cache_path, dtw_distance)
    return dtw_distance


def build_pattern_keys(train_x: np.ndarray, cand_key_days: int, steps_per_day: int,
                        s_attn_size: int, output_dim: int, n_cluster: int, cluster_max_iter: int,
                        cache_path=None) -> np.ndarray:
    """Replicates PDFormerDataset.get_data()'s pattern-key block: KShape
    clustering of s_attn_size-step flow subsequences from the first
    cand_key_days of TRAIN data, in scaler-normalized space. train_x here
    MUST already be our scaler-normalized x_train (channel 0 = flow), so
    that the resulting keys live in the same space the model attends over.
    Deliberately recomputed from OUR train split, not PDFormer's pre-existing
    cache (which was built from its own split/scaler).
    """
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)

    cand_key_time_steps = cand_key_days * steps_per_day
    pattern_cand_keys = (
        train_x[:cand_key_time_steps, :s_attn_size, :, :output_dim]
        .swapaxes(1, 2)
        .reshape(-1, s_attn_size, output_dim)
    )
    km = KShape(n_clusters=n_cluster, max_iter=cluster_max_iter).fit(pattern_cand_keys)
    pattern_keys = km.cluster_centers_

    if cache_path is not None:
        np.save(cache_path, pattern_keys)
    return pattern_keys


def compute_laplacian_pe(adjacency_binary: np.ndarray, lape_dim: int) -> torch.Tensor:
    """Ports PDFormerExecutor._cal_lape / _calculate_normalized_laplacian
    verbatim (same eigendecomposition of the normalized graph Laplacian).

    ASSUMPTION (flagged): the published PEMS04 config never sets
    `calculate_weight_adj`, so PDFormer's own real run would feed the RAW
    distance matrix (with `inf` at non-edges) into this Laplacian -- every
    node's degree becomes inf, d_inv_sqrt collapses to 0, and the normalized
    Laplacian degenerates to (approximately) the identity matrix, making the
    positional encoding numerically meaningless. We don't have their original
    .rel file to know if this is what actually happens in their environment.
    We use a binary symmetric adjacency (bidir, no self-loops) instead, which
    is what a Laplacian PE is normally computed from -- a deliberate,
    flagged deviation to avoid reproducing what looks like a degenerate
    edge case rather than "PDFormer as published."
    """
    adj_sym = np.maximum(adjacency_binary, adjacency_binary.T)
    np.fill_diagonal(adj_sym, 0)
    adj = sp.coo_matrix(adj_sym)
    d = np.array(adj.sum(1))
    isolated_point_num = int(np.sum(np.where(d, 0, 1)))
    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    normalized_laplacian = sp.eye(adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

    eig_val, eig_vec = np.linalg.eig(normalized_laplacian.toarray())
    idx = eig_val.argsort()
    eig_vec = np.real(eig_vec[:, idx])
    lap_pe = torch.from_numpy(eig_vec[:, isolated_point_num + 1: lape_dim + isolated_point_num + 1]).float()
    lap_pe.require_grad = False
    return lap_pe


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
