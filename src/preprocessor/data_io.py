"""Raw data loading: the PEMS04 traffic tensor and the sensor adjacency."""

from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import REPO_ROOT


def load_traffic(npz_path: str) -> np.ndarray:
    full_path = REPO_ROOT / npz_path
    if not full_path.exists():
        raise FileNotFoundError(
            f"Raw traffic file not found at {full_path}.\n"
            "Download PEMS04.npz (the standard ASTGCN/STSGCN PEMS04 release, "
            "shape [T, N, C] with C = [flow, occupancy, speed]) and place it at "
            f"{full_path}."
        )
    data = np.load(full_path)["data"]
    return data.astype(np.float32)


def build_adjacency(csv_path: str, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Builds a binary connectivity matrix and a distance-weighted matrix
    from the (from, to, cost) edge list. Directed, no self-loops added —
    consumers add self-loops/normalize per their own model's convention.
    """
    full_path = REPO_ROOT / csv_path
    if not full_path.exists():
        raise FileNotFoundError(
            f"Adjacency edge-list file not found at {full_path}.\n"
            "Download PEMS04.csv (the standard ASTGCN/STSGCN PEMS04 sensor "
            f"graph edge list: from,to,cost) and place it at {full_path}."
        )
    df = pd.read_csv(full_path)
    assert df["from"].max() < num_nodes and df["to"].max() < num_nodes, (
        "Edge list references node ids outside [0, num_nodes)."
    )

    adj_binary = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    adj_distance = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i, j, cost in df[["from", "to", "cost"]].itertuples(index=False, name=None):
        i, j = int(i), int(j)
        adj_binary[i, j] = 1.0
        adj_distance[i, j] = float(cost)

    return adj_binary, adj_distance
