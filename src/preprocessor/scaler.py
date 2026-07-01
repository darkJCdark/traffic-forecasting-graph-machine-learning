"""Z-score scaler, fit on train only, per protocol.yaml's normalization policy."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ZScoreScaler:
    mean: float
    std: float

    @classmethod
    def fit(cls, train_values: np.ndarray) -> "ZScoreScaler":
        return cls(mean=float(train_values.mean()), std=float(train_values.std()))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}
