"""
Computes the features and training windows from the dataset.
"""

import numpy as np
import torch

from config import ARM_COLUMNS, FPS, HISTORY, HORIZON, NORM_SAMPLES, SEED

IN_DIM, OUT_DIM = 38, 20
POS_COLS = [0, 1, 2, 10, 11, 12]          # position-change outputs (both arms) inside y

_cache = {}


def features(trial):
    """
    Computes the 19 features of every frame and arm from a trial.
    """
    if trial.name not in _cache:
        arms = []
        for c in ARM_COLUMNS:
            g = trial.kin[:, c:c + 19].astype(np.float64)
            pos = g[:, 0:3] * 1000.0
            R = g[:, 3:12].reshape(-1, 3, 3)
            arms.append(np.concatenate([pos, R[:, :, 0], R[:, :, 1], np.gradient(pos, axis=0) * FPS,
                                        g[:, 12:18], g[:, 18:19]], axis=1))
        _cache[trial.name] = np.stack(arms, axis=1).astype(np.float32)
    return _cache[trial.name]


class WindowDataset(torch.utils.data.Dataset):
    """
    All windows of a list of trials, wehere each entry of items is (trial, number of frames to use,
    token index, task index).
    """

    def __init__(self, items, stride=1, norm=None):
        self.items, self.norm = items, norm
        self.index = [(i, t) for i, (_, n, _, _) in enumerate(items)
                      for t in range(HISTORY, n - HORIZON + 1, stride)]

    def __len__(self):
        """
        Returns the number of windows.
        Called by len(ds) and by PyTorch's DataLoader.
        """
        return len(self.index)

    def raw(self, k):
        """
        One window before normalization occurs.
        """
        i, t = self.index[k]
        trial, _, surgeon, task = self.items[i]
        f = features(trial)
        hist, fut, now = f[t - HISTORY:t], f[t:t + HORIZON], f[t - 1]
        x = np.concatenate([hist[:, :, 0:3] - now[:, 0:3], hist[:, :, 3:]], axis=2).reshape(HISTORY, IN_DIM)
        y = np.concatenate([fut[:, :, 0:9] - now[:, 0:9], fut[:, :, 18:19] - now[:, 18:19]],
                           axis=2).reshape(HORIZON, OUT_DIM)
        return x, y, int(trial.labels[t - 1]), surgeon, task

    def __getitem__(self, k):
        """
        Normalizes one window as a tensor if the dataset has a normalizer.
        Called by ds[k] and PyTorch's DataLoader.
        """
        x, y, gesture, surgeon, task = self.raw(k)
        if self.norm is not None:
            x, y = (x - self.norm["x_mean"]) / self.norm["x_std"], y / self.norm["y_std"]
        return (torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32),
                gesture, surgeon, task)

    def positions(self):
        """
        Returns the actual tool-tip position (in mm) of every window.
        """
        hist = np.stack([features(self.items[i][0])[t - HISTORY:t, :, 0:3] for i, t in self.index])
        fut = np.stack([features(self.items[i][0])[t:t + HORIZON, :, 0:3] for i, t in self.index])
        return hist, fut


def fit_normalizer(ds):
    """
    Computes the normalization from a sample of the dataset's windows.
    """
    idx = np.random.default_rng(SEED).choice(len(ds), min(NORM_SAMPLES, len(ds)), replace=False)
    X, Y = zip(*(ds.raw(k)[:2] for k in idx))
    X, Y = np.concatenate(X), np.concatenate(Y)
    return {"x_mean": X.mean(0), "x_std": X.std(0) + 1e-6, "y_std": Y.std(0) + 1e-6}
