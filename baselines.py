"""
The non-learned baselines. Each takes the observed tool position (2 seconds)
and predicts the position over the next 1 second.
"""

import numpy as np

from config import CONST_VEL_N_AVG, HORIZON, KALMAN_Q, KALMAN_R


def hold(hist):
    """
    Uses the delayed (last observed) position. The reference the model must beat.
    """
    return np.repeat(hist[:, -1:], HORIZON, axis=1)


def const_vel(hist, n_avg):
    """
    Keep moving at the average velocity of the last n_avg frames.
    """
    vel = (hist[:, -1] - hist[:, -1 - n_avg]) / n_avg
    steps = np.arange(1, HORIZON + 1)[None, :, None, None]
    return hist[:, -1:] + steps * vel[:, None]


def kalman(hist, q, r):
    """
    Constant-velocity Kalman filter on each coordinate, then extrapolate.
    """
    N, H = hist.shape[:2]
    z = hist.reshape(N, H, 6).transpose(0, 2, 1).reshape(-1, H).astype(np.float64)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
    x = np.stack([z[:, 0], np.zeros(len(z))], axis=1)
    P = np.tile(np.diag([r, 1.0]), (len(z), 1, 1))
    for t in range(H):
        if t > 0:
            x, P = x @ F.T, F @ P @ F.T + Q
        gain = P[:, :, 0] / (P[:, 0, 0] + r)[:, None]
        x = x + gain * (z[:, t] - x[:, 0])[:, None]
        P = P - gain[:, :, None] * P[:, None, 0, :]
    pred = x[:, 0:1] + np.arange(1, HORIZON + 1)[None] * x[:, 1:2]
    return pred.reshape(N, 6, HORIZON).transpose(0, 2, 1).reshape(N, HORIZON, 2, 3)


def tune(hist, fut, step):
    """
    Choose the constant-velocity and Kalman settings taht give the lowest error at the given delay.
    """
    err = lambda pred: np.linalg.norm(pred[:, step] - fut[:, step], axis=-1).mean()
    n_avg = min(CONST_VEL_N_AVG, key=lambda n: err(const_vel(hist, n)))
    q, r = min([(q, r) for q in KALMAN_Q for r in KALMAN_R],
               key=lambda qr: err(kalman(hist, *qr)))
    return {"n_avg": n_avg, "q": q, "r": r}


def run_all(hist, p):
    """
    Runs all three baselines with the given settings and returns
    their predictions by name.
    """
    return {"hold": hold(hist), "const_vel": const_vel(hist, p["n_avg"]), "kalman": kalman(hist, p["q"], p["r"])}
