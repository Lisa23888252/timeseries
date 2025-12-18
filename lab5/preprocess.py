import numpy as np
import pandas as pd

def add_anomalies(y, percent=3, magnitude=None, seed=None):
    rng = np.random.default_rng(seed)
    y2 = y.copy().astype(float)
    n = len(y2)
    k = max(1, int(n * percent / 100))
    idx = rng.choice(n, k, replace=False)

    if magnitude is None:
        magnitude = max(5*np.std(y2), 20)

    y2[idx] += rng.uniform(magnitude/2, magnitude, k) * rng.choice([-1,1], k)
    return y2, idx


def detect_zscore(y, threshold=3.0):
    mu, sigma = np.mean(y), np.std(y)
    if sigma == 0: return np.zeros_like(y, dtype=bool)
    z = (y - mu) / sigma
    return np.abs(z) > threshold


def hampel_filter(y, window=11, n_sigmas=3):
    n = len(y)
    outliers = np.zeros(n, dtype=bool)
    k = (window - 1) // 2

    for i in range(n):
        w = y[max(0,i-k):min(n,i+k+1)]
        med = np.median(w)
        mad = np.median(np.abs(w - med))
        if mad == 0: continue

        if np.abs(y[i] - med) > n_sigmas * 1.4826 * mad:
            outliers[i] = True
    return outliers


def moving_average(y, window=5):
    return pd.Series(y).rolling(window, center=False).mean().bfill().values

