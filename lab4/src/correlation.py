# correlation.py
import numpy as np
import pandas as pd

def pairwise_pearson(series_dict):
    # align series to union of indices with forward-fill/backfill
    names = list(series_dict.keys())
    dfs = []
    for n in names:
        s = series_dict[n].rename(n)
        dfs.append(s)
    df = pd.concat(dfs, axis=1)
    # fill small gaps
    df = df.interpolate(limit_direction='both')
    corr = df.corr(method='pearson')
    return corr, df

def cross_correlation(s1, s2, max_lag=8):
    # align intersection
    idx = s1.index.intersection(s2.index)
    a = s1.reindex(idx).fillna(method='ffill').fillna(0) - s1.mean()
    b = s2.reindex(idx).fillna(method='ffill').fillna(0) - s2.mean()
    n = len(a)
    res = {}
    for lag in range(-max_lag, max_lag+1):
        if lag < 0:
            val = np.corrcoef(a[-lag:], b[:n+lag])[0,1]
        elif lag > 0:
            val = np.corrcoef(a[:n-lag], b[lag:])[0,1]
        else:
            val = np.corrcoef(a, b)[0,1]
        res[lag] = float(val) if not np.isnan(val) else None
    return res
