# features.py
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.stattools import adfuller
from scipy import stats

def compute_basic_stats(s):
    s = s.dropna()
    return {
        "length": int(len(s)),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "skew": float(s.skew()),
        "kurtosis": float(s.kurt())
    }

def compute_acf_features(s, nlags=12):
    s = s.ffill().fillna(0)
    acfs = acf(s, nlags=min(nlags, len(s)-1), fft=False)
    feats = {}
    for i,a in enumerate(acfs):
        feats[f"acf_{i}"] = float(a)
    return feats

def adf_test(s):
    try:
        res = adfuller(s.dropna(), autolag='AIC')
        return {"adf_stat": float(res[0]), "adf_pval": float(res[1]), "adf_nlags": int(res[2])}
    except Exception:
        return {"adf_stat": None, "adf_pval": None, "adf_nlags": None}

def spectral_entropy(s):
    from scipy.signal import periodogram
    f, Pxx = periodogram(s.dropna())
    P = Pxx / Pxx.sum() if Pxx.sum()>0 else Pxx
    P = P[P>0]
    ent = - (P * np.log(P)).sum()
    return float(ent)

def extract_features(s):
    feats = compute_basic_stats(s)
    feats.update(compute_acf_features(s, nlags=6))
    feats.update(adf_test(s))
    feats['spec_entropy'] = spectral_entropy(s)
    return feats
