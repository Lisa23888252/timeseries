from statsmodels.tsa.seasonal import seasonal_decompose
import numpy as np

def analyze(series):
    return {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "trend_strength": float(
            abs(np.corrcoef(series[:-1], series[1:])[0, 1])
        )
    }

def decompose(series):
    return seasonal_decompose(series, model="additive", period=12)
