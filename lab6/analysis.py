import numpy as np

def analyze_series(y):
    return {
        "mean": np.mean(y),
        "std": np.std(y),
        "min": np.min(y),
        "max": np.max(y),
        "trend_strength": np.corrcoef(np.arange(len(y)), y)[0, 1]
    }
