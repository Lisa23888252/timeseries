import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def compute_metrics(y_true, y_pred):
    n = min(len(y_true), len(y_pred))
    return (
        mean_squared_error(y_true[:n], y_pred[:n]),
        r2_score(y_true[:n], y_pred[:n])
    )