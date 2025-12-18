import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_sequences(series, window=10):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    return np.array(X), np.array(y)

def preprocess(series, window=10):
    scaler = MinMaxScaler()
    s = scaler.fit_transform(series.reshape(-1, 1)).flatten()
    X, y = create_sequences(s, window)
    return X[..., None], y, scaler
