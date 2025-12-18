# decomposition.py
import pandas as pd
from statsmodels.tsa.seasonal import STL, seasonal_decompose

def decompose_series(s, method='stl', period=None):
    s = s.dropna()
    if len(s) < 8:
        return None
    if period is None:
        # infer: quarterly->4, monthly->12
        freq = pd.infer_freq(s.index)
        if freq and freq.startswith('Q'):
            period = 4
        elif freq and freq.startswith('M'):
            period = 12
        else:
            if len(s) >= 24:
                period = 12
            elif len(s) >= 8:
                period = 4
            else:
                period = 1
    if method=='stl':
        stl = STL(s, period=period, robust=True)
        res = stl.fit()
        return res  # has .trend, .seasonal, .resid
    else:
        res = seasonal_decompose(s, period=period, model='additive', extrapolate_trend='freq')
        return res
